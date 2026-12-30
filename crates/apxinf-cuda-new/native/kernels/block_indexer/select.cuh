// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Copyright (c) 2026 ApxInf contributors.
// Radix selection adapted from TensorRT Edge-LLM v0.12.1.
#pragma once
#include "prepare.cuh"
#include <math_constants.h>

namespace apxinf::cuda_new::block_indexer {

// A bounded query tile avoids a [full_context, compressed_context] allocation.
// Each warp scores eight compressed keys, with four independent FP32 dots.
template <typename T>
__global__ void score_blocks(const T* query, const T* compressed,
    const int32_t* position, float* scores, int rows, int capacity,
    int row_offset) {
  const int row = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  const int blocks = (capacity + 3) / 4;
  const int past = position[0];
  const bool valid = past >= 0 && static_cast<int64_t>(past) + row_offset + rows <= capacity;
  const int visible = valid ? (past + row_offset + row + 1) / 4 : 0;
  const int first = blockIdx.y * 64 + warp * 8;
  __shared__ float q[512];
  if (valid && first - warp * 8 < visible) {
    for (int d = threadIdx.x; d < 512; d += blockDim.x)
      q[d] = value(query[static_cast<int64_t>(row) * 512 + d]);
  }
  __syncthreads();
  for (int it = 0; it < 8; ++it) {
    const int group = first + it;
    if (group >= blocks) break;
    float score = -CUDART_INF_F;
    if (group < visible) {
      float dot[4] = {0, 0, 0, 0};
      for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
        const float key = value(compressed[static_cast<int64_t>(group) * 128 + d]);
        for (int h = 0; h < 4; ++h) dot[h] = __fmaf_rn(q[h * 128 + d], key, dot[h]);
      }
      for (int h = 0; h < 4; ++h) dot[h] = warp_sum(dot[h]);
      float sum = fmaxf(0.0f, dot[0]);
      for (int h = 1; h < 4; ++h) sum = __fadd_rn(sum, fmaxf(0.0f, dot[h]));
      score = __fmul_rn(sum, 0.08838834764831844055f);
      // Do not hide NaN dots behind fmax's NaN suppression.
      for (int h = 0; h < 4; ++h)
        if (!isfinite(dot[h])) score = CUDART_NAN_F;
    }
    if (!lane) scores[static_cast<int64_t>(row) * blocks + group] = score;
  }
}

// Stable highest-512 membership, then ascending physical-token emission.
// MSB radix threshold and ascending-ID tie quotas follow the strategy in
// TensorRT Edge-LLM v0.12.1's qsa_indexer_topk_expand_decode (Apache-2.0).
// No external engine state or sorting workspace is required.
__global__ void select_blocks(const float* scores, const int32_t* position,
    int32_t* indices, int32_t* flags, int rows, int capacity, int row_offset,
    int expected_prefix = -1) {
  constexpr int threads = 256, warps = threads / 32, budget = 512, width = 2051;
  const int row = blockIdx.x, tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
  const int past = position[0], stride = (capacity + 3) / 4;
  int32_t* out = indices + static_cast<int64_t>(row) * width;
  if (past < 0 || static_cast<int64_t>(past) + row_offset + rows > capacity ||
      (expected_prefix >= 0 && past != expected_prefix)) {
    if (!tid && !row) atomicOr(flags, 2);
    for (int i = tid; i < width; i += threads) out[i] = -1;
    return;
  }
  const int context = past + row_offset + row + 1, visible = context / 4;
  const float* score = scores + static_cast<int64_t>(row) * stride;
  __shared__ unsigned histogram[256], prefix, threshold;
  __shared__ int remaining, tie_quota, resolved, invalid;
  if (!tid) { prefix = 0; remaining = budget; resolved = 0; invalid = 0; }
  __syncthreads();
  for (int group = tid; group < visible; group += threads)
    if (!isfinite(score[group]) || score[group] < 0) atomicExch(&invalid, 1);
  __syncthreads();
  if (invalid) {
    if (!tid) atomicOr(flags, 4);
    for (int i = tid; i < width; i += threads) out[i] = -1;
    return;
  }
  if (visible <= budget) {
    for (int i = tid; i < width; i += threads) out[i] = i < context ? i : -1;
    return;
  }
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (resolved) break;
    histogram[tid] = 0;
    __syncthreads();
    const unsigned above = prefix;
    for (int group = tid; group < visible; group += threads) {
      // Scores are finite and nonnegative; canonicalize signed zero.
      const unsigned key = score[group] == 0 ? 0 : __float_as_uint(score[group]);
      if (shift == 24 || (key >> (shift + 8)) == above)
        atomicAdd(&histogram[(key >> shift) & 255], 1u);
    }
    __syncthreads();
    if (!tid) {
      int higher = 0, digit = 255;
      while (digit > 0 && higher + static_cast<int>(histogram[digit]) < remaining)
        higher += histogram[digit--];
      const int need = remaining - higher;
      const unsigned next = (above << 8) | static_cast<unsigned>(digit);
      if (need == static_cast<int>(histogram[digit]) || shift == 0) {
        threshold = next << shift;
        tie_quota = shift == 0 ? need : budget;
        resolved = 1;
      } else { prefix = next; remaining = need; }
    }
    __syncthreads();
  }
  __shared__ int warp_ties[warps], warp_selected[warps], tie_base, selected_base;
  if (!tid) { tie_base = 0; selected_base = 0; }
  __syncthreads();
  const unsigned lower = (1u << lane) - 1;
  for (int base = 0; base < visible; base += threads) {
    const int group = base + tid;
    const unsigned key = group < visible && score[group] != 0 ? __float_as_uint(score[group]) : 0;
    const bool tie = group < visible && key == threshold;
    const unsigned ties = __ballot_sync(0xffffffffu, tie);
    if (!lane) warp_ties[warp] = __popc(ties);
    __syncthreads();
    int rank = tie_base + __popc(ties & lower);
    for (int w = 0; w < warp; ++w) rank += warp_ties[w];
    const bool take = group < visible && (key > threshold || (tie && rank < tie_quota));
    const unsigned selected = __ballot_sync(0xffffffffu, take);
    if (!lane) warp_selected[warp] = __popc(selected);
    __syncthreads();
    int offset = selected_base + __popc(selected & lower);
    for (int w = 0; w < warp; ++w) offset += warp_selected[w];
    if (take)
      for (int i = 0; i < 4; ++i) out[offset * 4 + i] = group * 4 + i;
    __syncthreads();
    if (!tid)
      for (int w = 0; w < warps; ++w) { tie_base += warp_ties[w]; selected_base += warp_selected[w]; }
    __syncthreads();
  }
  for (int i = 2048 + tid; i < width; i += threads)
    out[i] = i < 2048 + context % 4 ? visible * 4 + i - 2048 : -1;
}

__global__ void source_head_scores(const float* dots, const int32_t* position,
    float* scores, int rows, int capacity, int row_offset, int expected_prefix,
    int groups) {
  const int row = blockIdx.y;
  const int group = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = (capacity + 3) / 4;
  if (group >= stride) return;
  const int prefix = position[0];
  float score = -CUDART_INF_F;
  if (prefix == expected_prefix && group < (prefix + row_offset + row + 1) / 4) {
    const float* column = dots + static_cast<int64_t>(row) * 4 * groups + group;
    float sum = 0.f;
    bool valid = true;
    for (int head = 0; head < 4; ++head) {
      const float value = column[head * groups];
      valid &= isfinite(value);
      sum = __fadd_rn(sum, fmaxf(0.f, value));
    }
    score = valid ? __fmul_rn(sum, 0.08838834764831844055f) : CUDART_NAN_F;
  }
  scores[static_cast<int64_t>(row) * stride + group] = score;
}

template <typename T>
cudaError_t launch_selection(const T* query, const T* compressed,
    const int32_t* position, float* scores, int32_t* indices, int32_t* flags,
    int rows, int capacity, int row_offset, int64_t group_limit, cudaStream_t stream) {
  const int blocks = (capacity + 3) / 4;
  const int limit = group_limit < 0 || group_limit > blocks ? blocks : static_cast<int>(group_limit);
  const int yblocks = limit > 0 ? (limit + 63) / 64 : 1;
  score_blocks<T><<<dim3(rows, yblocks), 256, 0, stream>>>(
      query, compressed, position, scores, rows, capacity, row_offset);
  auto error = cudaGetLastError();
  if (error != cudaSuccess) return error;
  select_blocks<<<rows, 256, 0, stream>>>(scores, position, indices, flags, rows, capacity, row_offset);
  return cudaGetLastError();
}
}
