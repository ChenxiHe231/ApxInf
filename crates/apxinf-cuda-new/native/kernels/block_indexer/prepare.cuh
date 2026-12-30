#pragma once
#include "../../include/apxinf_cuda/block_indexer.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace apxinf::cuda_new::block_indexer {
template <typename T> __device__ float value(T x);
template <> __device__ inline float value(__half x) { return __half2float(x); }
template <> __device__ inline float value(__nv_bfloat16 x) { return __bfloat162float(x); }
template <typename T> __device__ T cast(float x);
template <> __device__ inline __half cast(float x) { return __float2half_rn(x); }
template <> __device__ inline __nv_bfloat16 cast(float x) { return __float2bfloat16_rn(x); }
template <typename T> __device__ float rounded(float x) { return value(cast<T>(x)); }

__device__ inline float warp_sum(float x) {
  for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
  return __shfl_sync(0xffffffffu, x, 0);
}

template <typename T>
__device__ float rotary(const float* normalized, const float* cos_sin, int d) {
  if (d >= 64) return normalized[d];
  const int half = d & 31;
  float cosine = rounded<T>(cos_sin[half]);
  float sine = rounded<T>(cos_sin[32 + half]);
  float first = rounded<T>(__fmul_rn(normalized[d], cosine));
  float second = rounded<T>(__fmul_rn(d < 32 ? -normalized[d + 32] : normalized[d - 32], sine));
  return rounded<T>(__fadd_rn(first, second));
}

// One CTA per token, one warp per Q head. Shared gamma is read independently
// by every head. Warp zero also appends the unmodified raw index key.
template <typename T>
__global__ void query_and_append(const T* projection, const T* gamma,
    const float* cos_sin, const int32_t* position, T* query, T* raw,
    int32_t* flags, int tokens, int capacity) {
  int token = blockIdx.x, head = threadIdx.x / 32, lane = threadIdx.x & 31;
  int past = position[0];
  int64_t end = static_cast<int64_t>(past) + tokens;
  int64_t out = (static_cast<int64_t>(token) * 4 + head) * 128;
  if (past < 0 || end > capacity) {
    if (!threadIdx.x && !token) atomicOr(flags, 2);
    for (int i = 0; i < 4; ++i) query[out + lane * 4 + i] = cast<T>(0);
    return;
  }
  __shared__ float normalized[4][128];
  float x[4], sum = 0;
  for (int i = 0; i < 4; ++i) {
    int d = lane * 4 + i;
    x[i] = value(projection[static_cast<int64_t>(token) * 640 + head * 128 + d]);
    sum = __fadd_rn(sum, __fmul_rn(x[i], x[i]));
  }
  float inv = rsqrtf(warp_sum(sum) / 128.0f + 1e-6f);
  for (int i = 0; i < 4; ++i) {
    int d = lane * 4 + i;
    float norm = __fmul_rn(__fmul_rn(x[i], inv), __fadd_rn(1.0f, value(gamma[d])));
    normalized[head][d] = rounded<T>(norm);
    if (!head) raw[(static_cast<int64_t>(past) + token) * 128 + d]
        = projection[static_cast<int64_t>(token) * 640 + 512 + d];
  }
  __syncwarp();
  const float* rope = cos_sin + (static_cast<int64_t>(past) + token) * 64;
  for (int i = 0; i < 4; ++i) {
    int d = lane * 4 + i;
    query[out + d] = cast<T>(rotary<T>(normalized[head], rope, d));
  }
}

// Only blocks completed by this phase are written. Incomplete raw keys remain
// in their own cache rows; no speculative acceptance or tail commit is hidden.
template <typename T>
__global__ void compress_completed(const T* raw, const T* gamma,
    const float* cos_sin, const int32_t* position, T* compressed,
    int tokens, int capacity) {
  int past = position[0], lane = threadIdx.x;
  int64_t end = static_cast<int64_t>(past) + tokens;
  if (past < 0 || end > capacity) return;
  int group = past / 4 + blockIdx.x;
  if ((static_cast<int64_t>(group) + 1) * 4 > end) return;
  float mean[4], sum = 0;
  for (int i = 0; i < 4; ++i) {
    int d = lane * 4 + i;
    int64_t start = static_cast<int64_t>(group) * 4 * 128 + d;
    float total = value(raw[start]);
    for (int j = 1; j < 4; ++j) total = __fadd_rn(total, value(raw[start + j * 128]));
    mean[i] = rounded<T>(total * 0.25f);
    sum = __fadd_rn(sum, __fmul_rn(mean[i], mean[i]));
  }
  float inv = rsqrtf(warp_sum(sum) / 128.0f + 1e-6f);
  __shared__ float normalized[128];
  for (int i = 0; i < 4; ++i) {
    int d = lane * 4 + i;
    normalized[d] = rounded<T>(__fmul_rn(__fmul_rn(mean[i], inv), __fadd_rn(1.0f, value(gamma[d]))));
  }
  __syncwarp();
  const float* rope = cos_sin + static_cast<int64_t>(group) * 4 * 64;
  for (int i = 0; i < 4; ++i) {
    int d = lane * 4 + i;
    compressed[static_cast<int64_t>(group) * 128 + d] = cast<T>(rotary<T>(normalized, rope, d));
  }
}

template <typename T>
cudaError_t launch(const apxinf_block_indexer_spec_t& s,
                    const apxinf_block_indexer_bindings_t& b) {
  auto stream = reinterpret_cast<cudaStream_t>(b.stream);
  query_and_append<T><<<s.tokens, 128, 0, stream>>>(static_cast<const T*>(b.projection),
      static_cast<const T*>(b.q_gamma), b.cos_sin, b.position,
      static_cast<T*>(b.query), static_cast<T*>(b.raw_cache), b.error_flags, s.tokens, s.capacity);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  compress_completed<T><<<(s.tokens + 3) / 4 + 1, 32, 0, stream>>>(static_cast<const T*>(b.raw_cache),
      static_cast<const T*>(b.k_gamma), b.cos_sin, b.position,
      static_cast<T*>(b.compressed_cache), s.tokens, s.capacity);
  return cudaGetLastError();
}
}
