#pragma once

#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <type_traits>

namespace source_order_softmax {

constexpr int kSparseKeys = 2051;
constexpr int kThreads = 128;
constexpr int kReferenceThreads = 1024;
constexpr int kWarpSize = 32;

enum class Order { Warp, Registers, Vector, AlignedPrefixAndTail };

struct Layout {
  Order order;
  int vector_width;
  int leading_shift;
  int vector_extent;

  struct Address { int lane; int rank; };

  __device__ Address address(int key) const {
    if (order == Order::Warp) return {key % kWarpSize, key / kWarpSize};
    if (order == Order::Registers) return {key % kReferenceThreads, key / kReferenceThreads};
    if (order == Order::Vector) {
      const int group = key / vector_width;
      return {group % kReferenceThreads,
              (group / kReferenceThreads) * vector_width + key % vector_width};
    }
    int adjusted = key + leading_shift;
    const int prefix = leading_shift != 0 ? 1 : 0;
    if (prefix != 0) {
      if (adjusted < kReferenceThreads) return {adjusted, 0};
      adjusted -= kReferenceThreads;
    }
    if (adjusted < vector_extent) {
      const int group = adjusted / vector_width;
      return {group % kReferenceThreads,
              prefix + (group / kReferenceThreads) * vector_width + adjusted % vector_width};
    }
    const int tail = adjusted - vector_extent;
    return {tail % kReferenceThreads, prefix + vector_extent / kReferenceThreads + tail / kReferenceThreads};
  }
};

template <typename T>
__device__ Layout source_layout(int width, int source_row, int source_smem) {
  // Torch handles FP16-to-FP32 inside Softmax. Its BF16 input is converted
  // to FP32 before calling the ordinary FP32 Softmax.
  constexpr bool half = std::is_same_v<T, __half>;
  constexpr int input_bytes = half ? 2 : 4;
  constexpr int vectors = 16 / input_bytes;
  if (width <= (half ? 1024 : 2048)) return {Order::Warp, 1, 0, 0};
  if (!half && width <= 9 * kReferenceThreads) return {Order::Registers, 1, 0, 0};
  constexpr int reduction_bytes = (kReferenceThreads / kWarpSize) * sizeof(float);
  if (width % vectors == 0 && width < (source_smem - reduction_bytes) / input_bytes) {
    return {Order::Vector, vectors, 0, 0};
  }
  const int shift = (source_row * (width % vectors)) % vectors;
  const int extent = width + shift - (shift != 0 ? kReferenceThreads : 0);
  return {Order::AlignedPrefixAndTail, vectors, shift,
          extent - extent % (kReferenceThreads * vectors)};
}

template <typename T>
__device__ float read(T value);
template <>
__device__ inline float read(__half value) { return __half2float(value); }
template <>
__device__ inline float read(__nv_bfloat16 value) { return __bfloat162float(value); }

template <typename T>
__device__ T pack(float value);
template <>
__device__ inline __half pack(float value) { return __float2half_rn(value); }
template <>
__device__ inline __nv_bfloat16 pack(float value) { return __float2bfloat16_rn(value); }

template <bool Max>
__device__ float fold_warp(float value) {
  for (int step = kWarpSize / 2; step > 0; step /= 2) {
    const float other = __shfl_down_sync(0xffffffffu, value, step);
    value = Max ? fmaxf(value, other) : __fadd_rn(value, other);
  }
  return value;
}

constexpr int kLaneItems = kReferenceThreads / kThreads;

template <typename T>
inline int head_schedule_classes(int rows, bool scalar=false) {
  constexpr int vectors = (std::is_same<T, __half>::value ? 8 : 4);
  if(scalar)return vectors;
  int classes=1;while(classes*rows%vectors)++classes;return classes;
}

template <typename T>
__global__ void make_schedule(const int* keys, unsigned short* offsets, unsigned short* slots,
                              const int32_t* lengths, int source_smem, int query_rows, const int32_t* position=nullptr, bool scalar=false) {
  const int row = blockIdx.x;
  const int thread = threadIdx.x;
  const int query=row%query_rows;
  const int extent=scalar?(lengths[0]?position[0]+query+1:0):lengths[4];
  const auto layout = source_layout<T>(extent, scalar?row/query_rows:row, source_smem);
  keys += query * kSparseKeys;
  offsets += row * (kReferenceThreads + 1);
  slots += row * kSparseKeys;
  __shared__ unsigned long long mask[kReferenceThreads];
  using Scan = cub::BlockScan<int, kThreads>;
  __shared__ typename Scan::TempStorage scratch;
  for (int i = thread; i < kReferenceThreads; i += kThreads) mask[i] = 0;
  __syncthreads();
  for (int i = thread; i < kSparseKeys; i += kThreads) {
    // metadata.cuh guarantees a packed valid prefix followed by -1s.
    if (keys[i] < 0) break;
    const auto address = layout.address(keys[i]);
    atomicOr(mask + address.lane, 1ull << address.rank);
  }
  __syncthreads();

  int counts[kLaneItems];
  int prefix[kLaneItems];
  const int base = thread * kLaneItems;
  for (int i = 0; i < kLaneItems; ++i) counts[i] = __popcll(mask[base + i]);
  Scan(scratch).ExclusiveSum(counts, prefix);
  for (int i = 0; i < kLaneItems; ++i) offsets[base + i] = prefix[i];
  if (thread == kThreads - 1) {
    offsets[kReferenceThreads] = prefix[kLaneItems - 1] + counts[kLaneItems - 1];
  }
  __syncthreads();
  for (int i = thread; i < kSparseKeys; i += kThreads) {
    if (keys[i] < 0) break;
    const auto address = layout.address(keys[i]);
    const auto before = mask[address.lane] & ((1ull << address.rank) - 1);
    slots[offsets[address.lane] + __popcll(before)] = i;
  }
}

template <typename T>
__global__ void sparse(const T* scores, const int* keys, const unsigned short* offsets,
                       const unsigned short* slots, T* probabilities,
                       const int32_t* lengths, int query_rows, int classes=1, const int32_t* position=nullptr, bool scalar=false) {
  constexpr int cutoff = std::is_same_v<T, __half> ? 1024 : 2048;
  const int row=blockIdx.x,query=row/16,head=row%16;
  const int extent=scalar?(lengths[0]?position[0]+query+1:0):lengths[4];
  const int logical_threads = extent <= cutoff ? kWarpSize : kReferenceThreads;
  const int schedule = (head%classes)*query_rows+query;
  const int thread = threadIdx.x;
  const int lane = thread % kWarpSize;
  const int warp = thread / kWarpSize;
  scores += row * kSparseKeys;
  keys += query * kSparseKeys;
  offsets += schedule * (kReferenceThreads + 1);
  slots += schedule * kSparseKeys;
  probabilities += row * kSparseKeys;
  __shared__ float weights[kSparseKeys];
  __shared__ float folds[kReferenceThreads / kWarpSize];

  float maximum = -CUDART_INF_F;
  for (int slot = thread; slot < kSparseKeys; slot += kThreads) {
    if (keys[slot] < 0) break;
    maximum = fmaxf(maximum, read(scores[slot]));
  }
  maximum = fold_warp<true>(maximum);
  if (lane == 0) folds[warp] = maximum;
  __syncthreads();
  maximum = thread < kThreads / kWarpSize ? folds[lane] : -CUDART_INF_F;
  maximum = fold_warp<true>(maximum);
  if (thread == 0) folds[0] = maximum;
  __syncthreads();
  maximum = folds[0];

  for (int slot = thread; slot < kSparseKeys; slot += kThreads) {
    if (keys[slot] < 0) break;
    weights[slot] = expf(__fsub_rn(read(scores[slot]), maximum));
  }
  __syncthreads();

  for (int logical = thread; logical < logical_threads; logical += kThreads) {
    float partial = 0.f;
    for (int i = offsets[logical]; i < offsets[logical + 1]; ++i) {
      partial = __fadd_rn(partial, weights[slots[i]]);
    }
    partial = fold_warp<false>(partial);
    if (lane == 0) folds[logical / kWarpSize] = partial;
  }
  __syncthreads();
  float denominator = thread < logical_threads / kWarpSize ? folds[lane] : 0.f;
  denominator = fold_warp<false>(denominator);
  if (thread == 0) folds[0] = denominator;
  __syncthreads();
  denominator = folds[0];
  for (int slot = thread; slot < kSparseKeys; slot += kThreads) {
    probabilities[slot] = pack<T>(keys[slot] >= 0 && denominator > 0.f
                                      ? __fdiv_rn(weights[slot], denominator) : 0.f);
  }
}

}  // namespace source_order_softmax
