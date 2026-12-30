#pragma once
#include "launch.h"
#include <algorithm>
#include <cmath>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
namespace apxinf::cuda_new::grouped_mixer {
template <typename T> __device__ float to_float(T value);
template <> __device__ float to_float(__half value) { return __half2float(value); }
template <> __device__ float to_float(__nv_bfloat16 value) { return __bfloat162float(value); }
template <typename T> __device__ T round_value(float value);
template <> __device__ __half round_value(float value) { return __float2half_rn(value); }
template <> __device__ __nv_bfloat16 round_value(float value) { return __float2bfloat16_rn(value); }
template <typename T> __device__ float rounded(float value) { return to_float(round_value<T>(value)); }
template <typename T> struct alignas(8) Vec4 { T x[4]; };
template <typename T> struct alignas(16) Vec8 { T x[8]; };

// Each stream has its own gamma. The shared gamma row is NOT reused for
// every group. Zero-centered gamma is added to one in FP32 before casting.
template <typename T>
__global__ void norm_kernel(const T* input, const T* gamma, T* out,
                            int groups, int cols, float epsilon) {
  const int group_row = blockIdx.x;
  const int64_t base = static_cast<int64_t>(group_row) * cols;
  const int64_t gamma_base = static_cast<int64_t>(group_row % groups) * cols;
  float sum = 0;
  for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
    float v = to_float(input[base + c]); sum += v * v;
  }
  for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
  __shared__ float warp_sums[8];
  if (!(threadIdx.x & 31)) warp_sums[threadIdx.x / 32] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    sum = threadIdx.x < 8 ? warp_sums[threadIdx.x] : 0;
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (!threadIdx.x) warp_sums[0] = rsqrtf(sum / cols + epsilon);
  }
  __syncthreads();
  for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
    float normalized = to_float(input[base + c]) * warp_sums[0];
    // Prevent fusing normalization * gamma + normalization: the source
    // performs normalization first and multiplies by FP32 (1 + gamma).
    float value = __fmul_rn(normalized, __fadd_rn(1.0f, to_float(gamma[gamma_base + c])));
    out[base + c] = round_value<T>(value);
  }
}

// Explicit ordered reduction: four FP32 accumulators per lane, then a
// row tree of the requested width. Batch/group counts do not select the width.
template <typename T>
__global__ void ordered_norm_kernel(const T* input, const T* gamma, T* output,
                                    int groups, int cols, float epsilon) {
  const int row = blockIdx.x;
  const int64_t base = int64_t(row) * cols;
  const int64_t gamma_base = int64_t(row % groups) * cols;
  float acc[4] = {0, 0, 0, 0};
  for (int chunk = threadIdx.x; chunk * 4 < cols; chunk += blockDim.x) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (chunk * 4 + j < cols) {
        float value = to_float(input[base + chunk * 4 + j]);
        acc[j] = __fadd_rn(acc[j], __fmul_rn(value, value));
      }
    }
  }
  float sum = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
  __shared__ float scratch[512];
  scratch[threadIdx.x] = sum;
  for (int offset = blockDim.x / 2; offset >= 32; offset >>= 1) {
    __syncthreads();
    if (threadIdx.x < offset) {
      sum = __fadd_rn(sum, scratch[threadIdx.x + offset]);
      scratch[threadIdx.x] = sum;
    }
  }
  __syncthreads();
  for (int offset = 16; offset; offset >>= 1) {
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, offset));
  }
  if (!threadIdx.x) {
    float mean = __fmul_rn(sum, 1.0f / cols);
    scratch[0] = rsqrtf(__fadd_rn(mean, epsilon));
  }
  __syncthreads();
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float value = __fmul_rn(
        __fmul_rn(to_float(input[base + c]), scratch[0]),
        __fadd_rn(1.0f, to_float(gamma[gamma_base + c])));
    output[base + c] = round_value<T>(value);
  }
}

// Vectorized ordered RMS norm: identical per-lane accumulation ownership
// (4-element chunks strided by blockDim.x), identical reduction tree, and
// elementwise output arithmetic. Only the memory accesses are vectorized.
template <typename T>
__global__ void ordered_norm_vec_kernel(const T* input, const T* gamma, T* output,
                                        int groups, int cols, float epsilon) {
  const int row = blockIdx.x;
  const int64_t base = int64_t(row) * cols;
  const int64_t gamma_base = int64_t(row % groups) * cols;
  __shared__ __align__(16) T staged[2048];
  float acc[4] = {0, 0, 0, 0};
  const int chunks = cols / 4;
  for (int chunk = threadIdx.x; chunk < chunks; chunk += blockDim.x) {
    const int off = chunk * 4;
    const Vec4<T> v = *reinterpret_cast<const Vec4<T>*>(input + base + off);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float value = to_float(v.x[j]);
      acc[j] = __fadd_rn(acc[j], __fmul_rn(value, value));
    }
    *reinterpret_cast<Vec4<T>*>(&staged[off]) = v;
  }
  float sum = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
  __shared__ float scratch[512];
  scratch[threadIdx.x] = sum;
  for (int offset = blockDim.x / 2; offset >= 32; offset >>= 1) {
    __syncthreads();
    if (threadIdx.x < offset) {
      sum = __fadd_rn(sum, scratch[threadIdx.x + offset]);
      scratch[threadIdx.x] = sum;
    }
  }
  __syncthreads();
  for (int offset = 16; offset; offset >>= 1) {
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, offset));
  }
  if (!threadIdx.x) {
    float mean = __fmul_rn(sum, 1.0f / cols);
    scratch[0] = rsqrtf(__fadd_rn(mean, epsilon));
  }
  __syncthreads();
  const int vecs = cols / 8;
  for (int v = threadIdx.x; v < vecs; v += blockDim.x) {
    const int c0 = v * 8;
    const Vec8<T> sv = *reinterpret_cast<const Vec8<T>*>(&staged[c0]);
    const Vec8<T> gv = *reinterpret_cast<const Vec8<T>*>(gamma + gamma_base + c0);
    Vec8<T> outv;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      outv.x[k] = round_value<T>(__fmul_rn(
          __fmul_rn(to_float(sv.x[k]), scratch[0]),
          __fadd_rn(1.0f, to_float(gv.x[k]))));
    }
    *reinterpret_cast<Vec8<T>*>(output + base + c0) = outv;
  }
}

// Vectorized operation 10: identical arithmetic and reduction tree to
// write_injection_norm_kernel, with vectorized loads/stores and shared
// staging of the written dtype values.
template <typename T>
__global__ void write_injection_norm_vec_kernel(
    const T* residual, const T* block, const T* logits, T* out,
    const T* next_gamma, T* normalized_next, int groups, int cols,
    float next_epsilon) {
  const int group_row = blockIdx.x;
  const int token = group_row / groups;
  const int64_t base = int64_t(group_row) * cols;
  const int64_t block_base = int64_t(token) * cols;
  const float scaled = rounded<T>(to_float(logits[group_row]) / groups);
  const float sigmoid = 1.0f / (1.0f + expf(-scaled));
  const float gate = rounded<T>(2.0f * rounded<T>(sigmoid));
  __shared__ __align__(16) T staged[2048];
  float acc[4] = {0, 0, 0, 0};
  const int chunks = cols / 4;
  for (int chunk = threadIdx.x; chunk < chunks; chunk += blockDim.x) {
    const int off = chunk * 4;
    const Vec4<T> rv = *reinterpret_cast<const Vec4<T>*>(residual + base + off);
    const Vec4<T> bv = *reinterpret_cast<const Vec4<T>*>(block + block_base + off);
    Vec4<T> wv;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float injection = rounded<T>(to_float(bv.x[j]) * gate);
      const float value = to_float(rv.x[j]) + injection;
      const T written = round_value<T>(value);
      wv.x[j] = written;
      const float v = to_float(written);
      acc[j] = __fadd_rn(acc[j], __fmul_rn(v, v));
    }
    *reinterpret_cast<Vec4<T>*>(out + base + off) = wv;
    *reinterpret_cast<Vec4<T>*>(&staged[off]) = wv;
  }
  float sum = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
  __shared__ float scratch[512];
  scratch[threadIdx.x] = sum;
  for (int offset = blockDim.x / 2; offset >= 32; offset >>= 1) {
    __syncthreads();
    if (threadIdx.x < offset) {
      sum = __fadd_rn(sum, scratch[threadIdx.x + offset]);
      scratch[threadIdx.x] = sum;
    }
  }
  __syncthreads();
  for (int offset = 16; offset; offset >>= 1) {
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, offset));
  }
  if (!threadIdx.x) {
    float mean = __fmul_rn(sum, 1.0f / cols);
    scratch[0] = rsqrtf(__fadd_rn(mean, next_epsilon));
  }
  __syncthreads();
  const int64_t gamma_base = int64_t(group_row % groups) * cols;
  const int vecs = cols / 8;
  for (int v = threadIdx.x; v < vecs; v += blockDim.x) {
    const int c0 = v * 8;
    const Vec8<T> sv = *reinterpret_cast<const Vec8<T>*>(&staged[c0]);
    const Vec8<T> gv = *reinterpret_cast<const Vec8<T>*>(next_gamma + gamma_base + c0);
    Vec8<T> nv;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      nv.x[k] = round_value<T>(__fmul_rn(
          __fmul_rn(to_float(sv.x[k]), scratch[0]),
          __fadd_rn(1.0f, to_float(gv.x[k]))));
    }
    *reinterpret_cast<Vec8<T>*>(normalized_next + base + c0) = nv;
  }
}

// Vectorized operation 7 (WriteWithInjectionLogits): per-element arithmetic is
// identical; the per-group gate is recomputed identically per 8-element vector.
template <typename T>
__global__ void write_injection_vec_kernel(const T* input, const T* auxiliary,
                                           const T* weight, T* out, int64_t count,
                                           int groups, int cols) {
  const int cols8 = cols / 8;
  const int64_t total = count / 8;
  for (int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       v < total; v += int64_t(blockDim.x) * gridDim.x) {
    const int64_t group_row = v / cols8;
    const int c8 = int(v - group_row * cols8) * 8;
    const int64_t token = group_row / groups;
    const int64_t i = group_row * cols + c8;
    const int64_t j = token * cols + c8;
    const float scaled = rounded<T>(to_float(weight[group_row]) / groups);
    const float sigmoid = 1.0f / (1.0f + expf(-scaled));
    const float gate = rounded<T>(2.0f * rounded<T>(sigmoid));
    const Vec8<T> iv = *reinterpret_cast<const Vec8<T>*>(input + i);
    const Vec8<T> xv = *reinterpret_cast<const Vec8<T>*>(auxiliary + j);
    Vec8<T> outv;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float injection = rounded<T>(to_float(xv.x[k]) * gate);
      outv.x[k] = round_value<T>(to_float(iv.x[k]) + injection);
    }
    *reinterpret_cast<Vec8<T>*>(out + i) = outv;
  }
}

// Vectorized operation 8 (WriteWithSharedLogits): the per-token rounded group
// gate is computed once per block with the exact scalar expression and the
// per-element injection/write arithmetic is unchanged.
template <typename T>
__global__ void write_shared_vec_kernel(const T* input, const T* auxiliary,
                                        const T* weight, T* out, int groups, int cols) {
  const int group_row = blockIdx.x;
  const int token = group_row / groups;
  __shared__ float shared_gate;
  if (threadIdx.x == 0) {
    float sum = 0;
    for (int g = 0; g < groups; ++g) {
      const int64_t j = int64_t(token) * groups + g;
      sum += rounded<T>(1.0f / (1.0f + expf(-to_float(weight[j]))));
    }
    shared_gate = rounded<T>(sum / groups);
  }
  __syncthreads();
  const float gate = shared_gate;
  const int cols8 = cols / 8;
  const int64_t base = int64_t(group_row) * cols;
  const int64_t block_base = int64_t(token) * cols;
  for (int v = threadIdx.x; v < cols8; v += blockDim.x) {
    const int c = v * 8;
    const Vec8<T> iv = *reinterpret_cast<const Vec8<T>*>(input + base + c);
    const Vec8<T> xv = *reinterpret_cast<const Vec8<T>*>(auxiliary + block_base + c);
    Vec8<T> outv;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float injection = rounded<T>(to_float(xv.x[k]) * gate);
      outv.x[k] = round_value<T>(to_float(iv.x[k]) + injection);
    }
    *reinterpret_cast<Vec8<T>*>(out + base + c) = outv;
  }
}

// Operation 10: fused WriteWithInjectionLogits (operation 7 arithmetic)
// plus the following ordered RMS norm. One block per row (tokens * groups),
// blockDim = reserved lanes, so the ordered reduction and output arithmetic
// are identical to ordered_norm_kernel applied to the written output.
template <typename T>
__global__ void write_injection_norm_kernel(
    const T* residual, const T* block, const T* logits, T* out,
    const T* next_gamma, T* normalized_next, int groups, int cols,
    float next_epsilon) {
  const int group_row = blockIdx.x;
  const int token = group_row / groups;
  const int64_t base = int64_t(group_row) * cols;
  const int64_t block_base = int64_t(token) * cols;
  const float scaled = rounded<T>(to_float(logits[group_row]) / groups);
  const float sigmoid = 1.0f / (1.0f + expf(-scaled));
  const float gate = rounded<T>(2.0f * rounded<T>(sigmoid));
  float acc[4] = {0, 0, 0, 0};
  for (int chunk = threadIdx.x; chunk * 4 < cols; chunk += blockDim.x) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (chunk * 4 + j < cols) {
        const int64_t index = base + chunk * 4 + j;
        const float injection =
            rounded<T>(to_float(block[block_base + chunk * 4 + j]) * gate);
        const float value = to_float(residual[index]) + injection;
        const T written = round_value<T>(value);
        out[index] = written;
        const float v = to_float(written);
        acc[j] = __fadd_rn(acc[j], __fmul_rn(v, v));
      }
    }
  }
  float sum = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
  __shared__ float scratch[512];
  scratch[threadIdx.x] = sum;
  for (int offset = blockDim.x / 2; offset >= 32; offset >>= 1) {
    __syncthreads();
    if (threadIdx.x < offset) {
      sum = __fadd_rn(sum, scratch[threadIdx.x + offset]);
      scratch[threadIdx.x] = sum;
    }
  }
  __syncthreads();
  for (int offset = 16; offset; offset >>= 1) {
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, offset));
  }
  if (!threadIdx.x) {
    float mean = __fmul_rn(sum, 1.0f / cols);
    scratch[0] = rsqrtf(__fadd_rn(mean, next_epsilon));
  }
  __syncthreads();
  const int64_t gamma_base = int64_t(group_row % groups) * cols;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float value = __fmul_rn(
        __fmul_rn(to_float(out[base + c]), scratch[0]),
        __fadd_rn(1.0f, to_float(next_gamma[gamma_base + c])));
    normalized_next[base + c] = round_value<T>(value);
  }
}

template <typename T, int Operation>
__global__ void mixer_kernel(const T* input, const T* auxiliary, const T* weight,
                             T* out, int64_t count, int groups, int cols) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    float value;
    if constexpr (Operation == 1 || Operation == 3) {
      float scaled = rounded<T>(to_float(input[i]) / groups);
      float sigmoid = 1.0f / (1.0f + expf(-scaled));
      if constexpr (Operation == 1) {
        if constexpr (std::is_same<T, __half>::value) {
          // Match FP16 SiLU's FP32 single-division rounding before the cast.
          // Reciprocal then multiply changes halfway results (e.g. -2.724609375).
          value = __fdiv_rn(scaled, __fadd_rn(1.0f, expf(-scaled)));
        } else {
          value = scaled * sigmoid;
        }
      }
      else value = 2.0f * rounded<T>(sigmoid);
    } else if constexpr (Operation == 2) {
      int64_t token = i / cols; int col = i % cols;
      float sum = 0;
      for (int g = 0; g < groups; ++g) {
        int64_t j = (token * groups + g) * cols + col;
        float sigmoid = rounded<T>(1.0f / (1.0f + expf(-to_float(auxiliary[j]))));
        sum += rounded<T>(to_float(input[j]) * sigmoid);
      }
      value = sum / groups;
    } else if constexpr (Operation == 7) {
      // Fused InjectionWeights + Write: the gate is derived from raw logits
      // using the exact GroupInjectionWeights arithmetic before rounding.
      int64_t group_row = i / cols;
      int64_t block_index = (group_row / groups) * cols + i % cols;
      float scaled = rounded<T>(to_float(weight[group_row]) / groups);
      float sigmoid = 1.0f / (1.0f + expf(-scaled));
      float gate = rounded<T>(2.0f * rounded<T>(sigmoid));
      float injection = rounded<T>(to_float(auxiliary[block_index]) * gate);
      value = to_float(input[i]) + injection;
    } else if constexpr (Operation == 8) {
      // Fused unit-normalized Read + Write: mean of dtype-rounded sigmoids of
      // the per-group logits, rounded, then multiplied into the block.
      int64_t group_row = i / cols;
      int64_t token = group_row / groups;
      int64_t col = i % cols;
      float sum = 0;
      for (int g = 0; g < groups; ++g) {
        // The fused Read operand is `[tokens, groups, 1]` (one column).
        int64_t j = token * groups + g;
        sum += rounded<T>(1.0f / (1.0f + expf(-to_float(weight[j]))));
      }
      float gate = rounded<T>(sum / groups);
      int64_t block_index = token * cols + col;
      float injection = rounded<T>(to_float(auxiliary[block_index]) * gate);
      value = to_float(input[i]) + injection;
    } else if constexpr (Operation == 9) {
      // Fused ScaledSilu + pointwise Multiply.
      float scaled = rounded<T>(to_float(input[i]) / groups);
      float sigmoid = 1.0f / (1.0f + expf(-scaled));
      float silu;
      if constexpr (std::is_same<T, __half>::value) {
        silu = __fdiv_rn(scaled, __fadd_rn(1.0f, expf(-scaled)));
      } else {
        silu = scaled * sigmoid;
      }
      const float act = rounded<T>(silu);
      value = __fmul_rn(act, to_float(auxiliary[i]));
    } else {
      int64_t group_row = i / cols;
      int64_t block_index = (group_row / groups) * cols + i % cols;
      float injection = rounded<T>(to_float(auxiliary[block_index]) * to_float(weight[group_row]));
      value = to_float(input[i]) + injection;
    }
    out[i] = round_value<T>(value);
  }
}

template <typename T, bool Ordered = false>
__global__ void dot_gate_kernel(const T* key, const T* query, const T* value,
                                T* output, int groups, int cols, float epsilon,
                                float inverse_sqrt_cols) {
  const int group_row = blockIdx.x;
  const int64_t base = static_cast<int64_t>(group_row) * cols;
  __shared__ float scratch[Ordered ? 512 : 8];
  float sum = 0;
  if constexpr (Ordered) {
    // Source sum for contiguous 16-bit rows: eight FP32 sums per lane,
    // cross-warp halves first, then the decreasing warp shuffle tree.
    float accumulators[8] = {};
    for (int chunk = threadIdx.x; chunk < cols / 8; chunk += blockDim.x) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int64_t index = base + chunk * 8 + i;
        const float product = rounded<T>(__fmul_rn(to_float(key[index]), to_float(query[index])));
        accumulators[i] = __fadd_rn(accumulators[i], product);
      }
    }
    sum = accumulators[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) sum = __fadd_rn(sum, accumulators[i]);
    scratch[threadIdx.x] = sum;
    for (int offset = blockDim.x / 2; offset >= 32; offset >>= 1) {
      __syncthreads();
      if (threadIdx.x < offset) {
        sum = __fadd_rn(sum, scratch[threadIdx.x + offset]);
        scratch[threadIdx.x] = sum;
      }
    }
    __syncthreads();
  } else {
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
      sum += rounded<T>(__fmul_rn(to_float(key[base + c]), to_float(query[base + c])));
    }
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (!(threadIdx.x & 31)) scratch[threadIdx.x / 32] = sum;
    __syncthreads();
  }
  if (threadIdx.x < 32) {
    if constexpr (!Ordered) {
      sum = threadIdx.x < 8 ? scratch[threadIdx.x] : 0;
      for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    } else {
      for (int offset = 16; offset > 0; offset >>= 1)
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, offset));
    }
    if (!threadIdx.x) {
      // Torch CUDA division by a host scalar multiplies by its FP32 reciprocal.
      float dot = rounded<T>(__fmul_rn(rounded<T>(sum), inverse_sqrt_cols));
      float clamped = rounded<T>(fmaxf(fabsf(dot), epsilon));
      float magnitude = rounded<T>(sqrtf(clamped));
      float signed_root = dot == 0 ? 0 : copysignf(magnitude, dot);
      scratch[0] = rounded<T>(1.0f / (1.0f + expf(-signed_root)));
    }
  }
  __syncthreads();
  int64_t value_base = static_cast<int64_t>(group_row / groups) * cols;
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    output[base + c] = round_value<T>(scratch[0] * to_float(value[value_base + c]));
}


// Vectorized 16-bit mixer for group-mean read (Operation 2) and gated write
// (Operation 4). Eight consecutive columns are processed per thread with the
// exact same per-element arithmetic and loop order as mixer_kernel.
template <typename T, int Operation>
__global__ void mixer_vec_kernel(const T* input, const T* auxiliary, const T* weight,
                                 T* out, int tokens, int groups, int cols) {
  struct alignas(16) Vec8 { T x[8]; };
  const int cols8 = cols / 8;
  const int64_t total = static_cast<int64_t>(tokens) * (Operation == 2 ? 1 : groups) * cols8;
  for (int64_t v = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       v < total; v += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    if constexpr (Operation == 2) {
      const int64_t token = v / cols8;
      const int c8 = static_cast<int>(v % cols8) * 8;
      float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (int g = 0; g < groups; ++g) {
        const int64_t j = (token * groups + g) * cols + c8;
        const Vec8 iv = *reinterpret_cast<const Vec8*>(input + j);
        const Vec8 xv = *reinterpret_cast<const Vec8*>(auxiliary + j);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          float sigmoid = rounded<T>(1.0f / (1.0f + expf(-to_float(xv.x[k]))));
          sum[k] += rounded<T>(to_float(iv.x[k]) * sigmoid);
        }
      }
      Vec8 outv;
#pragma unroll
      for (int k = 0; k < 8; ++k) outv.x[k] = round_value<T>(sum[k] / groups);
      *reinterpret_cast<Vec8*>(out + v * 8) = outv;
    } else {
      const int64_t row = v / cols8;
      const int c8 = static_cast<int>(v % cols8) * 8;
      const int64_t i = row * cols + c8;
      const int64_t j = (row / groups) * cols + c8;
      const float w = to_float(weight[row]);
      const Vec8 iv = *reinterpret_cast<const Vec8*>(input + i);
      const Vec8 xv = *reinterpret_cast<const Vec8*>(auxiliary + j);
      Vec8 outv;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float injection = rounded<T>(to_float(xv.x[k]) * w);
        outv.x[k] = round_value<T>(to_float(iv.x[k]) + injection);
      }
      *reinterpret_cast<Vec8*>(out + i) = outv;
    }
  }
}

template <typename T>
cudaError_t launch_typed(const apxinf_grouped_mixer_spec_t& s,
                         const apxinf_grouped_mixer_bindings_t& b) {
  const T* input = static_cast<const T*>(b.input);
  const T* auxiliary = static_cast<const T*>(b.auxiliary);
  const T* weight = static_cast<const T*>(b.weight);
  T* output = static_cast<T*>(b.output);
  auto stream = reinterpret_cast<cudaStream_t>(b.stream);
  if (s.operation == 6) {
    const int lanes = s.reserved == 0 ? 128 : s.reserved;
    const bool vec = s.cols % 8 == 0 && s.cols <= 2048 &&
        ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output) |
          reinterpret_cast<uintptr_t>(weight)) % 16 == 0);
    if (vec)
      ordered_norm_vec_kernel<T><<<s.tokens * s.groups, lanes, 0, stream>>>(input, weight, output, s.groups, s.cols, b.epsilon);
    else
      ordered_norm_kernel<T><<<s.tokens * s.groups, lanes, 0, stream>>>(input, weight, output, s.groups, s.cols, b.epsilon);
  } else if (s.operation == 0) {
    norm_kernel<T><<<s.tokens * s.groups, 256, 0, stream>>>(input, weight, output, s.groups, s.cols, b.epsilon);
  } else if (s.operation == 5) {
    const float inverse_sqrt_cols = static_cast<float>(1.0 / std::sqrt(static_cast<double>(s.cols)));
    if (s.reserved) {
      dot_gate_kernel<T, true><<<s.tokens * s.groups, s.reserved, 0, stream>>>(
          input, auxiliary, weight, output, s.groups, s.cols, b.epsilon, inverse_sqrt_cols);
    } else {
      dot_gate_kernel<T><<<s.tokens * s.groups, 256, 0, stream>>>(
          input, auxiliary, weight, output, s.groups, s.cols, b.epsilon, inverse_sqrt_cols);
    }
  } else if (s.operation == 10) {
    const int lanes = static_cast<int>(s.reserved == 0 ? 128 : s.reserved);
    const bool vec = s.cols % 8 == 0 && s.cols <= 2048 &&
        ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output) |
          reinterpret_cast<uintptr_t>(auxiliary) |
          reinterpret_cast<uintptr_t>(b.next_gamma) |
          reinterpret_cast<uintptr_t>(b.normalized_next)) % 16 == 0);
    if (vec)
      write_injection_norm_vec_kernel<T><<<s.tokens * s.groups, lanes, 0, stream>>>(
          input, auxiliary, weight, output, static_cast<const T*>(b.next_gamma),
          static_cast<T*>(b.normalized_next), s.groups, s.cols, b.epsilon);
    else
      write_injection_norm_kernel<T><<<s.tokens * s.groups, lanes, 0, stream>>>(
          input, auxiliary, weight, output, static_cast<const T*>(b.next_gamma),
          static_cast<T*>(b.normalized_next), s.groups, s.cols, b.epsilon);
  } else {
    const bool aligned = s.cols % 8 == 0 &&
        ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output) |
          reinterpret_cast<uintptr_t>(auxiliary)) % 16 == 0) &&
        (s.operation != 4 || reinterpret_cast<uintptr_t>(weight) % 16 == 0);
    if (aligned && s.operation == 7) {
      const int64_t vectors = int64_t(s.tokens) * s.groups * (s.cols / 8);
      const int blocks = static_cast<int>(std::min<int64_t>((vectors + 255) / 256, 4096));
      write_injection_vec_kernel<T><<<blocks, 256, 0, stream>>>(input, auxiliary, weight, output,
          int64_t(s.tokens) * s.groups * s.cols, s.groups, s.cols);
    } else if (aligned && s.operation == 8) {
      write_shared_vec_kernel<T><<<s.tokens * s.groups, 256, 0, stream>>>(
          input, auxiliary, weight, output, s.groups, s.cols);
    } else if (std::is_same_v<T, __nv_bfloat16> && aligned && (s.operation == 2 || s.operation == 4)) {
      const int64_t vectors = int64_t(s.tokens) * (s.operation == 2 ? 1 : s.groups) * (s.cols / 8);
      int blocks = static_cast<int>(std::min<int64_t>((vectors + 255) / 256, 4096));
      if (s.operation == 2)
        mixer_vec_kernel<T, 2><<<blocks, 256, 0, stream>>>(input, auxiliary, weight, output, s.tokens, s.groups, s.cols);
      else
        mixer_vec_kernel<T, 4><<<blocks, 256, 0, stream>>>(input, auxiliary, weight, output, s.tokens, s.groups, s.cols);
    } else {
      int64_t count = s.tokens * s.cols * ((s.operation == 2) ? 1 : ((s.operation == 4 || s.operation == 7 || s.operation == 8) ? s.groups : 1));
      int blocks = static_cast<int>(std::min<int64_t>((count + 255) / 256, 4096));
#define MIXER(OP) mixer_kernel<T, OP><<<blocks, 256, 0, stream>>>(input, auxiliary, weight, output, count, s.groups, s.cols)
    switch (s.operation) { case 1: MIXER(1); break; case 2: MIXER(2); break; case 3: MIXER(3); break; case 4: MIXER(4); break; case 7: MIXER(7); break; case 8: MIXER(8); break; case 9: MIXER(9); break; }
#undef MIXER
    }
  }
  return cudaGetLastError();
}
}
