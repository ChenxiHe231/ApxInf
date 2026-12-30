// Source-profile routed-expert output rounding. No state or allocation.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace apxinf::nvfp4_moe_source {

// Each token's slots are ordered by expert ID, with slot order as the tie
// breaker. The FC2 all-one weights preserve its unweighted profile output.
static __global__ void metadata(const int32_t* ids, int32_t* slots, float* ones,
                                int routes) {
  const int route = blockIdx.x * blockDim.x + threadIdx.x;
  if (route >= routes) return;
  const int token = route / 8, slot = route % 8;
  int rank = 0;
  for (int other = 0; other < 8; ++other) {
    const int id = ids[token * 8 + other];
    rank += id < ids[route] || (id == ids[route] && other < slot);
  }
  slots[token * 8 + rank] = slot;
  ones[route] = 1.0F;
}

template <bool F16> __device__ float load(uint16_t x) {
  if constexpr (F16) return __half2float(__ushort_as_half(x));
  else return __uint_as_float(uint32_t(x) << 16);
}

template <bool F16> __device__ uint16_t round(float x) {
  if constexpr (F16) return __half_as_ushort(__float2half_rn(x));
  else {
    uint16_t result;
    asm volatile("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(x));
    return result;
  }
}

template <bool F16>
__global__ void combine(const uint16_t* raw, const float* weights,
                        const int32_t* slots, uint16_t* output,
                        size_t count, size_t hidden) {
  const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const size_t token = index / hidden, column = index % hidden;
  float sum = 0.0F;
  for (int rank = 0; rank < 8; ++rank) {
    const size_t route = token * 8 + slots[token * 8 + rank];
    const float value = load<F16>(raw[route * hidden + column]);
    float weighted, next;
    asm volatile("mul.rn.f32 %0, %1, %2;"
                 : "=f"(weighted) : "f"(value), "f"(weights[route]));
    weighted = load<F16>(round<F16>(weighted));
    asm volatile("add.rn.f32 %0, %1, %2;"
                 : "=f"(next) : "f"(sum), "f"(weighted));
    sum = load<F16>(round<F16>(next));
  }
  output[index] = round<F16>(sum);
}

}  // namespace apxinf::nvfp4_moe_source
