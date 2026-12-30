// Fused NVFP4 dequant + single-row GEMV reproducing the exact cuBLAS 13.3
// source-exact reduction orders. Included by source_exact.cu and standalone tests.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "resident_qdq.h"

namespace qwen4::fused_moe {

__device__ __constant__ float kE4M3[128] = {
  0x0.0p+0f, 0x1.0000000000000p-9f, 0x1.0000000000000p-8f, 0x1.8000000000000p-8f, 0x1.0000000000000p-7f, 0x1.4000000000000p-7f, 0x1.8000000000000p-7f, 0x1.c000000000000p-7f,
  0x1.0000000000000p-6f, 0x1.2000000000000p-6f, 0x1.4000000000000p-6f, 0x1.6000000000000p-6f, 0x1.8000000000000p-6f, 0x1.a000000000000p-6f, 0x1.c000000000000p-6f, 0x1.e000000000000p-6f,
  0x1.0000000000000p-5f, 0x1.2000000000000p-5f, 0x1.4000000000000p-5f, 0x1.6000000000000p-5f, 0x1.8000000000000p-5f, 0x1.a000000000000p-5f, 0x1.c000000000000p-5f, 0x1.e000000000000p-5f,
  0x1.0000000000000p-4f, 0x1.2000000000000p-4f, 0x1.4000000000000p-4f, 0x1.6000000000000p-4f, 0x1.8000000000000p-4f, 0x1.a000000000000p-4f, 0x1.c000000000000p-4f, 0x1.e000000000000p-4f,
  0x1.0000000000000p-3f, 0x1.2000000000000p-3f, 0x1.4000000000000p-3f, 0x1.6000000000000p-3f, 0x1.8000000000000p-3f, 0x1.a000000000000p-3f, 0x1.c000000000000p-3f, 0x1.e000000000000p-3f,
  0x1.0000000000000p-2f, 0x1.2000000000000p-2f, 0x1.4000000000000p-2f, 0x1.6000000000000p-2f, 0x1.8000000000000p-2f, 0x1.a000000000000p-2f, 0x1.c000000000000p-2f, 0x1.e000000000000p-2f,
  0x1.0000000000000p-1f, 0x1.2000000000000p-1f, 0x1.4000000000000p-1f, 0x1.6000000000000p-1f, 0x1.8000000000000p-1f, 0x1.a000000000000p-1f, 0x1.c000000000000p-1f, 0x1.e000000000000p-1f,
  0x1.0000000000000p+0f, 0x1.2000000000000p+0f, 0x1.4000000000000p+0f, 0x1.6000000000000p+0f, 0x1.8000000000000p+0f, 0x1.a000000000000p+0f, 0x1.c000000000000p+0f, 0x1.e000000000000p+0f,
  0x1.0000000000000p+1f, 0x1.2000000000000p+1f, 0x1.4000000000000p+1f, 0x1.6000000000000p+1f, 0x1.8000000000000p+1f, 0x1.a000000000000p+1f, 0x1.c000000000000p+1f, 0x1.e000000000000p+1f,
  0x1.0000000000000p+2f, 0x1.2000000000000p+2f, 0x1.4000000000000p+2f, 0x1.6000000000000p+2f, 0x1.8000000000000p+2f, 0x1.a000000000000p+2f, 0x1.c000000000000p+2f, 0x1.e000000000000p+2f,
  0x1.0000000000000p+3f, 0x1.2000000000000p+3f, 0x1.4000000000000p+3f, 0x1.6000000000000p+3f, 0x1.8000000000000p+3f, 0x1.a000000000000p+3f, 0x1.c000000000000p+3f, 0x1.e000000000000p+3f,
  0x1.0000000000000p+4f, 0x1.2000000000000p+4f, 0x1.4000000000000p+4f, 0x1.6000000000000p+4f, 0x1.8000000000000p+4f, 0x1.a000000000000p+4f, 0x1.c000000000000p+4f, 0x1.e000000000000p+4f,
  0x1.0000000000000p+5f, 0x1.2000000000000p+5f, 0x1.4000000000000p+5f, 0x1.6000000000000p+5f, 0x1.8000000000000p+5f, 0x1.a000000000000p+5f, 0x1.c000000000000p+5f, 0x1.e000000000000p+5f,
  0x1.0000000000000p+6f, 0x1.2000000000000p+6f, 0x1.4000000000000p+6f, 0x1.6000000000000p+6f, 0x1.8000000000000p+6f, 0x1.a000000000000p+6f, 0x1.c000000000000p+6f, 0x1.e000000000000p+6f,
  0x1.0000000000000p+7f, 0x1.2000000000000p+7f, 0x1.4000000000000p+7f, 0x1.6000000000000p+7f, 0x1.8000000000000p+7f, 0x1.a000000000000p+7f, 0x1.c000000000000p+7f, 0x1.e000000000000p+7f,
  0x1.0000000000000p+8f, 0x1.2000000000000p+8f, 0x1.4000000000000p+8f, 0x1.6000000000000p+8f, 0x1.8000000000000p+8f, 0x1.a000000000000p+8f, 0x1.c000000000000p+8f, 0x1.e000000000000p+8f,
};
__device__ __constant__ float kCode[16] = {
  0x0.0p+0f, 0x1.0000000000000p-1f, 0x1.0000000000000p+0f, 0x1.8000000000000p+0f, 0x1.0000000000000p+1f, 0x1.8000000000000p+1f, 0x1.0000000000000p+2f, 0x1.8000000000000p+2f,
  -0.0f, -0x1.0000000000000p-1f, -0x1.0000000000000p+0f, -0x1.8000000000000p+0f, -0x1.0000000000000p+1f, -0x1.8000000000000p+1f, -0x1.0000000000000p+2f, -0x1.8000000000000p+2f
};

__device__ __forceinline__ int gate_up_row(int canonical_row, int intermediate) {
    int part = canonical_row / intermediate;
    int part_row = canonical_row % intermediate;
    return (part_row / 64) * 128 + (1 - part) * 64 + part_row % 64;
}

// FC1: n=1024 outputs, k=2048. 8 accumulators (k%8) + exact combine tree.
// One warp handles 4 output rows (8 lanes each). Loads 16-byte chunks shared
// by the 8 lanes of a row; each lane extracts its own nibble.
__global__ void fused_fc1_kernel(const float* __restrict__ a,
                                 const uint8_t* __restrict__ packed,
                                 const uint8_t* __restrict__ scales,
                                 const float* __restrict__ global_ptr, float* __restrict__ out) {
    constexpr int kHidden = 2048, kIntermediate = 512;
    __shared__ float sa[kHidden];
    __shared__ float sE[128];
    __shared__ float sC[16];
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) sa[i] = a[i];
    for (int i = threadIdx.x; i < 128; i += blockDim.x) sE[i] = kE4M3[i];
    if (threadIdx.x < 16) sC[threadIdx.x] = kCode[threadIdx.x];
    __syncthreads();
    const float global = *global_ptr;
    const int lane = threadIdx.x & 31;
    const int u = lane & 7;
    const int row_in_warp = lane >> 3;
    const int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int canonical = warp * 4 + row_in_warp;
    if (canonical >= 2 * kIntermediate) return;
    const int row = gate_up_row(canonical, kIntermediate);
    const uint8_t* prow = packed + size_t(row) * (kHidden / 2);
    const int A = row / 128, R32 = row % 32, R4 = (row / 32) % 4;
    const int sbase = (A * 32) * 512 + R32 * 16 + R4 * 4;
    float acc = 0.0F;
    for (int t4 = 0; t4 < 64; ++t4) {
        const int g = t4 >> 3, c = t4 & 7;
        const uint16_t pair = *reinterpret_cast<const uint16_t*>(prow + g * 128 + u * 16 + 2 * c);
        const int g0 = 2 * t4, g1 = 2 * t4 + 1;
        const float b0 = sE[scales[sbase + (g0 >> 2) * 512 + (g0 & 3)]];
        const float b1 = sE[scales[sbase + (g1 >> 2) * 512 + (g1 & 3)]];
        const int kbase = 32 * t4 + u;
        const float x0 = sa[kbase], x1 = sa[kbase + 8], x2 = sa[kbase + 16], x3 = sa[kbase + 24];
        const float w0 = __fmul_rn(__fmul_rn(sC[pair & 15], b0), global);
        const float w1 = __fmul_rn(__fmul_rn(sC[(pair >> 4) & 15], b0), global);
        const float w2 = __fmul_rn(__fmul_rn(sC[(pair >> 8) & 15], b1), global);
        const float w3 = __fmul_rn(__fmul_rn(sC[(pair >> 12) & 15], b1), global);
        acc = __fmaf_rn(w0, x0, acc);
        acc = __fmaf_rn(w1, x1, acc);
        acc = __fmaf_rn(w2, x2, acc);
        acc = __fmaf_rn(w3, x3, acc);
    }
    float t = acc + __shfl_xor_sync(0xffffffffu, acc, 4, 8);
    float s = t + __shfl_xor_sync(0xffffffffu, t, 2, 8);
    float total = s + __shfl_xor_sync(0xffffffffu, s, 1, 8);
    if (u == 0) out[canonical] = total;
}

// FC2: n=2048 outputs, k=512. 16 accumulators (k%16) + sequential combine.
// One warp handles 2 output rows (16 lanes each); 16-byte loads = 2 groups.
__global__ void fused_fc2_kernel(const float* __restrict__ a,
                                 const uint8_t* __restrict__ packed,
                                 const uint8_t* __restrict__ scales,
                                 const float* __restrict__ global_ptr, float* __restrict__ out) {
    constexpr int kHidden = 2048, kIntermediate = 512;
    __shared__ float sa[kIntermediate];
    __shared__ float sE[128];
    __shared__ float sC[16];
    for (int i = threadIdx.x; i < kIntermediate; i += blockDim.x) sa[i] = a[i];
    for (int i = threadIdx.x; i < 128; i += blockDim.x) sE[i] = kE4M3[i];
    if (threadIdx.x < 16) sC[threadIdx.x] = kCode[threadIdx.x];
    __syncthreads();
    const float global = *global_ptr;
    const int lane = threadIdx.x & 31;
    const int u = lane & 15;
    const int row_in_warp = lane >> 4;
    const int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int row = warp * 2 + row_in_warp;
    if (row >= kHidden) return;
    const uint8_t* prow = packed + size_t(row) * (kIntermediate / 2);
    const int A = row / 128, R32 = row % 32, R4 = (row / 32) % 4;
    const int sbase = (A * 8) * 512 + R32 * 16 + R4 * 4;
    float acc = 0.0F;
    for (int t = 0; t < 16; ++t) {
        const uint8_t byte = prow[u * 16 + t];
        const int g0 = 2 * t, g1 = 2 * t + 1;
        const float b0 = sE[scales[sbase + (g0 >> 2) * 512 + (g0 & 3)]];
        const float b1 = sE[scales[sbase + (g1 >> 2) * 512 + (g1 & 3)]];
        const int kbase = 32 * t + u;
        const float w0 = __fmul_rn(__fmul_rn(sC[byte & 15], b0), global);
        const float w1 = __fmul_rn(__fmul_rn(sC[byte >> 4], b1), global);
        acc = __fmaf_rn(w0, sa[kbase], acc);
        acc = __fmaf_rn(w1, sa[kbase + 16], acc);
    }
    float total = __shfl_sync(0xffffffffu, acc, 0, 16);
    for (int i = 1; i < 16; ++i) total = total + __shfl_sync(0xffffffffu, acc, i, 16);
    if (u == 0) out[row] = total;
}

}  // namespace qwen4::fused_moe
