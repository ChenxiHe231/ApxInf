// Single-token (decode) fused routed-MoE kernels: one launch per stage over
// all 8 routes, no host route sync, no intermediate packed/scales traffic.
// Bit-identical to the reference quantize -> unpack -> GEMM -> swiglu -> ...
// sequence; every arithmetic step keeps the exact source order.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "fused_kernels.cuh"
#include "source_combine.cuh"

namespace qwen4::fused_moe {

__device__ __forceinline__ int decode_expert(const int32_t* ids, int route) {
    const int e = ids[route];
    return (e >= 0 && e < 256) ? e : 0;
}

__device__ __forceinline__ uint8_t nvfp4_code(float x) {
    constexpr float mid[] = {.25F, .75F, 1.25F, 1.75F, 2.5F, 3.5F, 5.0F};
    const float magnitude = fabsf(x);
    uint8_t c = 0;
#pragma unroll
    for (int i = 0; i < 7; ++i) c += magnitude > mid[i] || (magnitude == mid[i] && (i & 1));
    return c | (signbit(x) ? 8 : 0);
}

// Two E4M3 scale bytes to FP32 via the hardware conversion (exact: every
// E4M3 value is representable in F16). Low byte -> .x, high byte -> .y.
__device__ __forceinline__ float2 e4m3x2_f2(uint16_t raw) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw));
    __half2 hh = *reinterpret_cast<__half2*>(&h2);
    return __half22float2(hh);
}

// Stage 1: quantize the token hidden vector for each route's input global
// scale and immediately dequantize to FP32. One block of 512 threads per
// route: four lanes per 16-element group (g = tid/4), so each lane handles 4
// elements and the group peak is an exact fmaxf shuffle tree. out[route][k].
template <bool F16>
__global__ void decode_quant_act1(const uint16_t* __restrict__ input,
                                  const int32_t* __restrict__ ids,
                                  const float* __restrict__ global_base,
                                  float* __restrict__ out) {
    constexpr int kHidden = 2048;
    __shared__ float sC[16];
    const int route = blockIdx.x;
    if (threadIdx.x < 16) sC[threadIdx.x] = kCode[threadIdx.x];
    __syncthreads();
    const int g = threadIdx.x >> 2;  // 0..127
    const int u = threadIdx.x & 3;   // element quarter within the group
    const float global = global_base[decode_expert(ids, route)];
    const uint16_t* src = input + g * 16 + u * 4;
    float values[4], peak = 0.0F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        values[j] = apxinf::nvfp4_moe_source::load<F16>(src[j]);
        peak = fmaxf(peak, fabsf(values[j]));
    }
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1, 4));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2, 4));
    const __nv_fp8_e4m3 sf(fminf(448.0F, __fdiv_rn(__fdiv_rn(peak, 6.0F), global)));
    const float combined = __fmul_rn(static_cast<float>(sf), global);
    float* dst = out + route * kHidden + g * 16 + u * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float q = combined == 0 ? 0.0F : __fdiv_rn(values[j], combined);
        dst[j] = __fmul_rn(sC[nvfp4_code(q)], combined);
    }
}

// Stage 2: FC1 (n=1024, k=2048) for all 8 routes in one launch.
// 32 blocks per route, 256 threads; 32 canonical rows per block map to 32
// consecutive weight rows sharing one scale swizzle group (A, R4), so the
// block preloads its scales into shared memory. Weights are stored in the
// decode-repacked nibble order (see nvfp4_weights.rs), so each lane reads its
// 16-byte chunk coalesced with no shuffles; per-lane FMA order and the width-8
// reduction tree are identical to the reference.
__global__ void decode_fc1_kernel(const float* __restrict__ a,
                                  const uint8_t* __restrict__ packed_base,
                                  const uint8_t* __restrict__ scales_base,
                                  const float* __restrict__ global_base,
                                  const int32_t* __restrict__ ids,
                                  float* __restrict__ out) {
    constexpr int kHidden = 2048, kIntermediate = 512;
    const int route = blockIdx.x >> 5;
    const int blk = blockIdx.x & 31;
    const int e = decode_expert(ids, route);
    __shared__ float sa[kHidden];
    __shared__ float sC[16];
    __shared__ uint32_t sS[32][32];
    const float* src = a + route * kHidden;
    // Transposed layout: sa[t4*32 + u*4 + j] = a[32*t4 + u + 8*j], so each lane
    // reads its 4 activation values with one float4 load.
    for (int idx = threadIdx.x; idx < kHidden; idx += blockDim.x) {
        const int k = (idx >> 5) * 32 + ((idx & 31) >> 2) + ((idx & 3) << 3);
        sa[idx] = src[k];
    }
    if (threadIdx.x < 16) sC[threadIdx.x] = kCode[threadIdx.x];
    const int base_row = gate_up_row(blk * 32, kIntermediate);
    const int A = base_row / 128, R4 = (base_row / 32) % 4;
    const uint8_t* scales = scales_base + size_t(e) * (2 * kIntermediate * kHidden / 16);
    {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int G = warp + k * 8;
            sS[G][lane] = *reinterpret_cast<const uint32_t*>(
                scales + (A * 32 + G) * 512 + lane * 16 + R4 * 4);
        }
    }
    __syncthreads();
    const float global = global_base[e];
    const int lane = threadIdx.x & 31;
    const int u = lane & 7;
    const int row_in_warp = lane >> 3;
    const int warp = threadIdx.x >> 5;
    const int R32 = warp * 4 + row_in_warp;
    const int row = base_row + R32;
    const uint8_t* packed = packed_base + size_t(e) * (2 * kIntermediate * kHidden / 2);
    const uint8_t* prow = packed + size_t(row) * (kHidden / 2);
    float acc = 0.0F;
    // Issue all eight 16-byte group loads up front so DRAM latency overlaps
    // the compute loop instead of serialising per group.
    uint4 groups[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) groups[g] = *reinterpret_cast<const uint4*>(prow + g * 128 + u * 16);
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const uint32_t words[4] = {groups[g].x, groups[g].y, groups[g].z, groups[g].w};
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int t4 = g * 8 + c;
            const uint32_t h = (words[c >> 1] >> (16 * (c & 1))) & 0xffffu;
            const uint16_t raw = uint16_t((sS[t4 >> 1][R32] >> (16 * (c & 1))) & 0xffffu);
            const float2 bb = e4m3x2_f2(raw);
            const float4 xv = *reinterpret_cast<const float4*>(&sa[t4 * 32 + u * 4]);
            const float w0 = __fmul_rn(__fmul_rn(sC[h & 15], bb.x), global);
            const float w1 = __fmul_rn(__fmul_rn(sC[(h >> 4) & 15], bb.x), global);
            const float w2 = __fmul_rn(__fmul_rn(sC[(h >> 8) & 15], bb.y), global);
            const float w3 = __fmul_rn(__fmul_rn(sC[h >> 12], bb.y), global);
            acc = __fmaf_rn(w0, xv.x, acc);
            acc = __fmaf_rn(w1, xv.y, acc);
            acc = __fmaf_rn(w2, xv.z, acc);
            acc = __fmaf_rn(w3, xv.w, acc);
        }
    }
    float t = acc + __shfl_xor_sync(0xffffffffu, acc, 4, 8);
    float s = t + __shfl_xor_sync(0xffffffffu, t, 2, 8);
    float total = s + __shfl_xor_sync(0xffffffffu, s, 1, 8);
    if (u == 0) out[route * (2 * kIntermediate) + blk * 32 + R32] = total;
}

// Stage 3: swiglu (with source F16/BF16 roundings) fused with the FC2 input
// activation QDQ. One block of 512 threads per route.
template <bool F16>
__global__ void decode_swiglu_qdq(const float* __restrict__ fc1,
                                  const float* __restrict__ global_base,
                                  const int32_t* __restrict__ ids,
                                  float* __restrict__ out) {
    constexpr int kIntermediate = 512;
    __shared__ float sact[kIntermediate];
    __shared__ float sC[16];
    const int route = blockIdx.x;
    const int i = threadIdx.x;  // 0..511
    const float global = global_base[decode_expert(ids, route)];
    const float* c = fc1 + route * (2 * kIntermediate);
    if (i < 16) sC[i] = kCode[i];
    const float gate = apxinf::nvfp4_moe_source::load<F16>(apxinf::nvfp4_moe_source::round<F16>(c[i]));
    const float up = apxinf::nvfp4_moe_source::load<F16>(apxinf::nvfp4_moe_source::round<F16>(c[i + kIntermediate]));
    const float value = __fdiv_rn(gate, __fadd_rn(1.0F, expf(-gate)));
    const float activated = apxinf::nvfp4_moe_source::load<F16>(apxinf::nvfp4_moe_source::round<F16>(value));
    sact[i] = apxinf::nvfp4_moe_source::load<F16>(
        apxinf::nvfp4_moe_source::round<F16>(__fmul_rn(activated, up)));
    __syncthreads();
    {
        // Quantize each 16-element group with 16 lanes (one element per lane):
        // the group max is an exact fmaxf tree, so the result is bit-identical
        // while the 16-element serial loop is removed.
        const int g = threadIdx.x >> 4;
        const int j = threadIdx.x & 15;
        const float value = sact[g * 16 + j];
        float peak = fabsf(value);
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 8, 16));
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 4, 16));
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2, 16));
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1, 16));
        const __nv_fp8_e4m3 sf(fminf(448.0F, __fdiv_rn(__fdiv_rn(peak, 6.0F), global)));
        const float combined = __fmul_rn(static_cast<float>(sf), global);
        const float q = combined == 0 ? 0.0F : __fdiv_rn(value, combined);
        out[route * kIntermediate + g * 16 + j] = __fmul_rn(sC[nvfp4_code(q)], combined);
    }
}

// Stage 4: FC2 (n=2048, k=512) for all 8 routes, fused with the route output
// rounding/scatter. 64 blocks per route, 256 threads; 32 rows per block (two
// 16-row passes) so each block covers one full scale swizzle group (A, R4,
// R32=0..31). Weights are stored in the decode-repacked nibble order (see
// nvfp4_weights.rs), so each lane reads its 16-byte chunk coalesced with no
// shuffles.
template <bool F16>
__global__ void decode_fc2_kernel(const float* __restrict__ a,
                                  const uint8_t* __restrict__ packed_base,
                                  const uint8_t* __restrict__ scales_base,
                                  const float* __restrict__ global_base,
                                  const int32_t* __restrict__ ids,
                                  uint16_t* __restrict__ routed) {
    constexpr int kHidden = 2048, kIntermediate = 512;
    const int route = blockIdx.x >> 6;
    const int blk = blockIdx.x & 63;
    const int e = decode_expert(ids, route);
    __shared__ float2 sa2[256];
    __shared__ float sC[16];
    __shared__ uint32_t sS[8][32];
    const float* src = a + route * kIntermediate;
    {
        const int tid = threadIdx.x;  // 0..255
        const int t = tid >> 4, uu = tid & 15;
        sa2[tid] = make_float2(src[32 * t + uu], src[32 * t + 16 + uu]);
    }
    if (threadIdx.x < 16) sC[threadIdx.x] = kCode[threadIdx.x];
    const int base_row = blk * 32;
    const uint8_t* scales = scales_base + size_t(e) * (kHidden * kIntermediate / 16);
    {
        const int G = threadIdx.x >> 5, r = threadIdx.x & 31;
        const int row = base_row + r;
        const int rowA = row / 128, rowR4 = (row / 32) % 4, R32 = row % 32;
        sS[G][r] = *reinterpret_cast<const uint32_t*>(
            scales + (rowA * 8 + G) * 512 + R32 * 16 + rowR4 * 4);
    }
    __syncthreads();
    const float global = global_base[e];
    const int lane = threadIdx.x & 31;
    const int u = lane & 15;
    const int row_in_warp = lane >> 4;
    const int warp = threadIdx.x >> 5;
    const uint8_t* packed = packed_base + size_t(e) * (kHidden * kIntermediate / 2);
    const int rloc0 = warp * 2 + row_in_warp;
    const int rloc1 = rloc0 + 16;
    // Prefetch both row weight chunks before the compute loop.
    const uint4 m0 = *reinterpret_cast<const uint4*>(
        packed + size_t(base_row + rloc0) * (kIntermediate / 2) + u * 16);
    const uint4 m1 = *reinterpret_cast<const uint4*>(
        packed + size_t(base_row + rloc1) * (kIntermediate / 2) + u * 16);
    // Both rows' accumulators and lane reductions are interleaved: each row keeps
    // the exact source FMA and shuffle-add order, while the two independent
    // dependency chains hide the FMA / shuffle latency (~21% faster per call).
    float acc0 = 0.0F, acc1 = 0.0F;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        const uint32_t word0 = t < 4 ? m0.x : t < 8 ? m0.y : t < 12 ? m0.z : m0.w;
        const uint32_t word1 = t < 4 ? m1.x : t < 8 ? m1.y : t < 12 ? m1.z : m1.w;
        const uint32_t byte0 = (word0 >> (8 * (t & 3))) & 0xffu;
        const uint32_t byte1 = (word1 >> (8 * (t & 3))) & 0xffu;
        const uint16_t raw0 = uint16_t((sS[t >> 1][rloc0] >> (16 * (t & 1))) & 0xffffu);
        const uint16_t raw1 = uint16_t((sS[t >> 1][rloc1] >> (16 * (t & 1))) & 0xffffu);
        const float2 bb0 = e4m3x2_f2(raw0);
        const float2 bb1 = e4m3x2_f2(raw1);
        const float2 xv = sa2[t * 16 + u];
        const float a0 = __fmul_rn(__fmul_rn(sC[byte0 & 15], bb0.x), global);
        const float a1 = __fmul_rn(__fmul_rn(sC[byte0 >> 4], bb0.y), global);
        const float b0 = __fmul_rn(__fmul_rn(sC[byte1 & 15], bb1.x), global);
        const float b1 = __fmul_rn(__fmul_rn(sC[byte1 >> 4], bb1.y), global);
        acc0 = __fmaf_rn(a0, xv.x, acc0);
        acc1 = __fmaf_rn(b0, xv.x, acc1);
        acc0 = __fmaf_rn(a1, xv.y, acc0);
        acc1 = __fmaf_rn(b1, xv.y, acc1);
    }
    float total0 = __shfl_sync(0xffffffffu, acc0, 0, 16);
    float total1 = __shfl_sync(0xffffffffu, acc1, 0, 16);
#pragma unroll
    for (int i = 1; i < 16; ++i) {
        total0 = total0 + __shfl_sync(0xffffffffu, acc0, i, 16);
        total1 = total1 + __shfl_sync(0xffffffffu, acc1, i, 16);
    }
    if (u == 0) {
        routed[route * kHidden + base_row + rloc0] =
            apxinf::nvfp4_moe_source::round<F16>(total0);
        routed[route * kHidden + base_row + rloc1] =
            apxinf::nvfp4_moe_source::round<F16>(total1);
    }
}

// Stage 5: metadata (expert-id-ordered route ranking) fused with combine.
template <bool F16>
__global__ void decode_combine(const uint16_t* __restrict__ raw,
                               const float* __restrict__ weights,
                               const int32_t* __restrict__ ids,
                               uint16_t* __restrict__ output) {
    constexpr int kHidden = 2048;
    __shared__ int s_slots[8];
    if (threadIdx.x < 8) {
        const int slot = threadIdx.x;
        int rank = 0;
        for (int other = 0; other < 8; ++other) {
            const int id = ids[other];
            rank += id < ids[slot] || (id == ids[slot] && other < slot);
        }
        s_slots[rank] = slot;
    }
    __syncthreads();
    const int col = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= kHidden) return;
    float sum = 0.0F;
    for (int rank = 0; rank < 8; ++rank) {
        const int route = s_slots[rank];
        const float value = apxinf::nvfp4_moe_source::load<F16>(raw[route * kHidden + col]);
        // Route probabilities are rounded to the input dtype before use; the
        // decode path skips the two host-side casts and rounds here instead.
        const float weight = apxinf::nvfp4_moe_source::load<F16>(
            apxinf::nvfp4_moe_source::round<F16>(weights[route]));
        float weighted;
        asm volatile("mul.rn.f32 %0, %1, %2;" : "=f"(weighted) : "f"(value), "f"(weight));
        weighted = apxinf::nvfp4_moe_source::load<F16>(apxinf::nvfp4_moe_source::round<F16>(weighted));
        float next;
        asm volatile("add.rn.f32 %0, %1, %2;" : "=f"(next) : "f"(sum), "f"(weighted));
        sum = apxinf::nvfp4_moe_source::load<F16>(apxinf::nvfp4_moe_source::round<F16>(next));
    }
    output[col] = apxinf::nvfp4_moe_source::round<F16>(sum);
}

// Stage 5: metadata (expert-id-ordered route ranking) fused with the source
// combine and the single-group shared-expert write (`WriteWithSharedLogits`,
// groups == 1). Arithmetic is identical to `decode_combine` followed by
// `mixer_kernel<T, 8>`: the residual is the rounded combine result, the gate
// is the source-rounded sigmoid of the rounded shared logit, the block product
// is rounded before the residual add, and the final value rounds once.
template <bool F16>
__global__ void decode_combine_shared_write(const uint16_t* __restrict__ raw,
                                            const float* __restrict__ weights,
                                            const int32_t* __restrict__ ids,
                                            const uint16_t* __restrict__ block,
                                            const uint16_t* __restrict__ logits,
                                            uint16_t* __restrict__ output) {
    constexpr int kHidden = 2048;
    __shared__ int s_slots[8];
    __shared__ float s_gate;
    if (threadIdx.x < 8) {
        const int slot = threadIdx.x;
        int rank = 0;
        for (int other = 0; other < 8; ++other) {
            const int id = ids[other];
            rank += id < ids[slot] || (id == ids[slot] && other < slot);
        }
        s_slots[rank] = slot;
    }
    if (threadIdx.x == 0) {
        const float sigmoid = 1.0f / (1.0f + expf(-apxinf::nvfp4_moe_source::load<F16>(logits[0])));
        const float rounded = apxinf::nvfp4_moe_source::load<F16>(
            apxinf::nvfp4_moe_source::round<F16>(sigmoid));
        const float sum = 0.0f + rounded;
        s_gate = apxinf::nvfp4_moe_source::load<F16>(
            apxinf::nvfp4_moe_source::round<F16>(sum / 1.0f));
    }
    __syncthreads();
    const int col = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= kHidden) return;
    float sum = 0.0F;
    for (int rank = 0; rank < 8; ++rank) {
        const int route = s_slots[rank];
        const float value = apxinf::nvfp4_moe_source::load<F16>(raw[route * kHidden + col]);
        const float weight = apxinf::nvfp4_moe_source::load<F16>(
            apxinf::nvfp4_moe_source::round<F16>(weights[route]));
        float weighted;
        asm volatile("mul.rn.f32 %0, %1, %2;" : "=f"(weighted) : "f"(value), "f"(weight));
        weighted = apxinf::nvfp4_moe_source::load<F16>(
            apxinf::nvfp4_moe_source::round<F16>(weighted));
        float next;
        asm volatile("add.rn.f32 %0, %1, %2;" : "=f"(next) : "f"(sum), "f"(weighted));
        sum = apxinf::nvfp4_moe_source::load<F16>(
            apxinf::nvfp4_moe_source::round<F16>(next));
    }
    const float residual = apxinf::nvfp4_moe_source::load<F16>(
        apxinf::nvfp4_moe_source::round<F16>(sum));
    const float injection = apxinf::nvfp4_moe_source::load<F16>(
        apxinf::nvfp4_moe_source::round<F16>(
            apxinf::nvfp4_moe_source::load<F16>(block[col]) * s_gate));
    output[col] = apxinf::nvfp4_moe_source::round<F16>(residual + injection);
}

}  // namespace qwen4::fused_moe
