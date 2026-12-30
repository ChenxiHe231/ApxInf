// Copyright 2026 ApxInf contributors.

#include "gemv.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace apxinf::cuda_new::gemm {
namespace {
// One warp per output row, four rows per block, 16-byte loads.
//
// The shape of this kernel is set by what the first attempt got wrong. One
// block per row with scalar loads gave each thread ~20 bytes of work over
// 10240 blocks, and launch plus per-element conversion overhead buried the
// memory traffic it was trying to optimize. Here each thread issues 16-byte
// vector loads and carries ~160 bytes, and the block count drops 4x.
//
// The activation is read from global rather than staged in shared: staging
// makes every block re-read the same K bytes, which at N=10240 is 52 MB of
// redundant traffic -- as much as the weights.
//
// Paired conversion (fp8x2 -> half2): one cvt per two elements. Round-00
// ncu had the scalar-convert version at 58% SM; pairing dropped it to 24.5%
// (141.7 vs 153 us). fp8->half is exact and the f32 accumulation order is
// unchanged, so the sum is bit-identical to the scalar version. A second
// accumulator chain (ILP) was tried on top and rejected: 89.38 vs 89.79
// ms/tok end to end -- the kernel is latency-bound on loads, not FMA -- and
// the reordered sum moved generated tokens, breaking the bit-identity gate
// (round-02).
//
// Software prefetch instead: issue the next iteration's two loads before
// converting the current one, so the load latency overlaps the 32 FMAs.
// The values and their accumulation order are untouched -- only the issue
// distance moves -- so this stays bit-identical.
__global__ void fp8_gemv_kernel(const uint4* __restrict__ weight,
                                const uint4* __restrict__ activation,
                                __nv_bfloat16* __restrict__ output, int n,
                                int k_vectors, float alpha) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= n) return;

  const uint4* weight_row = weight + (long long)row * k_vectors;
  float sum = 0.0f;
  int index = lane;
  uint4 w = index < k_vectors ? weight_row[index] : uint4{0, 0, 0, 0};
  uint4 a = index < k_vectors ? activation[index] : uint4{0, 0, 0, 0};
  while (index < k_vectors) {
    const int next = index + 32;
    uint4 w_next{0, 0, 0, 0};
    uint4 a_next{0, 0, 0, 0};
    if (next < k_vectors) {
      w_next = weight_row[next];
      a_next = activation[next];
    }
    const __nv_fp8x2_storage_t* wp =
        reinterpret_cast<const __nv_fp8x2_storage_t*>(&w);
    const __nv_fp8x2_storage_t* ap =
        reinterpret_cast<const __nv_fp8x2_storage_t*>(&a);
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
      const __half2 wh =
          __half2(__nv_cvt_fp8x2_to_halfraw2(wp[pair], __NV_E4M3));
      const __half2 ah =
          __half2(__nv_cvt_fp8x2_to_halfraw2(ap[pair], __NV_E4M3));
      sum += __low2float(wh) * __low2float(ah);
      sum += __high2float(wh) * __high2float(ah);
    }
    w = w_next;
    a = a_next;
    index = next;
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  }
  if (lane == 0) output[row] = __float2bfloat16(alpha * sum);
}

__global__ void fp8_gemv_shared_kernel(const uint4* __restrict__ weight,
                                      const uint4* __restrict__ activation,
                                      __nv_bfloat16* __restrict__ output, int rows,
                                      int vectors, float alpha) {
  extern __shared__ float activation_shared[];
  for (int index = threadIdx.x; index < vectors; index += blockDim.x) {
    const uint4 packed = activation[index];
    const auto* codes = reinterpret_cast<const __nv_fp8_storage_t*>(&packed);
#pragma unroll
    for (int element = 0; element < 16; ++element)
      activation_shared[(index / 32) * 512 + element * 32 + index % 32] =
          __half2float(__nv_cvt_fp8_to_halfraw(codes[element], __NV_E4M3));
  }
  __syncthreads();
  const int lane = threadIdx.x % 32;
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows) return;
  float sum = 0.0f;
  for (int index = lane; index < vectors; index += 32) {
    const uint4 packed = weight[(long long)row * vectors + index];
    const auto* codes = reinterpret_cast<const __nv_fp8_storage_t*>(&packed);
#pragma unroll
    for (int element = 0; element < 16; ++element)
      sum += __half2float(__nv_cvt_fp8_to_halfraw(codes[element], __NV_E4M3)) *
             activation_shared[(index / 32) * 512 + element * 32 + lane];
  }
  for (int offset = 16; offset > 0; offset >>= 1)
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  if (lane == 0) output[row] = __float2bfloat16(alpha * sum);
}

// E2M1 magnitudes indexed by the low three bits; bit 3 is the sign.
__constant__ float kE2M1Table[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

__device__ __forceinline__ float from_e4m3(uint8_t code) {
  return __half2float(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3));
}

__device__ __forceinline__ int unpack_e2m1_int8(unsigned selector) {
  const unsigned magnitudes = __byte_perm(0x03020100, 0x0c080604, selector & 0x7777);
  const unsigned signs = __byte_perm(0x0000ff00, 0, (selector >> 3) & 0x1111);
  return static_cast<int>(__vsub4(magnitudes ^ signs, signs));
}

// One warp per output row, four rows per block, 16-byte loads.
//
// Each uint4 carries 32 FP4 values, which is exactly two scale blocks, so the
// scale lookup is two loads per vector rather than one per element.
//
// FP4 decodes by bit placement, not by table or cvt. sm_110 has no FP4
// hardware convert: __nv_cvt_fp4x2_to_halfraw2 compiles to a LOP3 sea that
// left this kernel at 96% SM / 6% memory, 994 us for the down projection
// (round-01 ncu, 01-gemv-hwcvt.ncu-rep). A __constant__ table per nibble is
// as bad through a different pipe: 32 divergent constant-cache reads per
// warp (round-01, 01-gemv-slow.ncu-rep, 4.7 ms).
//
// The placement trick: an E2M1 nibble scattered into a binary16 as
// [sign<<15 | exp<<10..9 | man<<9] reads as the FP4 value scaled by 2^-14,
// for normals and subnormals both. One shift-mask pair per element plus one
// exact power-of-two multiply recovers the value; all of it dual-issues as
// plain ALU.
__global__ void nvfp4_gemv_kernel(const uint4* __restrict__ weight,
                                  const uint8_t* __restrict__ weight_scales,
                                  const uint4* __restrict__ activation,
                                  const uint8_t* __restrict__ activation_scales,
                                  __nv_bfloat16* __restrict__ output, int n,
                                  int k_vectors, float alpha) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= n) return;

  const uint4* weight_row = weight + (long long)row * k_vectors;
  const uint8_t* weight_scale_row =
      weight_scales + (long long)row * k_vectors * 2;

  // Both nibbles of one packed byte, placed into a half2. Exact.
  const auto pair_to_half2 = [](uint32_t byte) -> __half2 {
    const uint32_t bits = ((byte & 0x07u) << 9) | ((byte & 0x08u) << 12) |
                          ((byte & 0x70u) << 21) | ((byte & 0x80u) << 24);
    return *reinterpret_cast<const __half2*>(&bits);
  };
  constexpr float kRescale = 16384.0f;  // 2^14, exact

  float sum = 0.0f;
  for (int index = lane; index < k_vectors; index += 32) {
    const uint4 w = weight_row[index];
    const uint4 a = activation[index];
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&w);
    const uint8_t* ab = reinterpret_cast<const uint8_t*>(&a);

#pragma unroll
    for (int block = 0; block < 2; ++block) {
      float accumulator = 0.0f;
#pragma unroll
      for (int byte = 0; byte < 8; ++byte) {
        const int offset = block * 8 + byte;
        const __half2 wh = pair_to_half2(wb[offset]);
        const __half2 ah = pair_to_half2(ab[offset]);
        // One 2^28 rescale per product pair keeps the f32 accumulation
        // order of the reference kernel: (w*2^-14)*(a*2^-14)*2^28 == w*a
        // exactly, because every intermediate is a power-of-two scaling
        // of an exactly-representable value.
        accumulator = fmaf(__low2float(wh) * __low2float(ah),
                           kRescale * kRescale, accumulator);
        accumulator = fmaf(__high2float(wh) * __high2float(ah),
                           kRescale * kRescale, accumulator);
      }
      const int scale_index = index * 2 + block;
      sum += accumulator * from_e4m3(weight_scale_row[scale_index]) *
             from_e4m3(activation_scales[scale_index]);
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  }
  if (lane == 0) output[row] = __float2bfloat16(alpha * sum);
}

__global__ void nvfp4_dp4a_gemv_kernel(
    const uint4* __restrict__ weight, const uint8_t* __restrict__ weight_scales,
    const uint4* __restrict__ activation, const uint8_t* __restrict__ activation_scales,
    __nv_bfloat16* __restrict__ output, int n, int k_vectors, float alpha) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= n) return;
  const uint4* weight_row = weight + (long long)row * k_vectors;
  const uint8_t* weight_scale_row = weight_scales + (long long)row * k_vectors * 2;
  float sum = 0.0f;
  for (int index = lane; index < k_vectors; index += 32) {
    const uint4 w = weight_row[index];
    const uint4 a = activation[index];
    const auto* weight_words = reinterpret_cast<const uint16_t*>(&w);
    const auto* activation_words = reinterpret_cast<const uint16_t*>(&a);
#pragma unroll
    for (int block = 0; block < 2; ++block) {
      int accumulator = 0;
#pragma unroll
      for (int word = 0; word < 4; ++word) {
        accumulator = __dp4a(
            unpack_e2m1_int8(weight_words[block * 4 + word]),
            unpack_e2m1_int8(activation_words[block * 4 + word]), accumulator);
      }
      const int scale_index = index * 2 + block;
      sum += static_cast<float>(accumulator) * 0.25f *
             from_e4m3(weight_scale_row[scale_index]) *
             from_e4m3(activation_scales[scale_index]);
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  }
  if (lane == 0) output[row] = __float2bfloat16(alpha * sum);
}

}  // namespace

int nvfp4_gemv(const void* weight, const void* weight_scales,
               const void* activation, const void* activation_scales,
               void* output, int n, int k, float alpha, cudaStream_t stream) {
  if (n <= 0 || k <= 0) return -1;
  // 16-byte loads cover 32 FP4 values, which is two whole scale blocks.
  if (k % 32 != 0) return -2;
  constexpr int kRowsPerBlock = 4;
  const int threads = kRowsPerBlock * 32;
  const int blocks = (n + kRowsPerBlock - 1) / kRowsPerBlock;
  const char* dp4a_flag = std::getenv("APXINF_QWEN38_NVFP4_DP4A");
  if (dp4a_flag != nullptr && std::strcmp(dp4a_flag, "1") == 0 &&
      reinterpret_cast<uintptr_t>(weight) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(activation) % 16 == 0) {
    nvfp4_dp4a_gemv_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint4*>(weight),
        static_cast<const uint8_t*>(weight_scales),
        static_cast<const uint4*>(activation),
        static_cast<const uint8_t*>(activation_scales),
        static_cast<__nv_bfloat16*>(output), n, k / 32, alpha);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
  }
  nvfp4_gemv_kernel<<<blocks, threads, 0, stream>>>(
      static_cast<const uint4*>(weight),
      static_cast<const uint8_t*>(weight_scales),
      static_cast<const uint4*>(activation),
      static_cast<const uint8_t*>(activation_scales),
      static_cast<__nv_bfloat16*>(output), n, k / 32, alpha);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

int fp8_gemv(const void* weight, const void* activation, void* output, int n,
             int k, float alpha, cudaStream_t stream) {
  if (n <= 0 || k <= 0) return -1;
  // 16-byte loads need K to be a multiple of 16. Every projection in this
  // model satisfies that; reject rather than silently scalarize.
  if (k % 16 != 0) return -2;
  // FP8 decode projections are memory-bound and launch thousands of small
  // output-row blocks. Eight independent warps per block cuts the grid in
  // half while preserving the one-warp-per-row reduction.
  constexpr int kRowsPerBlock = 8;
  const int threads = kRowsPerBlock * 32;
  const int blocks = (n + kRowsPerBlock - 1) / kRowsPerBlock;
  const char* shared = std::getenv("APXINF_FP8_GEMV_SHARED");
  if (shared != nullptr && std::strcmp(shared, "1") == 0 &&
      k % 512 == 0 && k <= 8192 && n <= 6144) {
    fp8_gemv_shared_kernel<<<blocks, threads, k * sizeof(float), stream>>>(
        static_cast<const uint4*>(weight), static_cast<const uint4*>(activation),
        static_cast<__nv_bfloat16*>(output), n, k / 16, alpha);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
  }
  fp8_gemv_kernel<<<blocks, threads, 0, stream>>>(
      static_cast<const uint4*>(weight), static_cast<const uint4*>(activation),
      static_cast<__nv_bfloat16*>(output), n, k / 16, alpha);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}


// Bit-exact BF16 GEMV matching cuBLAS PEDANTIC m=1 GEMM for NK weights
// [N, K] (CUBLAS_GEMM_DEFAULT, single K pass). Exact rule recovered from F32
// probes (scratch/probe_c2.cu, probe_groups.cu, probe_hc3.cu):
// K is consumed in ascending 16-element groups. For each group, with incoming
// FP32 accumulator C, the grid exponent is
//   E = max( floor_log2|C| (if C != 0),
//            max_i ( floor_log2|w_i| + floor_log2|x_i| ) )
// computed from the bf16 exponent fields. Every addend (C and the 16 exact
// bf16 products) is truncated toward zero on grid 2^(E-25), summed exactly in
// int32, and the sum converts back to FP32 round-toward-zero on the same grid.
// The fast path is branchless; out-of-range exponents (or subnormal inputs)
// are recomputed by a cold slow path. Weights are staged through shared memory
// with coalesced 16-byte loads (256 rows/block, KC=128).

__device__ __noinline__ float hc_wide16_slow_row(
    const __nv_bfloat16* w, const __nv_bfloat16* x, int k) {
  double C = 0.0;
  for (int t = 0; t < k; t += 16) {
    int E = -100000;
    double p[16];
    for (int i = 0; i < 16; ++i) {
      double wv = (double)__bfloat162float(w[t + i]);
      double xv = (double)__bfloat162float(x[t + i]);
      p[i] = wv * xv;
      if (wv != 0.0 && xv != 0.0) {
        int e = (int)ilogb(fabs(wv)) + (int)ilogb(fabs(xv));
        if (e > E) E = e;
      }
    }
    if (C != 0.0) { int Ec = (int)ilogb(fabs(C)); if (Ec > E) E = Ec; }
    if (E < -100000) { C = 0.0; continue; }
    const double scale = ldexp(1.0, 25 - E);
    long long s = 0;
    if (C != 0.0) s += (long long)trunc(C * scale);
    for (int i = 0; i < 16; ++i) s += (long long)trunc(p[i] * scale);
    C = (double)__double2float_rz(ldexp((double)s, E - 25));
  }
  return (float)C;
}

__device__ __forceinline__ float hc_wide16_fast(
    float C, const uint32_t* wr, const uint32_t* xr, int& bad) {
  float p[16];
  int E = -1000;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint32_t wd = wr[j], xd = xr[j];
    const uint32_t w0 = wd & 0xffffu, w1 = wd >> 16;
    const uint32_t x0 = xd & 0xffffu, x1 = xd >> 16;
    p[2 * j] = __uint_as_float(w0 << 16) * __uint_as_float(x0 << 16);
    p[2 * j + 1] = __uint_as_float(w1 << 16) * __uint_as_float(x1 << 16);
    uint32_t s = ((wd >> 7) & 0x00ff00ffu) + ((xd >> 7) & 0x00ff00ffu);
    const uint32_t nzw = ((wd & 0x7fff7fffu) + 0x7fff7fffu) & 0x80008000u;
    const uint32_t nzx = ((xd & 0x7fff7fffu) + 0x7fff7fffu) & 0x80008000u;
    s &= ((nzw & nzx) >> 15) * 0xffffu;
    const int e0 = (int)(s & 0xffffu) - 254;
    const int e1 = (int)(s >> 16) - 254;
    E = e0 > E ? e0 : E;
    E = e1 > E ? e1 : E;
  }
  const uint32_t mc = __float_as_uint(fabsf(C));
  if (mc != 0u) {
    const int Ec = (int)((mc >> 23) & 0xffu) - 127;
    if (Ec > E) E = Ec;
  }
  if (E <= -60 || E > 60) { bad = 1; return C; }
  const float scale = __uint_as_float((uint32_t)(127 + 25 - E) << 23);
  int s = (mc != 0u) ? __float2int_rz(C * scale) : 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) s += __float2int_rz(p[i] * scale);
  return __int2float_rz(s) * __uint_as_float((uint32_t)(127 + E - 25) << 23);
}

constexpr int kStagedRows = 256;
constexpr int kStagedKc = 128;
constexpr int kStagedStride = kStagedKc + 2;
constexpr int kStagedChunks16 = kStagedKc / 8;
constexpr size_t kStagedXBytes = 2048 * 2;  // bf16 x staged as 4 KB
constexpr size_t kStagedSmemBytes =
    kStagedXBytes + kStagedRows * kStagedStride * sizeof(__nv_bfloat16);

__global__ __launch_bounds__(256) void bf16_gemv_exact_staged_kernel(
    const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y, int n, int k) {
  extern __shared__ __align__(16) char smem[];
  uint16_t* sxb = reinterpret_cast<uint16_t*>(smem);
  __nv_bfloat16* sw =
      reinterpret_cast<__nv_bfloat16*>(smem + kStagedXBytes);
  {
    const uint4 xv = *reinterpret_cast<const uint4*>(x + threadIdx.x * 8);
    uint32_t* xd = reinterpret_cast<uint32_t*>(sxb + threadIdx.x * 8);
    xd[0] = xv.x; xd[1] = xv.y; xd[2] = xv.z; xd[3] = xv.w;
  }
  __syncthreads();
  const int row_base = blockIdx.x * kStagedRows;
  const int tid = threadIdx.x;
  float acc = 0.0f;
  int bad = 0;
  for (int kc = 0; kc < k; kc += kStagedKc) {
#pragma unroll
    for (int i = tid; i < kStagedRows * kStagedChunks16; i += 256) {
      const int r = i / kStagedChunks16, c16 = i % kStagedChunks16;
      if (row_base + r >= n) continue;
      const uint4 v = *reinterpret_cast<const uint4*>(
          W + (size_t)(row_base + r) * k + kc + c16 * 8);
      uint32_t* d =
          reinterpret_cast<uint32_t*>(sw + r * kStagedStride + c16 * 8);
      d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
    }
    __syncthreads();
    if (row_base + tid < n) {
      const uint32_t* wr =
          reinterpret_cast<const uint32_t*>(sw + tid * kStagedStride);
      const uint32_t* xr = reinterpret_cast<const uint32_t*>(sxb + kc);
#pragma unroll 2
      for (int g = 0; g < kStagedKc / 16; ++g)
        acc = hc_wide16_fast(acc, wr + g * 8, xr + g * 8, bad);
    }
    __syncthreads();
  }
  if (row_base + tid < n) {
    if (bad) acc = hc_wide16_slow_row(W + (size_t)(row_base + tid) * k, x, k);
    y[row_base + tid] = __float2bfloat16_rn(acc);
  }
}

// Per-row symmetric INT8 quantization of the BF16 vocabulary head
// (`[N, 2048]` NK storage). One block per row, 256 threads, 8 elements per
// thread. `scales[row] = amax(row) / 127`, stored as FP32.
__global__ __launch_bounds__(256) void bf16_to_int8_head_kernel(
    const __nv_bfloat16* __restrict__ W, int8_t* __restrict__ Q,
    float* __restrict__ S, int n, int k) {
  const int row = blockIdx.x;
  if (row >= n) return;
  const int base = threadIdx.x * 8;
  const size_t offset = (size_t)row * k + base;
  const uint4 raw = *reinterpret_cast<const uint4*>(W + offset);
  const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
  float vals[8];
  float lmax = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(&words[j]);
    const float2 f = __bfloat1622float2(p);
    vals[2 * j] = f.x;
    vals[2 * j + 1] = f.y;
    lmax = fmaxf(lmax, fmaxf(fabsf(f.x), fabsf(f.y)));
  }
  for (int off = 16; off > 0; off >>= 1)
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
  __shared__ float smax[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) smax[warp] = lmax;
  __syncthreads();
  float mx = smax[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) mx = fmaxf(mx, smax[w]);
  const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
  const float scale = mx > 0.0f ? mx / 127.0f : 0.0f;
  int q[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int v = __float2int_rn(vals[j] * inv);
    v = v < -127 ? -127 : (v > 127 ? 127 : v);
    q[j] = v;
  }
  const uint32_t lo = ((uint32_t)(uint8_t)(int8_t)q[0]) |
                      ((uint32_t)(uint8_t)(int8_t)q[1] << 8) |
                      ((uint32_t)(uint8_t)(int8_t)q[2] << 16) |
                      ((uint32_t)(uint8_t)(int8_t)q[3] << 24);
  const uint32_t hi = ((uint32_t)(uint8_t)(int8_t)q[4]) |
                      ((uint32_t)(uint8_t)(int8_t)q[5] << 8) |
                      ((uint32_t)(uint8_t)(int8_t)q[6] << 16) |
                      ((uint32_t)(uint8_t)(int8_t)q[7] << 24);
  uint32_t* dst = reinterpret_cast<uint32_t*>(Q + offset);
  dst[0] = lo;
  dst[1] = hi;
  if (threadIdx.x == 0) S[row] = scale;
}

// Single-token BF16 activation times per-row INT8 weight `[N, 2048]`.
// 8 warps per block, one row per warp; the activation is staged once per
// block as FP32 (8 KB) and read with conflict-free float4 patterns while the
// weights stream as coalesced uint32 (4 INT8) loads.
__global__ __launch_bounds__(256) void bf16_int8_gemv_nk_kernel(
    const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ Q,
    const float* __restrict__ S, __nv_bfloat16* __restrict__ y, int n, int k) {
  __shared__ float sx[2048];
  {
    const int base = threadIdx.x * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(x + base);
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(&words[j]);
      const float2 f = __bfloat1622float2(p);
      sx[base + 2 * j] = f.x;
      sx[base + 2 * j + 1] = f.y;
    }
  }
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row = blockIdx.x * 8 + warp;
  if (row >= n) return;
  const int8_t* qr = Q + (size_t)row * k;
  float acc = 0.0f;
#pragma unroll 4
  for (int it = 0; it < k / 128; ++it) {
    const int off = it * 128 + lane * 4;
    const uint32_t w = *reinterpret_cast<const uint32_t*>(qr + off);
    const float4 xf = *reinterpret_cast<const float4*>(sx + off);
    const float q0 = (float)(int8_t)(w & 0xffu);
    const float q1 = (float)(int8_t)((w >> 8) & 0xffu);
    const float q2 = (float)(int8_t)((w >> 16) & 0xffu);
    const float q3 = (float)(int8_t)((w >> 24) & 0xffu);
    acc = fmaf(q0, xf.x, acc);
    acc = fmaf(q1, xf.y, acc);
    acc = fmaf(q2, xf.z, acc);
    acc = fmaf(q3, xf.w, acc);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_xor_sync(0xffffffffu, acc, off);
  if (lane == 0) y[row] = __float2bfloat16_rn(acc * S[row]);
}

}  // namespace apxinf::cuda_new::gemm

extern "C" int32_t apxinf_head_int8_quantize(
    const void* weight, void* qweight, void* scales,
    long long n, long long k, cudaStream_t stream) {
  using namespace apxinf::cuda_new::gemm;
  if (n <= 0 || k != 2048) return -1;
  bf16_to_int8_head_kernel<<<(int)n, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(weight),
      static_cast<int8_t*>(qweight), static_cast<float*>(scales),
      (int)n, (int)k);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

extern "C" int32_t apxinf_bf16_int8_gemv_nk(
    const void* activation, const void* qweight, const void* scales,
    void* output, long long n, long long k, cudaStream_t stream) {
  using namespace apxinf::cuda_new::gemm;
  if (n <= 0 || k != 2048) return -1;
  const int blocks = (int)((n + 7) / 8);
  bf16_int8_gemv_nk_kernel<<<blocks, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(activation),
      static_cast<const int8_t*>(qweight),
      static_cast<const float*>(scales),
      static_cast<__nv_bfloat16*>(output), (int)n, (int)k);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

extern "C" int32_t apxinf_bf16_gemv_exact_staged(
    const void* activation, const void* weight, void* output,
    long long n, long long k, cudaStream_t stream) {
  using namespace apxinf::cuda_new::gemm;
  if (n <= 0 || k != 2048) return -1;
  (void)cudaFuncSetAttribute(bf16_gemv_exact_staged_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)kStagedSmemBytes);
  const int blocks = (int)((n + kStagedRows - 1) / kStagedRows);
  bf16_gemv_exact_staged_kernel<<<blocks, 256, kStagedSmemBytes, stream>>>(
      static_cast<const __nv_bfloat16*>(weight),
      static_cast<const __nv_bfloat16*>(activation),
      static_cast<__nv_bfloat16*>(output), (int)n, (int)k);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

namespace head6 {


__device__ __forceinline__ void pack_chunk(const int q[16], uint32_t* out) {
  uint32_t w[3] = {0u, 0u, 0u};
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint32_t v = static_cast<uint32_t>(q[j]) & 63u;
    const int pos = 6 * j;
    const int wi = pos >> 5;
    const int sh = pos & 31;
    if (sh <= 26) {
      w[wi] |= v << sh;
    } else {
      w[wi] |= v << sh;
      w[wi + 1] |= v >> (32 - sh);
    }
  }
  out[0] = w[0];
  out[1] = w[1];
  out[2] = w[2];
}

__global__ __launch_bounds__(128) void quantize_kernel(
    const __nv_bfloat16* __restrict__ W, uint32_t* __restrict__ Q,
    float* __restrict__ S, int n) {
  constexpr int kK = 2048;
  const int row = blockIdx.x;
  if (row >= n) return;
  const int chunk = threadIdx.x;  // 0..127, 16 weights each
  const __nv_bfloat16* src = W + static_cast<size_t>(row) * kK + chunk * 16;
  const uint4 r0 = *reinterpret_cast<const uint4*>(src);
  const uint4 r1 = *reinterpret_cast<const uint4*>(src + 8);
  const uint32_t words[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
  float v[16];
  float lmax = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(&words[j]);
    const float2 f = __bfloat1622float2(p);
    v[2 * j] = f.x;
    v[2 * j + 1] = f.y;
    lmax = fmaxf(lmax, fmaxf(fabsf(f.x), fabsf(f.y)));
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1)
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
  __shared__ float smax[4];
  if (lane == 0) smax[warp] = lmax;
  __syncthreads();
  float mx = smax[0];
#pragma unroll
  for (int w = 1; w < 4; ++w) mx = fmaxf(mx, smax[w]);
  const float inv = mx > 0.0f ? 31.0f / mx : 0.0f;
  const float scale = mx > 0.0f ? mx / 31.0f : 0.0f;
  int q[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    int t = __float2int_rn(v[j] * inv);
    t = t < -31 ? -31 : (t > 31 ? 31 : t);
    q[j] = t;
  }
  uint32_t packed[3];
  pack_chunk(q, packed);
  uint32_t* dst = Q + static_cast<size_t>(row) * 384 + chunk * 3;
  dst[0] = packed[0];
  dst[1] = packed[1];
  dst[2] = packed[2];
  if (threadIdx.x == 0) S[row] = scale;
}

__device__ __forceinline__ int unpack6(uint32_t w_lo, uint32_t w_hi, int sh) {
  const uint32_t raw = (sh <= 26) ? (w_lo >> sh) : ((w_lo >> sh) | (w_hi << (32 - sh)));
  return static_cast<int>(raw << 26) >> 26;
}

__global__ __launch_bounds__(256) void gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ Q,
    const float* __restrict__ S, __nv_bfloat16* __restrict__ y, int n) {
  __shared__ float sx[2048];
  // Transposed staging: for iteration it (0..3), lane l (0..31), value j (0..15),
  // k = it*512 + l*16 + j is stored at ((it*4 + (j>>2))*32 + l)*4 + (j&3), so
  // each lane reads its 16 values as 4 conflict-free float4 loads.
  for (int idx = threadIdx.x; idx < 2048; idx += 256) {
    const int it = idx >> 9;
    const int rem = idx & 511;
    const int l = rem >> 4;
    const int j = rem & 15;
    const int pos = ((it * 4 + (j >> 2)) * 32 + l) * 4 + (j & 3);
    sx[pos] = __bfloat162float(x[idx]);
  }
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row = blockIdx.x * 8 + warp;
  if (row >= n) return;
  const uint32_t* qr = Q + static_cast<size_t>(row) * 384;
  float acc = 0.0f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int chunk = it * 32 + lane;
    const uint32_t w0 = qr[chunk * 3 + 0];
    const uint32_t w1 = qr[chunk * 3 + 1];
    const uint32_t w2 = qr[chunk * 3 + 2];
    const float4 x0 = *reinterpret_cast<const float4*>(sx + ((it * 4 + 0) * 32 + lane) * 4);
    const float4 x1 = *reinterpret_cast<const float4*>(sx + ((it * 4 + 1) * 32 + lane) * 4);
    const float4 x2 = *reinterpret_cast<const float4*>(sx + ((it * 4 + 2) * 32 + lane) * 4);
    const float4 x3 = *reinterpret_cast<const float4*>(sx + ((it * 4 + 3) * 32 + lane) * 4);
    // j=0..5 -> w0 (pos 0,6,12,18,24,30)
    acc = fmaf(float(unpack6(w0, w1, 0)), x0.x, acc);
    acc = fmaf(float(unpack6(w0, w1, 6)), x0.y, acc);
    acc = fmaf(float(unpack6(w0, w1, 12)), x0.z, acc);
    acc = fmaf(float(unpack6(w0, w1, 18)), x0.w, acc);
    acc = fmaf(float(unpack6(w0, w1, 24)), x1.x, acc);
    acc = fmaf(float(unpack6(w0, w1, 30)), x1.y, acc);
    // j=6..10 -> w1 (pos 36,42,48,54,60 -> sh 4,10,16,22,28)
    acc = fmaf(float(unpack6(w1, w2, 4)), x1.z, acc);
    acc = fmaf(float(unpack6(w1, w2, 10)), x1.w, acc);
    acc = fmaf(float(unpack6(w1, w2, 16)), x2.x, acc);
    acc = fmaf(float(unpack6(w1, w2, 22)), x2.y, acc);
    acc = fmaf(float(unpack6(w1, w2, 28)), x2.z, acc);
    // j=11..15 -> w2 (pos 66..90 -> sh 2,8,14,20,26)
    acc = fmaf(float(unpack6(w2, w2, 2)), x2.w, acc);
    acc = fmaf(float(unpack6(w2, w2, 8)), x3.x, acc);
    acc = fmaf(float(unpack6(w2, w2, 14)), x3.y, acc);
    acc = fmaf(float(unpack6(w2, w2, 20)), x3.z, acc);
    acc = fmaf(float(unpack6(w2, w2, 26)), x3.w, acc);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_xor_sync(0xffffffffu, acc, off);
  if (lane == 0) y[row] = __float2bfloat16_rn(acc * S[row]);
}

}  // namespace head6


extern "C" int32_t apxinf_head_int6_quantize(
    const void* weight, void* qweight, void* scales,
    long long n, long long k, cudaStream_t stream) {
  if (n <= 0 || k != 2048) return -1;
  head6::quantize_kernel<<<(int)n, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(weight),
      static_cast<uint32_t*>(qweight), static_cast<float*>(scales), (int)n);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

extern "C" int32_t apxinf_bf16_int6_gemv_nk(
    const void* activation, const void* qweight, const void* scales,
    void* output, long long n, long long k, cudaStream_t stream) {
  if (n <= 0 || k != 2048) return -1;
  head6::gemv_kernel<<<(int)((n + 7) / 8), 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(activation),
      static_cast<const uint32_t*>(qweight), static_cast<const float*>(scales),
      static_cast<__nv_bfloat16*>(output), (int)n);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}
