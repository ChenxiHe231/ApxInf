#include "../../include/apxinf_cuda/moe.h"
#include "../../framework/runtime_internal.h"
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "resident_qdq.h"
#include "fused_kernels.cuh"
#include "source_combine.cuh"
#include "decode_moe.cuh"

namespace {
constexpr int kHidden = 2048;
constexpr int kIntermediate = 512;
constexpr int kExperts = 256;
constexpr int kTop = 8;
constexpr int kThreads = 256;
constexpr int kWorkspace = 1024 * 1024;
namespace rounding = apxinf::nvfp4_moe_source;
namespace qdq = qwen4::resident_qdq;
using qwen4::fused_moe::kE4M3;
using qwen4::fused_moe::kCode;
using apxinf::framework::Failure;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw Failure(APXINF_STATUS_CUDA_ERROR,cudaGetErrorString(status));
}
void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw Failure(APXINF_STATUS_PROVIDER_ERROR,"Source-exact MoE cuBLAS status " + std::to_string(status));
}

struct Scratch {
    void* data;
    size_t capacity;
    size_t used = 0;

    template <class T> T* take(size_t count) {
        const size_t offset = (used + 255) & ~size_t(255);
        used = offset + count * sizeof(T);
        if (!data) return nullptr;
        if (used > capacity) throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"Source-exact MoE workspace too small");
        return reinterpret_cast<T*>(static_cast<uint8_t*>(data) + offset);
    }
};

struct Buffers {
    int32_t *route_map, *slots;
    float *ones;
    uint8_t *blas, *packed, *scales;
    float *a, *b, *c;
    uint16_t *activated, *expert_output;

    Buffers(Scratch& space, int tokens)
        : route_map(space.take<int32_t>(tokens*kTop)), slots(space.take<int32_t>(tokens*kTop)),
          ones(space.take<float>(tokens*kTop)), blas(space.take<uint8_t>(kWorkspace)),
          packed(space.take<uint8_t>(tokens*kHidden/2)), scales(space.take<uint8_t>(tokens*kHidden/16)),
          a(space.take<float>(tokens*kHidden)), b(space.take<float>(2*kIntermediate*kHidden)),
          c(space.take<float>(tokens*kHidden)), activated(space.take<uint16_t>(tokens*kIntermediate)),
          expert_output(space.take<uint16_t>(tokens*kTop*kHidden)) {}
};

struct Blas {
    cublasHandle_t handle = nullptr;
    Blas() { check(cublasCreate(&handle)); }
    ~Blas() { if (handle) cublasDestroy(handle); }
    Blas(const Blas&) = delete;
    Blas& operator=(const Blas&) = delete;
    void bind(cudaStream_t stream, uint8_t* workspace) {
        check(cublasSetStream(handle, stream));
        check(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
        check(cublasSetWorkspace(handle, workspace, kWorkspace));
    }
    void linear(const float* x, const float* w, float* y, int rows, int out, int k, bool scalar_rows) {
        const float one = 1.0F, zero = 0.0F;
        // Verification must agree with cached single-token decoding. Keep the
        // grouped QDQ/weight upload, but preserve the scalar GEMM reduction.
        if (scalar_rows) {
            for (int row = 0; row < rows; ++row) {
                check(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, out, 1, k,
                    &one, w, k, x + row * k, k, &zero, y + row * out, out));
            }
        } else {
            check(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, k, &one, w, k, x, k, &zero, y, out));
        }
    }
};

// Independent streams + cuBLAS handles so the per-(expert, tile) GEMMs of one
// expert run concurrently (each call keeps the seed's exact shape and data).
struct WorkerPool {
    static constexpr int kWorkers = 4;
    cublasHandle_t handles[kWorkers];
    cudaStream_t streams[kWorkers];
    cudaEvent_t ev_start, ev_done[kWorkers];
    uint8_t* bound_workspace = nullptr;

    WorkerPool() {
        check(cudaEventCreateWithFlags(&ev_start, cudaEventDisableTiming));
        for (int i = 0; i < kWorkers; ++i) {
            check(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
            check(cublasCreate(&handles[i]));
            check(cublasSetStream(handles[i], streams[i]));
            check(cublasSetMathMode(handles[i], CUBLAS_DEFAULT_MATH));
            check(cudaEventCreateWithFlags(&ev_done[i], cudaEventDisableTiming));
        }
    }
    ~WorkerPool() {
        for (int i = 0; i < kWorkers; ++i) {
            if (handles[i]) cublasDestroy(handles[i]);
            cudaStreamDestroy(streams[i]);
            cudaEventDestroy(ev_done[i]);
        }
        cudaEventDestroy(ev_start);
    }
    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;
    void bind(cudaStream_t main_stream, uint8_t* workspace) {
        check(cudaEventRecord(ev_start, main_stream));
        const bool changed = workspace != bound_workspace;
        for (int i = 0; i < kWorkers; ++i) {
            check(cudaStreamWaitEvent(streams[i], ev_start, 0));
            if (changed)
                check(cublasSetWorkspace(handles[i], workspace + size_t(i) * kWorkspace, kWorkspace));
        }
        bound_workspace = workspace;
    }
    void join(cudaStream_t main_stream) {
        for (int i = 0; i < kWorkers; ++i) {
            check(cudaEventRecord(ev_done[i], streams[i]));
            check(cudaStreamWaitEvent(main_stream, ev_done[i], 0));
        }
    }
    cudaStream_t stream(int i) const { return streams[i]; }
    void bind_start(cudaStream_t main_stream, uint8_t* workspace) {
        check(cudaEventRecord(ev_start, main_stream));
        const bool changed = workspace != bound_workspace;
        for (int i = 0; i < kWorkers; ++i) {
            check(cudaStreamWaitEvent(streams[i], ev_start, 0));
            if (changed)
                check(cublasSetWorkspace(handles[i], workspace + size_t(i) * kWorkspace, kWorkspace));
        }
        bound_workspace = workspace;
    }
    void join_all(cudaStream_t main_stream) { join(main_stream); }
    void linear(int worker, const float* x, const float* w, float* y, int rows, int out, int k) {
        const float one = 1.0F, zero = 0.0F;
        check(cublasSgemm(handles[worker], CUBLAS_OP_T, CUBLAS_OP_N, out, rows, k,
            &one, w, k, x, k, &zero, y, out));
    }
};

// Persistent per-thread pool (handles carry hidden device allocations).
WorkerPool& worker_pool() {
    thread_local WorkerPool* pool = new WorkerPool();
    return *pool;
}

__device__ uint8_t code(float x) {
    constexpr float mid[] = {.25F, .75F, 1.25F, 1.75F, 2.5F, 3.5F, 5.0F};
    const float magnitude = fabsf(x);
    uint8_t c = 0;
#pragma unroll
    for (int i = 0; i < 7; ++i) c += magnitude > mid[i] || (magnitude == mid[i] && (i & 1));
    return c | (signbit(x) ? 8 : 0);
}

template <bool F16, bool Gather>
__global__ void quantize(int rows, int k, const uint16_t* input, const int32_t* route,
                         const float* global_ptr, uint8_t* packed, uint8_t* scales) {
    const int index = int(blockIdx.x) * blockDim.x + threadIdx.x;
    const int columns = k / 16;
    if (index >= rows * columns) return;
    const int row = index / columns, col = index % columns;
    const int logical = Gather ? route[row] / kTop : row;
    const uint16_t* source = input + logical * k + col * 16;
    float values[16], peak = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        values[j] = rounding::load<F16>(source[j]);
        peak = fmaxf(peak, fabsf(values[j]));
    }
    const float global = *global_ptr;
    const __nv_fp8_e4m3 sf(fminf(448.0F, __fdiv_rn(__fdiv_rn(peak, 6.0F), global)));
    scales[index] = sf.__x;
    const float combined = __fmul_rn(static_cast<float>(sf), global);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float lo = combined == 0 ? 0 : __fdiv_rn(values[j * 2], combined);
        const float hi = combined == 0 ? 0 : __fdiv_rn(values[j * 2 + 1], combined);
        packed[index * 8 + j] = code(lo) | (code(hi) << 4);
    }
}

__global__ void unpack_activation(int rows, int k, const uint8_t* packed, const uint8_t* scales,
                                  const float* global, float* output) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < rows * k) output[i] = qdq::activation(packed, scales, *global, i / k, i % k, k);
}

__global__ void unpack_weight(int n, int k, int intermediate, const uint8_t* packed, const uint8_t* scales,
                              const float* global, float* output) {
    // Four columns per thread: bitwise identical to qdq::weight per element,
    // with coalesced float4 stores and one scale decode per 16-column group.
    const int cols4 = k / 4;
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n * cols4) return;
    const int col4 = i % cols4;
    const int row = i / cols4;
    const size_t row_phys = intermediate ? qdq::gate_up_row(row, intermediate) : size_t(row);
    const int col = col4 * 4;
    const int group = col / 16;
    const float block = qdq::positive_e4m3(scales[qdq::scale_index(row_phys, group, k / 16)]);
    const float g = *global;
    // Expert weights are stored in the decode-repacked nibble order (see
    // resident_qdq.h / nvfp4_weights.rs). The four columns col..col+3 share
    // t, quad/hi and nibble position; their bytes sit 16 apart.
    const int t = col / 32;
    const int rem = col % 32;
    const uint8_t* row_packed = packed + row_phys * (k / 2);
    int u, nibble;
    size_t base;
    if (k == 2048) {
        u = rem % 8;
        const int quad = rem / 8;
        base = size_t(t / 8) * 128 + 2 * (t % 8) + quad / 2;
        nibble = quad % 2;
    } else {
        u = rem % 16;
        base = size_t(t);
        nibble = rem / 16;
    }
    constexpr float mags[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float vals[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t code = (row_packed[base + size_t(u + j) * 16] >> (4 * nibble)) & 0xF;
        const float magnitude = mags[code & 7];
        const float level = (code & 8) ? -magnitude : magnitude;
        vals[j] = qdq::rounded_product(qdq::rounded_product(level, block), g);
    }
    float4 v = make_float4(vals[0], vals[1], vals[2], vals[3]);
    reinterpret_cast<float4*>(output)[size_t(row) * cols4 + col4] = v;
}

template <bool F16>
__global__ void swiglu(int rows, const float* fc1, uint16_t* out) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * kIntermediate) return;
    const int src = (i / kIntermediate) * (2 * kIntermediate) + i % kIntermediate;
    const float gate = rounding::load<F16>(rounding::round<F16>(fc1[src]));
    const float up = rounding::load<F16>(rounding::round<F16>(fc1[src + kIntermediate]));
    const float value = __fdiv_rn(gate, __fadd_rn(1.0F, expf(-gate)));
    const float activated = rounding::load<F16>(rounding::round<F16>(value));
    out[i] = rounding::round<F16>(__fmul_rn(activated, up));
}

template <bool F16>
__global__ void scatter(int rows, const int32_t* route, const float* fc2, uint16_t* routed) {
    const int index = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= rows * kHidden) return;
    const int row = route[index / kHidden], col = index % kHidden;
    routed[row * kHidden + col] = rounding::round<F16>(fc2[index]);
}

int grid(int values) { return (values + kThreads - 1) / kThreads; }

struct MultiBuffers {
    static constexpr int kWorkers = 4;
    int32_t *maps;   // 2 * tiles * rows * top: src_row, global_route
    int32_t *slots;
    int32_t *fused_idx, *m1_idx;
    int32_t *fc2_fused_idx, *fc2_m1_idx, *scatter_idx;
    float *ones;
    uint8_t *blas;
    float *a[kWorkers], *b1[kWorkers], *b2[kWorkers], *c1[kWorkers], *c2[kWorkers];
    uint16_t *activated, *expert_output;

    MultiBuffers(Scratch& space, int tiles, int rows)
        : maps(space.take<int32_t>(2 * size_t(tiles)*rows*kTop)), slots(space.take<int32_t>(size_t(tiles)*rows*kTop)),
          fused_idx(space.take<int32_t>(size_t(tiles)*rows*kTop)), m1_idx(space.take<int32_t>(size_t(tiles)*rows*kTop)),
          fc2_fused_idx(space.take<int32_t>(size_t(tiles)*rows*kTop)), fc2_m1_idx(space.take<int32_t>(size_t(tiles)*rows*kTop)),
          scatter_idx(space.take<int32_t>(size_t(tiles)*rows*kTop)),
          ones(space.take<float>(size_t(tiles)*rows*kTop)), blas(space.take<uint8_t>(4 * kWorkspace)),
          activated(space.take<uint16_t>(size_t(tiles)*rows*kIntermediate)),
          expert_output(space.take<uint16_t>(size_t(tiles)*rows*kTop*kHidden)) {
        for (int i = 0; i < kWorkers; ++i) {
            a[i] = space.take<float>(size_t(tiles)*rows*kHidden);
            b1[i] = space.take<float>(2*kIntermediate*kHidden);
            b2[i] = space.take<float>(kHidden*kIntermediate);
            c1[i] = space.take<float>(size_t(tiles)*rows*2*kIntermediate);
            c2[i] = space.take<float>(size_t(tiles)*rows*kHidden);
        }
    }
};

struct Weights {
    const uint8_t *fc1, *scale1, *fc2, *scale2;
    const float *weight1, *input1, *weight2, *input2;
};

struct SharedWrite {
    const uint16_t* block;
    const uint16_t* logits;
    uint16_t* output;
};


// Fused exact-order packed-weight MoE GEMM (multi-route prefill path).
__device__ __forceinline__ int gate_up_phys(int canonical, int intermediate) {
    int part = canonical / intermediate;
    int pr = canonical % intermediate;
    return (pr / 64) * 128 + (1 - part) * 64 + pr % 64;
}

constexpr int kROUT = 2;
constexpr int kXPad = 18;  // stride (floats) per k_local, conflict-free float2 rows

template <bool FC1, bool F16, int kCHUNK>
__global__ void __launch_bounds__(256, 2) fused_rows(const float* __restrict__ A, const int* __restrict__ row_idx, int M,
    const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
    const float* __restrict__ global_ptr, float* __restrict__ C,
    const int32_t* __restrict__ global_route, uint16_t* __restrict__ routed, bool direct) {
    constexpr int kK = FC1 ? 2048 : 512;
    constexpr int kN = FC1 ? 1024 : 2048;
    constexpr int kJ = FC1 ? 8 : 2;
    __shared__ __align__(16) union {
        float sX[256 * kXPad];
        float sComb[8 * 512];
    } smem;
    __shared__ float sE[128];
    __shared__ float sC[16];
    __shared__ __align__(16) float sScale[32 * (kJ * 16)];
    __shared__ int sRowOff[kCHUNK];
    for (int i = threadIdx.x; i < 128; i += blockDim.x) sE[i] = kE4M3[i];
    if (threadIdx.x < 16) sC[threadIdx.x] = kCode[threadIdx.x];
    // Per-y-block source row offsets (clamped; padded columns are discarded on
    // store, so their accumulators may read a valid row instead of zero).
    if (threadIdx.x < kCHUNK) {
        const int n = threadIdx.x;
        const int ybase_init = blockIdx.y * kCHUNK;
        int nr = M - ybase_init;
        if (nr > kCHUNK) nr = kCHUNK;
        const int nc = n < nr ? n : nr - 1;
        sRowOff[n] = row_idx[ybase_init + nc] * kK;
    }
    __syncthreads();
    {
        constexpr int KG = kJ * 16;
        for (int idx = threadIdx.x; idx < 32 * KG; idx += blockDim.x) {
            const int l = idx / KG, g = idx % KG;
            const int canonical = blockIdx.x * 32 + l;
            const int row = FC1 ? gate_up_phys(canonical, 512) : canonical;
            const int A_ = row / 128, R32 = row % 32, R4 = (row / 32) % 4;
            const int sb = (A_ * (FC1 ? 32 : 8)) * 512 + R32 * 16 + R4 * 4;
            sScale[l * KG + g] = sE[scales[sb + (g >> 2) * 512 + (g & 3)]];
        }
    }
    __syncthreads();
    const float global = *global_ptr;
    const int lane = threadIdx.x & 31;
    const int u = lane & 15;
    const int u8 = u & 7;
    const int hi = u >> 3;
    const int h = lane >> 4;
    const int warp = threadIdx.x >> 5;
    const int row_base = (blockIdx.x * (blockDim.x >> 5) + warp) * 4 + h * kROUT;
    const int l_base = warp * 4 + h * kROUT;
    const int ybase = blockIdx.y * kCHUNK;
    int nrows = M - ybase;
    if (nrows > kCHUNK) nrows = kCHUNK;

    const uint8_t* prow[kROUT];
    float lane_acc[kROUT][kCHUNK];
    float tmp[kROUT][kCHUNK];
#pragma unroll
    for (int r = 0; r < kROUT; ++r) {
        int canonical = row_base + r;
        int row = FC1 ? gate_up_phys(canonical, 512) : canonical;
        prow[r] = packed + size_t(row) * (kK / 2);
#pragma unroll
        for (int n = 0; n < kCHUNK; ++n) { lane_acc[r][n] = 0.0f; tmp[r][n] = 0.0f; }
    }

    uint4 vw[kROUT];
#pragma unroll
    for (int r = 0; r < kROUT; ++r)
        if (!FC1) vw[r] = *reinterpret_cast<const uint4*>(prow[r] + u * 16);
#pragma unroll
    for (int j = 0; j < kJ; ++j) {
        // Load X tile [k=256][n=kCHUNK] transposed into padded shared.
        {
            const int k_local = threadIdx.x;
            const int jbase = j * 256 + k_local;
#pragma unroll 4
            for (int n = 0; n < kCHUNK; ++n) {
                const float v = A[sRowOff[n] + jbase];
                smem.sX[k_local * kXPad + n] = v;
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < kROUT; ++r) {
            if (FC1)
                vw[r] = *reinterpret_cast<const uint4*>(prow[r] + j * 128 + u8 * 16);
        }
        // Word-level nibble extraction (bitwise identical to byte indexing)
        // with the FC1 upper/lower nibble shift folded once per j.
        const int sh4 = FC1 ? 4 * hi : 0;
        uint32_t wv[kROUT][4];
#pragma unroll
        for (int r = 0; r < kROUT; ++r) {
            wv[r][0] = vw[r].x >> sh4; wv[r][1] = vw[r].y >> sh4;
            wv[r][2] = vw[r].z >> sh4; wv[r][3] = vw[r].w >> sh4;
        }
#pragma unroll
        for (int r = 0; r < kROUT; ++r)
#pragma unroll
            for (int n = 0; n < kCHUNK; ++n) tmp[r][n] = 0.0f;
        constexpr int KG = kJ * 16;
#pragma unroll
        for (int b4 = 0; b4 < 16; b4 += 4) {
            float scv[kROUT][4];
#pragma unroll
            for (int r = 0; r < kROUT; ++r) {
                const float4 sc = *reinterpret_cast<const float4*>(
                    &sScale[(l_base + r) * KG + 16 * j + b4]);
                scv[r][0] = sc.x; scv[r][1] = sc.y; scv[r][2] = sc.z; scv[r][3] = sc.w;
            }
#pragma unroll
            for (int bb = 0; bb < 4; ++bb) {
                const int b = b4 + bb;
                const int wi = FC1 ? (b >> 2) : ((8 * j + (b >> 1)) >> 2);
                const int shift = FC1 ? (8 * (b & 3))
                                      : (8 * ((8 * j + (b >> 1)) & 3) + 4 * (b & 1));
                float w[kROUT];
#pragma unroll
                for (int r = 0; r < kROUT; ++r) {
                    const int code = int((wv[r][wi] >> shift) & 15u);
                    w[r] = __fmul_rn(__fmul_rn(sC[code], scv[r][bb]), global);
                }
                const int k_local = 16 * b + u;
                float2 xv[kCHUNK / 2];
#pragma unroll
                for (int q = 0; q < kCHUNK / 2; ++q)
                    xv[q] = *reinterpret_cast<const float2*>(&smem.sX[k_local * kXPad + q * 2]);
#pragma unroll
                for (int q = 0; q < kCHUNK / 2; ++q) {
#pragma unroll
                    for (int r = 0; r < kROUT; ++r) {
                        tmp[r][q * 2 + 0] = __fmaf_rn(w[r], xv[q].x, tmp[r][q * 2 + 0]);
                        tmp[r][q * 2 + 1] = __fmaf_rn(w[r], xv[q].y, tmp[r][q * 2 + 1]);
                    }
                }
            }
        }
        if (j == 0) {
#pragma unroll
            for (int r = 0; r < kROUT; ++r)
#pragma unroll
                for (int n = 0; n < kCHUNK; ++n) lane_acc[r][n] = tmp[r][n];
        } else {
#pragma unroll
            for (int r = 0; r < kROUT; ++r)
#pragma unroll
                for (int n = 0; n < kCHUNK; ++n) lane_acc[r][n] = __fadd_rn(lane_acc[r][n], tmp[r][n]);
        }
        __syncthreads();
    }
    // Parallel exact sequential-lane combine via shared memory, n-halves of 8.
    float* comb = smem.sComb + warp * 512;
#pragma unroll
    for (int half = 0; half < kCHUNK / 8; ++half) {
#pragma unroll
        for (int r = 0; r < kROUT; ++r)
#pragma unroll
            for (int nn = 0; nn < 8; ++nn)
                comb[((h * kROUT + r) * 8 + nn) * 16 + u] = lane_acc[r][half * 8 + nn];
        __syncwarp();
        const int q = lane;  // 32 = 4 rows * 8 n
        const int rr = q >> 3;  // h*2 + r
        const int nn = q & 7;
        const int n = half * 8 + nn;
        float total = comb[q * 16 + 0];
#pragma unroll
        for (int uu = 1; uu < 16; ++uu)
            total = __fadd_rn(total, comb[q * 16 + uu]);
        if (n < nrows) {
            const int hh = rr / kROUT;
            const int r = rr % kROUT;
            const int canonical = (blockIdx.x * (blockDim.x >> 5) + warp) * 4 + hh * kROUT + r;
            const int g_row = row_idx[ybase + n];
            if (!FC1 && direct) {
                routed[size_t(global_route[g_row]) * kHidden + canonical] =
                    rounding::round<F16>(total);
            } else {
                C[size_t(g_row) * kN + canonical] = total;
            }
        }
        __syncwarp();
    }
}

__global__ void fused_fc1_rows1(const float* __restrict__ A, const int* __restrict__ row_idx, int M,
                                const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
                                const float* __restrict__ global_ptr, float* __restrict__ out) {
    constexpr int kHidden = 2048, kIntermediate = 512;
    if (int(blockIdx.y) >= M) return;
    const int g_row = row_idx[blockIdx.y];
    const float* a = A + size_t(g_row) * kHidden;
    float* C = out + size_t(g_row) * (2 * kIntermediate);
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
    const int row = gate_up_phys(canonical, kIntermediate);
    const uint8_t* prow = packed + size_t(row) * (kHidden / 2);
    const int A_ = row / 128, R32 = row % 32, R4 = (row / 32) % 4;
    const int sbase = (A_ * 32) * 512 + R32 * 16 + R4 * 4;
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
    if (u == 0) C[canonical] = total;
}

template <bool F16>
__global__ void fused_fc2_rows1(const float* __restrict__ A, const int* __restrict__ row_idx, int M,
                                const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
                                const float* __restrict__ global_ptr,
                                const int32_t* __restrict__ global_route,
                                uint16_t* __restrict__ routed) {
    constexpr int kHidden = 2048, kIntermediate = 512;
    if (int(blockIdx.y) >= M) return;
    const int g_row = row_idx[blockIdx.y];
    const float* a = A + size_t(g_row) * kIntermediate;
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
    const int A_ = row / 128, R32 = row % 32, R4 = (row / 32) % 4;
    const int sbase = (A_ * 8) * 512 + R32 * 16 + R4 * 4;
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
    if (u == 0)
        routed[size_t(global_route[g_row]) * kHidden + row] =
            rounding::round<F16>(total);
}


// Decode fast path stage A: quantize the token activation for all 8 routes and
// run the fused FC1 / SwiGLU+QDQ / FC2 chain. Writes `expert_output` in the
// shared `b` workspace arena; split from the combine so the caller can
// schedule independent peer work between the two stages.
template <bool F16>
void decode_experts(const uint16_t* input, const int32_t* ids, const Weights& w,
                    Scratch scratch, cudaStream_t stream) {
    Buffers sb(scratch, 1);
    float* a1 = sb.b;
    float* a2 = a1 + kTop * kHidden;
    float* c1 = a2 + kTop * kIntermediate;
    qwen4::fused_moe::decode_quant_act1<F16><<<kTop, 512, 0, stream>>>(
        input, ids, w.input1, a1);
    qwen4::fused_moe::decode_fc1_kernel<<<kTop * 32, 256, 0, stream>>>(
        a1, w.fc1, w.scale1, w.weight1, ids, c1);
    qwen4::fused_moe::decode_swiglu_qdq<F16><<<kTop, 512, 0, stream>>>(
        c1, w.input2, ids, a2);
    qwen4::fused_moe::decode_fc2_kernel<F16><<<kTop * 64, 256, 0, stream>>>(
        a2, w.fc2, w.scale2, w.weight2, ids, sb.expert_output);
    check(cudaGetLastError());
}

// Decode fast path stage B: expert-id-ordered combine over `expert_output`,
// optionally fused with the single-group shared-expert write.
template <bool F16>
void decode_combine_only(const float* weights, const int32_t* ids,
                         const SharedWrite* shared_write, uint16_t* output,
                         Scratch scratch, cudaStream_t stream) {
    Buffers sb(scratch, 1);
    if (shared_write) {
        qwen4::fused_moe::decode_combine_shared_write<F16><<<grid(kHidden), kThreads, 0, stream>>>(
            sb.expert_output, weights, ids, shared_write->block, shared_write->logits,
            shared_write->output);
    } else {
        qwen4::fused_moe::decode_combine<F16><<<grid(kHidden), kThreads, 0, stream>>>(
            sb.expert_output, weights, ids, output);
    }
    check(cudaGetLastError());
}

template <bool F16>
void routed(int tokens, const uint16_t* input, const int32_t* ids, const float* weights, const Weights& w,
            uint16_t* output, Scratch scratch, cudaStream_t stream, bool scalar_rows,
            const SharedWrite* shared_write) {
    const int routes = tokens * kTop;
    if (tokens == 1) {
        // Decode fast path: all 8 routes in five device-side launches, no host
        // route sync and no packed/scales round trip. Buffers are carved from
        // the existing `b` workspace arena. With `shared_write`, the combine
        // launch also performs the single-group `WriteWithSharedLogits`.
        decode_experts<F16>(input, ids, w, scratch, stream);
        decode_combine_only<F16>(weights, ids, shared_write, output, scratch, stream);
        return;
    }
    std::vector<int32_t> picked(routes);
    check(cudaMemcpyAsync(picked.data(), ids, picked.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    std::array<std::vector<int32_t>, kExperts> by_expert;
    for (int token = 0; token < tokens; ++token) {
        std::array<bool, kExperts> seen{};
        for (int slot = 0; slot < kTop; ++slot) {
            const auto e = picked[token * kTop + slot];
            if (e < 0 || e >= kExperts || seen[e]) throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"Invalid top-8 routes");
            seen[e] = true;
        }
    }
    // The original `torch.where(expert_mask[expert])` traverses slot then token.
    for (int slot = 0; slot < kTop; ++slot)
        for (int token = 0; token < tokens; ++token) {
            const int route = token * kTop + slot;
            by_expert[picked[route]].push_back(route);
        }
    std::vector<int32_t> grouped;
    grouped.reserve(routes);
    for (const auto& expert : by_expert) grouped.insert(grouped.end(), expert.begin(), expert.end());
    Buffers scratch_buffers(scratch,tokens);
    // cuBLAS is only needed for multi-row experts; single-row decode uses the
    // fused bit-identical NVFP4 dequant + GEMV kernels.
    std::unique_ptr<Blas> blas_holder;
    auto ensure_blas = [&]() -> Blas& {
        if (!blas_holder) {
            blas_holder.reset(new Blas());
            blas_holder->bind(stream, scratch_buffers.blas);
        }
        return *blas_holder;
    };
    check(cudaMemcpyAsync(scratch_buffers.route_map, grouped.data(), grouped.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    int offset = 0;
    for (int e = 0; e < kExperts; ++e) {
        const int m = static_cast<int>(by_expert[e].size());
        if (!m) continue;
        const int32_t* route = scratch_buffers.route_map + offset;
        offset += m;
        quantize<F16,true><<<grid(m*kHidden/16),kThreads,0,stream>>>(m,kHidden,input,route,w.input1+e,scratch_buffers.packed,scratch_buffers.scales);
        unpack_activation<<<grid(m*kHidden),kThreads,0,stream>>>(m,kHidden,scratch_buffers.packed,scratch_buffers.scales,w.input1+e,scratch_buffers.a);
        constexpr size_t fc1_elements = 2 * kIntermediate * kHidden;
        if (m == 1) {
            constexpr int blocks1 = (2 * kIntermediate + 31) / 32;
            qwen4::fused_moe::fused_fc1_kernel<<<blocks1,256,0,stream>>>(
                scratch_buffers.a,w.fc1+e*(fc1_elements/2),w.scale1+e*(fc1_elements/16),
                w.weight1+e,scratch_buffers.c);
            check(cudaGetLastError());
        } else {
            unpack_weight<<<grid(fc1_elements/4),kThreads,0,stream>>>(2*kIntermediate,kHidden,kIntermediate,
                w.fc1+e*(fc1_elements/2),w.scale1+e*(fc1_elements/16),w.weight1+e,scratch_buffers.b);
            check(cudaGetLastError());
            ensure_blas().linear(scratch_buffers.a,scratch_buffers.b,scratch_buffers.c,m,2*kIntermediate,kHidden,scalar_rows);
        }
        swiglu<F16><<<grid(m*kIntermediate),kThreads,0,stream>>>(m,scratch_buffers.c,scratch_buffers.activated);
        quantize<F16,false><<<grid(m*kIntermediate/16),kThreads,0,stream>>>(m,kIntermediate,scratch_buffers.activated,
            nullptr,w.input2+e,scratch_buffers.packed,scratch_buffers.scales);
        unpack_activation<<<grid(m*kIntermediate),kThreads,0,stream>>>(m,kIntermediate,scratch_buffers.packed,scratch_buffers.scales,w.input2+e,scratch_buffers.a);
        constexpr size_t fc2_elements = kHidden * kIntermediate;
        if (m == 1) {
            constexpr int blocks2 = (kHidden + 15) / 16;
            qwen4::fused_moe::fused_fc2_kernel<<<blocks2,256,0,stream>>>(
                scratch_buffers.a,w.fc2+e*(fc2_elements/2),w.scale2+e*(fc2_elements/16),
                w.weight2+e,scratch_buffers.c);
            check(cudaGetLastError());
        } else {
            unpack_weight<<<grid(fc2_elements/4),kThreads,0,stream>>>(kHidden,kIntermediate,0,
                w.fc2+e*(fc2_elements/2),w.scale2+e*(fc2_elements/16),w.weight2+e,scratch_buffers.b);
            check(cudaGetLastError());
            ensure_blas().linear(scratch_buffers.a,scratch_buffers.b,scratch_buffers.c,m,kHidden,kIntermediate,scalar_rows);
        }
        scatter<F16><<<grid(m*kHidden),kThreads,0,stream>>>(m,route,scratch_buffers.c,scratch_buffers.expert_output);
        check(cudaGetLastError());
    }
    rounding::metadata<<<grid(routes),kThreads,0,stream>>>(ids,scratch_buffers.slots,scratch_buffers.ones,routes);
    rounding::combine<F16><<<grid(tokens*kHidden),kThreads,0,stream>>>(scratch_buffers.expert_output,weights,scratch_buffers.slots,
        output,tokens*kHidden,kHidden);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(stream));
}

// Fused activation quantization QDQ (identical to quantize + unpack_activation).
// Rows of one expert from all tiles are packed contiguously; GATHER selects
// the source row from a tile input, otherwise the input is already contiguous.
template <bool F16, bool GATHER>
__global__ void quantize_unpack_rows(int rows, int k, const int32_t* src_row,
                                     const uint16_t* input, const float* global_ptr, float* output) {
    const int columns = k / 16;
    const int index = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= rows * columns) return;
    const int row = index / columns, col = index % columns;
    const int source_row = GATHER ? src_row[row] : row;
    const uint16_t* source = input + size_t(source_row) * k + col * 16;
    float values[16], peak = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        values[j] = rounding::load<F16>(source[j]);
        peak = fmaxf(peak, fabsf(values[j]));
    }
    const float global = *global_ptr;
    const __nv_fp8_e4m3 sf(fminf(448.0F, __fdiv_rn(__fdiv_rn(peak, 6.0F), global)));
    const float combined = __fmul_rn(static_cast<float>(sf), global);
    const float decoded_scale = qdq::rounded_product(qdq::positive_e4m3(sf.__x), global);
    float* dest = output + size_t(row) * k + col * 16;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float lo = combined == 0 ? 0 : __fdiv_rn(values[j * 2], combined);
        const float hi = combined == 0 ? 0 : __fdiv_rn(values[j * 2 + 1], combined);
        const uint8_t packed = code(lo) | (code(hi) << 4);
        dest[j * 2] = qdq::rounded_product(qdq::code_value(packed, 0), decoded_scale);
        dest[j * 2 + 1] = qdq::rounded_product(qdq::code_value(packed, 1), decoded_scale);
    }
}

template <bool F16>
__global__ void swiglu_rows(int rows, const float* fc1, uint16_t* out) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * kIntermediate) return;
    const int row = i / kIntermediate, col = i % kIntermediate;
    const int src = row * (2 * kIntermediate) + col;
    const float gate = rounding::load<F16>(rounding::round<F16>(fc1[src]));
    const float up = rounding::load<F16>(rounding::round<F16>(fc1[src + kIntermediate]));
    const float value = __fdiv_rn(gate, __fadd_rn(1.0F, expf(-gate)));
    const float activated = rounding::load<F16>(rounding::round<F16>(value));
    out[row * kIntermediate + col] = rounding::round<F16>(__fmul_rn(activated, up));
}

// Fused SwiGLU + NVFP4 activation QDQ for the FC2 input: identical arithmetic
// to swiglu_rows followed by quantize_unpack_rows<F16,false>.
template <bool F16>
__global__ void swiglu_quantize_rows(int rows, const float* fc1, const float* global_ptr, float* output) {
    const int columns = kIntermediate / 16;
    const int index = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= rows * columns) return;
    const int row = index / columns, col = index % columns;
    const float global = *global_ptr;
    const int src = row * (2 * kIntermediate) + col * 16;
    float values[16], peak = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float gate = rounding::load<F16>(rounding::round<F16>(fc1[src + j]));
        const float up = rounding::load<F16>(rounding::round<F16>(fc1[src + kIntermediate + j]));
        const float value = __fdiv_rn(gate, __fadd_rn(1.0F, expf(-gate)));
        const float activated = rounding::load<F16>(rounding::round<F16>(value));
        values[j] = rounding::load<F16>(rounding::round<F16>(__fmul_rn(activated, up)));
        peak = fmaxf(peak, fabsf(values[j]));
    }
    const __nv_fp8_e4m3 sf(fminf(448.0F, __fdiv_rn(__fdiv_rn(peak, 6.0F), global)));
    const float combined = __fmul_rn(static_cast<float>(sf), global);
    const float decoded_scale = qdq::rounded_product(qdq::positive_e4m3(sf.__x), global);
    float* dest = output + size_t(row) * kIntermediate + col * 16;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float lo = combined == 0 ? 0 : __fdiv_rn(values[j * 2], combined);
        const float hi = combined == 0 ? 0 : __fdiv_rn(values[j * 2 + 1], combined);
        const uint8_t packed = code(lo) | (code(hi) << 4);
        dest[j * 2] = qdq::rounded_product(qdq::code_value(packed, 0), decoded_scale);
        dest[j * 2 + 1] = qdq::rounded_product(qdq::code_value(packed, 1), decoded_scale);
    }
}

template <bool F16>
__global__ void scatter_rows(int count, const int32_t* idx, const int32_t* global_route,
                             const float* fc2, uint16_t* routed) {
    const int index = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count * kHidden) return;
    const int row = idx[index / kHidden], col = index % kHidden;
    routed[size_t(global_route[row]) * kHidden + col] = rounding::round<F16>(fc2[row * kHidden + col]);
}

template <bool F16>
void multi_routed(int tiles, int rows, const uint16_t* input_tiles, const int32_t* ids_tiles,
                  const float* weights_tiles, uint16_t* output_tiles, const Weights& w,
                  Scratch scratch, cudaStream_t stream) {
    const int routes = rows * kTop;
    const int total = tiles * routes;
    std::vector<int32_t> picked(total);
    check(cudaMemcpyAsync(picked.data(), ids_tiles, picked.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    // Counting sort per (tile, expert) in the original
    // `torch.where(expert_mask[expert])` traversal order: slot then token.
    std::vector<int32_t> tile_counts(size_t(tiles) * kExperts, 0);
    for (int t = 0; t < tiles; ++t) {
        const int32_t* picked_t = picked.data() + size_t(t) * routes;
        int32_t* counts_t = tile_counts.data() + size_t(t) * kExperts;
        for (int token = 0; token < rows; ++token) {
            const int32_t* slot_ids = picked_t + token * kTop;
            for (int slot = 0; slot < kTop; ++slot) {
                const int e = slot_ids[slot];
                if (e < 0 || e >= kExperts) throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"Invalid top-8 routes");
                for (int prior = 0; prior < slot; ++prior)
                    if (slot_ids[prior] == e) throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"Invalid top-8 routes");
            }
        }
        for (int slot = 0; slot < kTop; ++slot)
            for (int token = 0; token < rows; ++token)
                ++counts_t[picked_t[token * kTop + slot]];
    }
    std::vector<int32_t> counts(kExperts, 0), offsets(kExperts + 1, 0);
    for (int e = 0; e < kExperts; ++e)
        for (int t = 0; t < tiles; ++t) counts[e] += tile_counts[size_t(t) * kExperts + e];
    for (int e = 0; e < kExperts; ++e) offsets[e + 1] = offsets[e] + counts[e];
    std::vector<int32_t> tile_start(size_t(tiles) * kExperts);
    for (int t = 0; t < tiles; ++t)
        for (int e = 0; e < kExperts; ++e) {
            tile_start[size_t(t) * kExperts + e] = offsets[e];
            offsets[e] += tile_counts[size_t(t) * kExperts + e];
        }
    // Restore offsets (tile_start advanced a copy); recompute from counts.
    offsets.assign(kExperts + 1, 0);
    for (int e = 0; e < kExperts; ++e) offsets[e + 1] = offsets[e] + counts[e];
    std::vector<int32_t> cursor = tile_start;
    std::vector<int32_t> src_row(total), global_route(total);
    for (int t = 0; t < tiles; ++t) {
        const int32_t* picked_t = picked.data() + size_t(t) * routes;
        for (int slot = 0; slot < kTop; ++slot)
            for (int token = 0; token < rows; ++token) {
                const int route = token * kTop + slot;
                const int e = picked_t[route];
                const int pos = cursor[size_t(t) * kExperts + e]++;
                src_row[pos] = t * rows + token;
                global_route[pos] = t * routes + route;
            }
    }
    MultiBuffers buf(scratch, tiles, rows);
    WorkerPool& pool = worker_pool();
    int32_t* d_src = buf.maps;
    int32_t* d_route = buf.maps + total;
    check(cudaMemcpyAsync(d_src, src_row.data(), total * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(d_route, global_route.data(), total * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    constexpr size_t fc1_elements = 2 * kIntermediate * kHidden;
    constexpr size_t fc2_elements = kHidden * kIntermediate;
    // Search the weight unpack, activation QDQ and SwiGLU per expert across all
    // tiles, but keep the seed's exact per-(expert, tile) GEMM shapes and row
    // grouping so every GEMM produces bitwise identical results. Weight unpack
    // of the next stage runs on the main stream while worker streams execute the
    // current stage's GEMMs (disjoint weight buffers).
    std::vector<int> active;
    active.reserve(kExperts);
    for (int e = 0; e < kExperts; ++e)
        if (counts[e]) active.push_back(e);
    // Pre-classify the per-(expert, tile) work on the host and upload the
    // concatenated row-index lists once per stage instead of once per expert.
    struct ExpertTask {
        int fc1_fused_off = 0, fc1_fused_cnt = 0;
        int fc1_m1_off = 0, fc1_m1_cnt = 0;
        int fc2_fused_off = 0, fc2_fused_cnt = 0;
        int fc2_m1_off = 0, fc2_m1_cnt = 0;
        int scatter_off = 0, scatter_cnt = 0;
        std::vector<std::array<int, 3>> fc1_blas, fc2_blas;
    };
    std::vector<ExpertTask> tasks(active.size());
    std::vector<int32_t> fc1_fused_all, fc1_m1_all, fc2_fused_all, fc2_m1_all, scatter_all;
    fc1_fused_all.reserve(total);
    fc1_m1_all.reserve(total);
    fc2_fused_all.reserve(total);
    fc2_m1_all.reserve(total);
    scatter_all.reserve(total);
    for (size_t ai = 0; ai < active.size(); ++ai) {
        const int e = active[ai];
        const int base = offsets[e];
        ExpertTask& tk = tasks[ai];
        tk.fc1_fused_off = static_cast<int>(fc1_fused_all.size());
        tk.fc1_m1_off = static_cast<int>(fc1_m1_all.size());
        tk.fc2_fused_off = static_cast<int>(fc2_fused_all.size());
        tk.fc2_m1_off = static_cast<int>(fc2_m1_all.size());
        tk.scatter_off = static_cast<int>(scatter_all.size());
        for (int t = 0; t < tiles; ++t) {
            const int m = tile_counts[size_t(t) * kExperts + e];
            if (!m) continue;
            const int local = tile_start[size_t(t) * kExperts + e] - base;
            if (m == 1) {
                fc1_m1_all.push_back(local);
                fc2_m1_all.push_back(local);
            } else if (m <= 10) {
                for (int r = 0; r < m; ++r) fc1_fused_all.push_back(local + r);
                if (m <= 12) {
                    for (int r = 0; r < m; ++r) fc2_fused_all.push_back(local + r);
                } else {
                    tk.fc2_blas.push_back({local, m, t});
                    for (int r = 0; r < m; ++r) scatter_all.push_back(local + r);
                }
            } else {
                tk.fc1_blas.push_back({local, m, t});
                if (m <= 12) {
                    for (int r = 0; r < m; ++r) fc2_fused_all.push_back(local + r);
                } else {
                    tk.fc2_blas.push_back({local, m, t});
                    for (int r = 0; r < m; ++r) scatter_all.push_back(local + r);
                }
            }
        }
        tk.fc1_fused_cnt = static_cast<int>(fc1_fused_all.size()) - tk.fc1_fused_off;
        tk.fc1_m1_cnt = static_cast<int>(fc1_m1_all.size()) - tk.fc1_m1_off;
        tk.fc2_fused_cnt = static_cast<int>(fc2_fused_all.size()) - tk.fc2_fused_off;
        tk.fc2_m1_cnt = static_cast<int>(fc2_m1_all.size()) - tk.fc2_m1_off;
        tk.scatter_cnt = static_cast<int>(scatter_all.size()) - tk.scatter_off;
    }
    if (!fc1_fused_all.empty())
        check(cudaMemcpyAsync(buf.fused_idx, fc1_fused_all.data(),
            fc1_fused_all.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (!fc1_m1_all.empty())
        check(cudaMemcpyAsync(buf.m1_idx, fc1_m1_all.data(),
            fc1_m1_all.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (!fc2_fused_all.empty())
        check(cudaMemcpyAsync(buf.fc2_fused_idx, fc2_fused_all.data(),
            fc2_fused_all.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (!fc2_m1_all.empty())
        check(cudaMemcpyAsync(buf.fc2_m1_idx, fc2_m1_all.data(),
            fc2_m1_all.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (!scatter_all.empty())
        check(cudaMemcpyAsync(buf.scatter_idx, scatter_all.data(),
            scatter_all.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    // Overlap independent experts across the four worker streams so that the
    // tail waves of every per-expert kernel are filled by peer experts. Each
    // expert keeps its exact launch order, shapes and arithmetic; every worker
    // owns a private slice of the row-indexed workspace, and the combine waits
    // for all workers on the main stream.
    pool.bind_start(stream, buf.blas);
    std::vector<size_t> schedule(active.size());
    std::vector<int> schedule_wk(active.size(), 0);
    {
        for (size_t i = 0; i < active.size(); ++i) schedule[i] = i;
        std::sort(schedule.begin(), schedule.end(), [&](size_t x, size_t y) {
            return counts[active[x]] > counts[active[y]];
        });
        long long load[WorkerPool::kWorkers] = {0, 0, 0, 0};
        for (size_t i = 0; i < schedule.size(); ++i) {
            const int e = active[schedule[i]];
            int wk = 0;
            for (int k = 1; k < WorkerPool::kWorkers; ++k)
                if (load[k] < load[wk]) wk = k;
            schedule_wk[i] = wk;
            load[wk] += counts[e] + 4;
        }
    }
    for (size_t si = 0; si < schedule.size(); ++si) {
        const size_t ai = schedule[si];
        const int wk = schedule_wk[si];
        const cudaStream_t ws = pool.stream(wk);
        float* wa = buf.a[wk];
        float* wb1 = buf.b1[wk];
        float* wb2 = buf.b2[wk];
        float* wc1 = buf.c1[wk];
        float* wc2 = buf.c2[wk];
        const int e = active[ai];
        const int R = counts[e];
        const int base = offsets[e];
        const ExpertTask& tk = tasks[ai];
        const int32_t* src_e = d_src + base;
        const int32_t* route_e = d_route + base;
        // ---- FC1 ----
        if (!tk.fc1_blas.empty()) {
            unpack_weight<<<grid(fc1_elements/4),kThreads,0,ws>>>(2*kIntermediate,kHidden,kIntermediate,
                w.fc1+e*(fc1_elements/2),w.scale1+e*(fc1_elements/16),w.weight1+e,wb1);
        }
        quantize_unpack_rows<F16,true><<<grid(R*kHidden/16),kThreads,0,ws>>>(
            R,kHidden,src_e,input_tiles,w.input1+e,wa);
        if (tk.fc1_fused_cnt) {
            const int m2 = tk.fc1_fused_cnt;
            const int full = m2 & ~15, rem = m2 - full;
            const int32_t* fidx = buf.fused_idx + tk.fc1_fused_off;
            if (full) {
                dim3 fg(32, full >> 4);
                fused_rows<true, F16, 16><<<fg, 256, 0, ws>>>(wa, fidx, full,
                    w.fc1+e*(fc1_elements/2), w.scale1+e*(fc1_elements/16), w.weight1+e, wc1,
                    nullptr, nullptr, false);
            }
            if (rem) {
                if (rem <= 8)
                    fused_rows<true, F16, 8><<<dim3(32, 1), 256, 0, ws>>>(wa, fidx + full, rem,
                        w.fc1+e*(fc1_elements/2), w.scale1+e*(fc1_elements/16), w.weight1+e, wc1,
                        nullptr, nullptr, false);
                else
                    fused_rows<true, F16, 16><<<dim3(32, 1), 256, 0, ws>>>(wa, fidx + full, rem,
                        w.fc1+e*(fc1_elements/2), w.scale1+e*(fc1_elements/16), w.weight1+e, wc1,
                        nullptr, nullptr, false);
            }
        }
        if (tk.fc1_m1_cnt) {
            const int m1 = tk.fc1_m1_cnt;
            dim3 mg(32, m1);
            fused_fc1_rows1<<<mg, 256, 0, ws>>>(wa, buf.m1_idx + tk.fc1_m1_off, m1,
                w.fc1+e*(fc1_elements/2), w.scale1+e*(fc1_elements/16), w.weight1+e, wc1);
        }
        if (!tk.fc1_blas.empty()) {
            const int nb = static_cast<int>(tk.fc1_blas.size());
            int order[16];
            for (int i = 0; i < nb; ++i) order[i] = i;
            for (int i = 1; i < nb; ++i) {
                const int v = order[i];
                const int mv = tk.fc1_blas[v][1];
                int j = i - 1;
                while (j >= 0 && tk.fc1_blas[order[j]][1] < mv) { order[j + 1] = order[j]; --j; }
                order[j + 1] = v;
            }
            for (int i = 0; i < nb; ++i) {
                const auto& b = tk.fc1_blas[order[i]];
                pool.linear(wk, wa + size_t(b[0]) * kHidden, wb1,
                    wc1 + size_t(b[0]) * (2 * kIntermediate), b[1], 2 * kIntermediate, kHidden);
            }
        }
        // ---- FC2 ----
        if (!tk.fc2_blas.empty()) {
            unpack_weight<<<grid(fc2_elements/4),kThreads,0,ws>>>(kHidden,kIntermediate,0,
                w.fc2+e*(fc2_elements/2),w.scale2+e*(fc2_elements/16),w.weight2+e,wb2);
        }
        swiglu_quantize_rows<F16><<<grid(R*kIntermediate/16),kThreads,0,ws>>>(
            R,wc1,w.input2+e,wa);
        if (tk.fc2_fused_cnt) {
            const int m2 = tk.fc2_fused_cnt;
            const int full = m2 & ~15, rem = m2 - full;
            const int32_t* fidx = buf.fc2_fused_idx + tk.fc2_fused_off;
            if (full) {
                dim3 fg(64, full >> 4);
                fused_rows<false, F16, 16><<<fg, 256, 0, ws>>>(wa, fidx, full,
                    w.fc2+e*(fc2_elements/2), w.scale2+e*(fc2_elements/16), w.weight2+e, wc2,
                    route_e, buf.expert_output, true);
            }
            if (rem) {
                if (rem <= 8)
                    fused_rows<false, F16, 8><<<dim3(64, 1), 256, 0, ws>>>(wa, fidx + full, rem,
                        w.fc2+e*(fc2_elements/2), w.scale2+e*(fc2_elements/16), w.weight2+e, wc2,
                        route_e, buf.expert_output, true);
                else
                    fused_rows<false, F16, 16><<<dim3(64, 1), 256, 0, ws>>>(wa, fidx + full, rem,
                        w.fc2+e*(fc2_elements/2), w.scale2+e*(fc2_elements/16), w.weight2+e, wc2,
                        route_e, buf.expert_output, true);
            }
        }
        if (tk.fc2_m1_cnt) {
            const int m1 = tk.fc2_m1_cnt;
            dim3 mg(128, m1);
            fused_fc2_rows1<F16><<<mg, 256, 0, ws>>>(wa, buf.fc2_m1_idx + tk.fc2_m1_off, m1,
                w.fc2+e*(fc2_elements/2), w.scale2+e*(fc2_elements/16), w.weight2+e,
                route_e, buf.expert_output);
        }
        if (!tk.fc2_blas.empty()) {
            const int nb = static_cast<int>(tk.fc2_blas.size());
            int order[16];
            for (int i = 0; i < nb; ++i) order[i] = i;
            for (int i = 1; i < nb; ++i) {
                const int v = order[i];
                const int mv = tk.fc2_blas[v][1];
                int j = i - 1;
                while (j >= 0 && tk.fc2_blas[order[j]][1] < mv) { order[j + 1] = order[j]; --j; }
                order[j + 1] = v;
            }
            for (int i = 0; i < nb; ++i) {
                const auto& b = tk.fc2_blas[order[i]];
                pool.linear(wk, wa + size_t(b[0]) * kIntermediate, wb2,
                    wc2 + size_t(b[0]) * kHidden, b[1], kHidden, kIntermediate);
            }
        }
        check(cudaGetLastError());
        if (tk.scatter_cnt) {
            scatter_rows<F16><<<grid(tk.scatter_cnt*kHidden),kThreads,0,ws>>>(
                tk.scatter_cnt,buf.scatter_idx + tk.scatter_off,route_e,wc2,buf.expert_output);
        }
        check(cudaGetLastError());
    }
    pool.join_all(stream);
    // Every per-tile buffer is contiguous and route-indexed identically to the
    // flattened [tiles*rows, ...] layout, so one metadata and one combine grid
    // cover all tiles with the same per-token arithmetic.
    rounding::metadata<<<grid(total), kThreads, 0, stream>>>(ids_tiles, buf.slots, buf.ones, total);
    rounding::combine<F16><<<grid(tiles * rows * kHidden), kThreads, 0, stream>>>(
        buf.expert_output, weights_tiles, buf.slots, output_tiles,
        size_t(tiles) * rows * kHidden, kHidden);
    check(cudaGetLastError());
}
}  // namespace

extern "C" apxinf_status_t apxinf_moe_source_exact_workspace_size(size_t* bytes) {
    return apxinf::framework::abi_boundary([&] {
        if (!bytes) throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"Null source-exact MoE workspace-size output");
        Scratch size{nullptr,0};
        Buffers layout(size,128);
        *bytes = size.used;
    });
}

extern "C" apxinf_status_t apxinf_moe_source_exact_multi_workspace_size(
    int32_t tiles, int32_t rows, size_t* bytes) {
    return apxinf::framework::abi_boundary([&] {
        if (!bytes || tiles < 1 || tiles > 16 || rows < 1 || rows > 128)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"Invalid source-exact multi MoE workspace request");
        Scratch size{nullptr,0};
        MultiBuffers layout(size,tiles,rows);
        *bytes = size.used;
    });
}

extern "C" apxinf_status_t apxinf_moe_source_exact_multi(apxinf_runtime_t runtime,
    const apxinf_moe_edge_nvfp4_spec_t* spec, const apxinf_moe_edge_nvfp4_bindings_t* base,
    int32_t tiles, int32_t rows, const void* input_tiles, const int32_t* ids_tiles,
    const float* weight_tiles, void* output_tiles, void* workspace, size_t workspace_bytes) {
    return apxinf::framework::abi_boundary([&] {
        if (!runtime || !spec || !base || spec->version != APXINF_MOE_EDGE_NVFP4_SPEC_VERSION ||
            (spec->dtype != APXINF_DTYPE_F16 && spec->dtype != APXINF_DTYPE_BF16) ||
            spec->tokens != rows || tiles < 1 || tiles > 16 || rows < 1 || rows > 128 ||
            spec->experts != kExperts || spec->top_k != kTop ||
            spec->hidden != kHidden || spec->intermediate != kIntermediate)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"Invalid source-exact multi MoE specification");
        if (!input_tiles || !ids_tiles || !weight_tiles || !output_tiles || !workspace ||
            reinterpret_cast<uintptr_t>(workspace) % 256)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"Invalid source-exact multi MoE bindings");
        if (!base->fc1_weight || !base->fc1_scales || !base->fc2_weight || !base->fc2_scales ||
            !base->fc1_alpha || !base->input_global_scale || !base->fc2_alpha || !base->down_input_scale)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"Invalid source-exact multi MoE weight bindings");
        const auto stream = static_cast<cudaStream_t>(base->stream);
        cudaStreamCaptureStatus capture{};
        check(cudaStreamIsCapturing(stream,&capture));
        if (capture != cudaStreamCaptureStatusNone)
            throw Failure(APXINF_STATUS_UNSUPPORTED,"Source-exact multi MoE requires eager execution");
        const Weights w{static_cast<const uint8_t*>(base->fc1_weight),static_cast<const uint8_t*>(base->fc1_scales),
                        static_cast<const uint8_t*>(base->fc2_weight),static_cast<const uint8_t*>(base->fc2_scales),
                        base->fc1_alpha,base->input_global_scale,base->fc2_alpha,base->down_input_scale};
        const Scratch scratch{workspace,workspace_bytes};
        if (spec->dtype == APXINF_DTYPE_F16)
            multi_routed<true>(tiles,rows,static_cast<const uint16_t*>(input_tiles),ids_tiles,weight_tiles,
                static_cast<uint16_t*>(output_tiles),w,scratch,stream);
        else
            multi_routed<false>(tiles,rows,static_cast<const uint16_t*>(input_tiles),ids_tiles,weight_tiles,
                static_cast<uint16_t*>(output_tiles),w,scratch,stream);
    });
}

static apxinf_status_t source_exact(apxinf_runtime_t runtime,
    const apxinf_moe_edge_nvfp4_spec_t* spec, const apxinf_moe_edge_nvfp4_bindings_t* bindings, bool scalar_rows) {
    return apxinf::framework::abi_boundary([&] {
        if (!runtime || !spec || !bindings || spec->version != APXINF_MOE_EDGE_NVFP4_SPEC_VERSION ||
            (spec->dtype != APXINF_DTYPE_F16 && spec->dtype != APXINF_DTYPE_BF16) ||
            spec->tokens < 1 || spec->tokens > 128 || spec->experts != kExperts || spec->top_k != kTop ||
            spec->hidden != kHidden || spec->intermediate != kIntermediate)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"Invalid source-exact MoE specification");
        if (scalar_rows && spec->tokens != 2 && spec->tokens != 4)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"Source-exact verifier requires two or four rows");
        const auto& b = *bindings;
        if (!b.input || !b.expert_ids || !b.expert_weights || !b.fc1_weight || !b.fc1_scales ||
            !b.fc2_weight || !b.fc2_scales || !b.fc1_alpha || !b.input_global_scale ||
            !b.fc2_alpha || !b.down_input_scale || !b.output || !b.workspace ||
            reinterpret_cast<uintptr_t>(b.workspace) % 256)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"Invalid source-exact MoE bindings");
        const auto stream = static_cast<cudaStream_t>(b.stream);
        cudaStreamCaptureStatus capture{};
        check(cudaStreamIsCapturing(stream,&capture));
        // Single-row decode is fully device-driven (no host route sync), so
        // its five-launch sequence is safe to capture in a CUDA graph.
        if (capture != cudaStreamCaptureStatusNone && !(spec->tokens == 1 && !scalar_rows))
            throw Failure(APXINF_STATUS_UNSUPPORTED,"Source-exact W4A4 requires eager execution");
        const Weights w{static_cast<const uint8_t*>(b.fc1_weight),static_cast<const uint8_t*>(b.fc1_scales),
                        static_cast<const uint8_t*>(b.fc2_weight),static_cast<const uint8_t*>(b.fc2_scales),
                        b.fc1_alpha,b.input_global_scale,b.fc2_alpha,b.down_input_scale};
        const Scratch scratch{b.workspace,b.workspace_bytes};
        const auto* input = static_cast<const uint16_t*>(b.input);
        auto* output = static_cast<uint16_t*>(b.output);
        if (spec->dtype == APXINF_DTYPE_F16) {
            routed<true>(spec->tokens,input,b.expert_ids,b.expert_weights,w,output,scratch,stream,scalar_rows,nullptr);
        } else {
            routed<false>(spec->tokens,input,b.expert_ids,b.expert_weights,w,output,scratch,stream,scalar_rows,nullptr);
        }
    });
}

extern "C" apxinf_status_t apxinf_moe_source_exact(apxinf_runtime_t runtime,
    const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings) {
    return source_exact(runtime, spec, bindings, false);
}

extern "C" apxinf_status_t apxinf_moe_source_exact_verifier(apxinf_runtime_t runtime,
    const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings) {
    return source_exact(runtime, spec, bindings, true);
}

extern "C" apxinf_status_t apxinf_moe_source_exact_shared_write(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings,
    const apxinf_moe_source_exact_shared_bindings_t* shared) {
    return apxinf::framework::abi_boundary([&] {
        if (!runtime || !spec || !bindings || !shared || !shared->block ||
            !shared->shared_logits || !shared->output ||
            spec->version != APXINF_MOE_EDGE_NVFP4_SPEC_VERSION ||
            (spec->dtype != APXINF_DTYPE_F16 && spec->dtype != APXINF_DTYPE_BF16) ||
            spec->tokens != 1 || spec->experts != kExperts || spec->top_k != kTop ||
            spec->hidden != kHidden || spec->intermediate != kIntermediate)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                          "Invalid source-exact MoE shared-write specification");
        const auto& b = *bindings;
        if (!b.input || !b.expert_ids || !b.expert_weights || !b.fc1_weight || !b.fc1_scales ||
            !b.fc2_weight || !b.fc2_scales || !b.fc1_alpha || !b.input_global_scale ||
            !b.fc2_alpha || !b.down_input_scale || !b.output || !b.workspace ||
            reinterpret_cast<uintptr_t>(b.workspace) % 256)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "Invalid source-exact MoE bindings");
        const auto stream = static_cast<cudaStream_t>(b.stream);
        cudaStreamCaptureStatus capture{};
        check(cudaStreamIsCapturing(stream, &capture));
        const Weights w{static_cast<const uint8_t*>(b.fc1_weight), static_cast<const uint8_t*>(b.fc1_scales),
                        static_cast<const uint8_t*>(b.fc2_weight), static_cast<const uint8_t*>(b.fc2_scales),
                        b.fc1_alpha, b.input_global_scale, b.fc2_alpha, b.down_input_scale};
        const Scratch scratch{b.workspace, b.workspace_bytes};
        const auto* input = static_cast<const uint16_t*>(b.input);
        auto* output = static_cast<uint16_t*>(b.output);
        const SharedWrite sw{static_cast<const uint16_t*>(shared->block),
                             static_cast<const uint16_t*>(shared->shared_logits),
                             static_cast<uint16_t*>(shared->output)};
        if (spec->dtype == APXINF_DTYPE_F16) {
            routed<true>(1, input, b.expert_ids, b.expert_weights, w, output, scratch, stream, false, &sw);
        } else {
            routed<false>(1, input, b.expert_ids, b.expert_weights, w, output, scratch, stream, false, &sw);
        }
    });
}

// Single-row source-exact decode split into two independently schedulable
// stages: `decode_experts` (quantize + FC1 + SwiGLU/QDQ + FC2, writing the
// routed expert outputs into the workspace) and `decode_combine` (combine +
// shared-expert write). Both must run on the same stream/workspace in order;
// scheduling peer work between them is the caller's responsibility.
extern "C" apxinf_status_t apxinf_moe_source_exact_decode_experts(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings) {
    return apxinf::framework::abi_boundary([&] {
        if (!runtime || !spec || !bindings ||
            spec->version != APXINF_MOE_EDGE_NVFP4_SPEC_VERSION ||
            (spec->dtype != APXINF_DTYPE_F16 && spec->dtype != APXINF_DTYPE_BF16) ||
            spec->tokens != 1 || spec->experts != kExperts || spec->top_k != kTop ||
            spec->hidden != kHidden || spec->intermediate != kIntermediate)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                          "Invalid source-exact MoE decode-experts specification");
        const auto& b = *bindings;
        if (!b.input || !b.expert_ids || !b.expert_weights || !b.fc1_weight || !b.fc1_scales ||
            !b.fc2_weight || !b.fc2_scales || !b.fc1_alpha || !b.input_global_scale ||
            !b.fc2_alpha || !b.down_input_scale || !b.output || !b.workspace ||
            reinterpret_cast<uintptr_t>(b.workspace) % 256)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "Invalid source-exact MoE bindings");
        const auto stream = static_cast<cudaStream_t>(b.stream);
        cudaStreamCaptureStatus capture{};
        check(cudaStreamIsCapturing(stream, &capture));
        const Weights w{static_cast<const uint8_t*>(b.fc1_weight), static_cast<const uint8_t*>(b.fc1_scales),
                        static_cast<const uint8_t*>(b.fc2_weight), static_cast<const uint8_t*>(b.fc2_scales),
                        b.fc1_alpha, b.input_global_scale, b.fc2_alpha, b.down_input_scale};
        const Scratch scratch{b.workspace, b.workspace_bytes};
        const auto* input = static_cast<const uint16_t*>(b.input);
        if (spec->dtype == APXINF_DTYPE_F16) {
            decode_experts<true>(input, b.expert_ids, w, scratch, stream);
        } else {
            decode_experts<false>(input, b.expert_ids, w, scratch, stream);
        }
    });
}

extern "C" apxinf_status_t apxinf_moe_source_exact_decode_combine(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings,
    const apxinf_moe_source_exact_shared_bindings_t* shared) {
    return apxinf::framework::abi_boundary([&] {
        if (!runtime || !spec || !bindings || !shared || !shared->block ||
            !shared->shared_logits || !shared->output ||
            spec->version != APXINF_MOE_EDGE_NVFP4_SPEC_VERSION ||
            (spec->dtype != APXINF_DTYPE_F16 && spec->dtype != APXINF_DTYPE_BF16) ||
            spec->tokens != 1 || spec->experts != kExperts || spec->top_k != kTop ||
            spec->hidden != kHidden || spec->intermediate != kIntermediate)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                          "Invalid source-exact MoE decode-combine specification");
        const auto& b = *bindings;
        if (!b.expert_ids || !b.expert_weights || !b.output || !b.workspace ||
            reinterpret_cast<uintptr_t>(b.workspace) % 256)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "Invalid source-exact MoE bindings");
        const auto stream = static_cast<cudaStream_t>(b.stream);
        cudaStreamCaptureStatus capture{};
        check(cudaStreamIsCapturing(stream, &capture));
        const Scratch scratch{b.workspace, b.workspace_bytes};
        const SharedWrite sw{static_cast<const uint16_t*>(shared->block),
                             static_cast<const uint16_t*>(shared->shared_logits),
                             static_cast<uint16_t*>(shared->output)};
        auto* output = static_cast<uint16_t*>(b.output);
        if (spec->dtype == APXINF_DTYPE_F16) {
            decode_combine_only<true>(b.expert_weights, b.expert_ids, &sw, output, scratch, stream);
        } else {
            decode_combine_only<false>(b.expert_weights, b.expert_ids, &sw, output, scratch, stream);
        }
    });
}

#include <memory>
namespace source_exact_graph {

__device__ int expert(const int32_t* ids, int route) {
    const int value = ids[route];
    return value >= 0 && value < kExperts ? value : 0;
}

__global__ void validate(const int32_t* ids, const float* weights, int rows, int* error) {
    const int route = int(threadIdx.x);
    if (route >= rows * kTop) return;
    const int value = ids[route];
    bool invalid = value < 0 || value >= kExperts || !isfinite(weights[route]) || weights[route] < 0;
    for (int slot = 0; slot < route % kTop; ++slot)
        invalid |= ids[(route / kTop) * kTop + slot] == value;
    if (invalid) atomicOr(error, 1);
}

template <bool F16>
__global__ void quantize_slot(int k, const uint16_t* input, const int32_t* ids,
                              int route, const float* global_ptr, uint8_t* packed, uint8_t* scales) {
    const int col = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= k / 16) return;
    float values[16], peak = 0;
    for (int j = 0; j < 16; ++j) {
        values[j] = rounding::load<F16>(input[col * 16 + j]);
        peak = fmaxf(peak, fabsf(values[j]));
    }
    const float global = global_ptr[expert(ids, route)];
    const __nv_fp8_e4m3 sf(fminf(448.0F, __fdiv_rn(__fdiv_rn(peak, 6.0F), global)));
    scales[col] = sf.__x;
    const float combined = __fmul_rn(static_cast<float>(sf), global);
    for (int j = 0; j < 8; ++j) {
        const float lo = combined == 0 ? 0 : __fdiv_rn(values[j * 2], combined);
        const float hi = combined == 0 ? 0 : __fdiv_rn(values[j * 2 + 1], combined);
        packed[col * 8 + j] = code(lo) | (code(hi) << 4);
    }
}

__global__ void unpack_activation_slot(int k, const uint8_t* packed, const uint8_t* scales,
                                      const float* global, const int32_t* ids, int route, float* output) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < k) output[i] = qdq::activation(packed, scales, global[expert(ids, route)], 0, i, k);
}

__global__ void unpack_weight_slot(int n, int k, int intermediate, const uint8_t* packed,
                                  const uint8_t* scales, const float* global,
                                  const int32_t* ids, int route, float* output) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n * k) return;
    const int e = expert(ids, route);
    output[i] = qdq::weight(packed + size_t(e) * n * k / 2,
        scales + size_t(e) * n * k / 16, global[e], i / k, i % k, k, intermediate);
}

template <bool F16>
__global__ void scatter_slot(const float* fc2, uint16_t* output, int route) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < kHidden) output[route * kHidden + i] = rounding::round<F16>(fc2[i]);
}

struct Plan {
    int rows;
    bool fp16;
    apxinf_moe_edge_nvfp4_bindings_t bindings;
    Scratch scratch;
    Buffers buffers;
    Blas blas;
    int32_t* flags;

    static Scratch prepare_scratch(int rows, const apxinf_moe_edge_nvfp4_bindings_t& value) {
        if (rows != 1 && rows != 2 && rows != 4) throw std::runtime_error("Unsupported prototype row count");
        cudaStreamCaptureStatus capture{};
        check(cudaStreamIsCapturing(static_cast<cudaStream_t>(value.stream), &capture));
        if (capture != cudaStreamCaptureStatusNone) throw std::runtime_error("Prepare outside capture");
        if (!value.workspace || reinterpret_cast<uintptr_t>(value.workspace) % 256)
            throw std::runtime_error("Invalid prototype workspace");
        return Scratch{value.workspace, value.workspace_bytes};
    }

    Plan(int count, bool f16, apxinf_moe_edge_nvfp4_bindings_t value, int32_t* errors)
        : rows(count), fp16(f16), bindings(value), scratch(prepare_scratch(count, value)),
          buffers(scratch, count), flags(errors) {
        blas.bind(stream(), buffers.blas);
    }
    ~Plan() { cudaStreamSynchronize(stream()); }
    Plan(const Plan&) = delete;
    Plan& operator=(const Plan&) = delete;
    cudaStream_t stream() const { return static_cast<cudaStream_t>(bindings.stream); }

    template <bool F16> void enqueue_typed() {
        const auto& b = bindings;
        const auto* input = static_cast<const uint16_t*>(b.input);
        const Weights w{static_cast<const uint8_t*>(b.fc1_weight), static_cast<const uint8_t*>(b.fc1_scales),
            static_cast<const uint8_t*>(b.fc2_weight), static_cast<const uint8_t*>(b.fc2_scales),
            b.fc1_alpha, b.input_global_scale, b.fc2_alpha, b.down_input_scale};
        validate<<<1, 32, 0, stream()>>>(b.expert_ids, b.expert_weights, rows, flags);
        for (int route = 0; route < rows * kTop; ++route) {
            quantize_slot<F16><<<grid(kHidden / 16), kThreads, 0, stream()>>>(kHidden,
                input + (route / kTop) * kHidden, b.expert_ids, route, w.input1, buffers.packed, buffers.scales);
            unpack_activation_slot<<<grid(kHidden), kThreads, 0, stream()>>>(kHidden,
                buffers.packed, buffers.scales, w.input1, b.expert_ids, route, buffers.a);
            unpack_weight_slot<<<grid(2 * kIntermediate * kHidden), kThreads, 0, stream()>>>(
                2 * kIntermediate, kHidden, kIntermediate, w.fc1, w.scale1, w.weight1,
                b.expert_ids, route, buffers.b);
            blas.linear(buffers.a, buffers.b, buffers.c, 1, 2 * kIntermediate, kHidden, false);
            swiglu<F16><<<grid(kIntermediate), kThreads, 0, stream()>>>(1, buffers.c, buffers.activated);
            quantize_slot<F16><<<grid(kIntermediate / 16), kThreads, 0, stream()>>>(kIntermediate,
                buffers.activated, b.expert_ids, route, w.input2, buffers.packed, buffers.scales);
            unpack_activation_slot<<<grid(kIntermediate), kThreads, 0, stream()>>>(kIntermediate,
                buffers.packed, buffers.scales, w.input2, b.expert_ids, route, buffers.a);
            unpack_weight_slot<<<grid(kHidden * kIntermediate), kThreads, 0, stream()>>>(
                kHidden, kIntermediate, 0, w.fc2, w.scale2, w.weight2, b.expert_ids, route, buffers.b);
            blas.linear(buffers.a, buffers.b, buffers.c, 1, kHidden, kIntermediate, false);
            scatter_slot<F16><<<grid(kHidden), kThreads, 0, stream()>>>(buffers.c, buffers.expert_output, route);
        }
        rounding::metadata<<<grid(rows * kTop), kThreads, 0, stream()>>>(
            b.expert_ids, buffers.slots, buffers.ones, rows * kTop);
        rounding::combine<F16><<<grid(rows * kHidden), kThreads, 0, stream()>>>(buffers.expert_output,
            b.expert_weights, buffers.slots, static_cast<uint16_t*>(b.output), rows * kHidden, kHidden);
        check(cudaGetLastError());
    }
    void enqueue() { if (fp16) enqueue_typed<true>(); else enqueue_typed<false>(); }
};
}

struct apxinf_moe_source_exact_graph_plan {
    int device;
    source_exact_graph::Plan execution;
    apxinf_moe_source_exact_graph_plan(int owner, int rows, bool f16,
        const apxinf_moe_edge_nvfp4_bindings_t& bindings, int32_t* flags)
        : device(owner), execution(rows, f16, bindings, flags) {}
};

extern "C" apxinf_status_t apxinf_moe_source_exact_graph_create(apxinf_runtime_t runtime,
    const apxinf_moe_edge_nvfp4_spec_t* spec, const apxinf_moe_edge_nvfp4_bindings_t* b,
    int32_t* error_flags, apxinf_moe_source_exact_graph_plan** output) {
    return apxinf::framework::abi_boundary([&] {
        if (!output) throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"Null source-exact Graph output");
        *output = nullptr;
        if (!runtime || !spec || !b || !error_flags || spec->version != APXINF_MOE_EDGE_NVFP4_SPEC_VERSION ||
            (spec->dtype != APXINF_DTYPE_F16 && spec->dtype != APXINF_DTYPE_BF16) ||
            (spec->tokens != 1 && spec->tokens != 2 && spec->tokens != 4) || spec->experts != 256 ||
            spec->top_k != 8 || spec->hidden != 2048 || spec->intermediate != 512)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"Invalid source-exact short-row Graph specification");
        if (!b->input || !b->expert_ids || !b->expert_weights || !b->fc1_weight || !b->fc1_scales ||
            !b->fc1_alpha || !b->input_global_scale || !b->fc2_weight || !b->fc2_scales ||
            !b->fc2_alpha || !b->down_input_scale || !b->workspace || !b->output ||
            reinterpret_cast<uintptr_t>(b->workspace) % 256 || reinterpret_cast<uintptr_t>(error_flags) % 4)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"Invalid source-exact Graph bindings");
        cudaStreamCaptureStatus capture{};
        check(cudaStreamIsCapturing(static_cast<cudaStream_t>(b->stream),&capture));
        if (capture != cudaStreamCaptureStatusNone)
            throw Failure(APXINF_STATUS_UNSUPPORTED,"Prepare source-exact Graph outside capture");
        int device = -1; check(cudaGetDevice(&device));
        if (device != runtime->device)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"Source-exact Graph runtime device mismatch");
        cudaDeviceProp caps{}; check(cudaGetDeviceProperties(&caps,device));
        if (caps.major * 10 + caps.minor != 110)
            throw Failure(APXINF_STATUS_UNSUPPORTED,"Source-exact Graph requires SM110");
        auto prepared = std::make_unique<apxinf_moe_source_exact_graph_plan>(
            device, spec->tokens, spec->dtype == APXINF_DTYPE_F16, *b, error_flags);
        *output = prepared.release();
    });
}

extern "C" apxinf_status_t apxinf_moe_source_exact_graph_enqueue(apxinf_moe_source_exact_graph_plan* plan) {
    return apxinf::framework::abi_boundary([&] {
        if (!plan) throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"Null source-exact Graph plan");
        int device = -1; check(cudaGetDevice(&device));
        if (device != plan->device)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"Source-exact Graph device differs from its plan");
        plan->execution.enqueue();
    });
}

extern "C" apxinf_status_t apxinf_moe_source_exact_graph_destroy(apxinf_moe_source_exact_graph_plan* plan) {
    return apxinf::framework::abi_boundary([&] {
        if (!plan) return;
        int device = -1; check(cudaGetDevice(&device));
        if (device != plan->device)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"Destroy source-exact Graph on its owning device");
        cudaStreamCaptureStatus capture{};
        check(cudaStreamIsCapturing(plan->execution.stream(),&capture));
        if (capture != cudaStreamCaptureStatusNone)
            throw Failure(APXINF_STATUS_UNSUPPORTED,"Destroy source-exact Graph outside capture");
        check(cudaStreamSynchronize(plan->execution.stream()));
        delete plan;
    });
}

// Appended to source_exact.cu after its existing scalar/verifier API.
#include "source_grouped_graph.cuh"

struct apxinf_moe_source_grouped_graph_plan {
    int device;
    source_grouped::Plan execution;
    apxinf_moe_source_grouped_graph_plan(int owner, int rows, bool fp16,
        const apxinf_moe_edge_nvfp4_bindings_t& bindings, int32_t* flags)
        : device(owner), execution(rows, fp16, bindings, flags) {}
};

extern "C" apxinf_status_t apxinf_moe_source_grouped_graph_create(apxinf_runtime_t runtime,
    const apxinf_moe_edge_nvfp4_spec_t* spec, const apxinf_moe_edge_nvfp4_bindings_t* bindings,
    int32_t* flags, apxinf_moe_source_grouped_graph_plan** output) {
    return apxinf::framework::abi_boundary([&] {
        if (!output) throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "Null source-grouped plan output");
        *output = nullptr;
        if (!runtime || !spec || !bindings || !flags ||
            spec->version != APXINF_MOE_EDGE_NVFP4_SPEC_VERSION ||
            (spec->dtype != APXINF_DTYPE_F16 && spec->dtype != APXINF_DTYPE_BF16) ||
            spec->tokens < 1 || spec->tokens > 128 || spec->experts != kExperts ||
            spec->top_k != kTop || spec->hidden != kHidden || spec->intermediate != kIntermediate)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "Invalid source-grouped plan specification");
        const auto& b = *bindings;
        if (!b.input || !b.expert_ids || !b.expert_weights || !b.fc1_weight || !b.fc1_scales ||
            !b.fc2_weight || !b.fc2_scales || !b.fc1_alpha || !b.input_global_scale ||
            !b.fc2_alpha || !b.down_input_scale || !b.output || !b.workspace ||
            reinterpret_cast<uintptr_t>(b.workspace) % 256 || reinterpret_cast<uintptr_t>(flags) % 4)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "Invalid source-grouped plan bindings");
        cudaStreamCaptureStatus capture{};
        check(cudaStreamIsCapturing(static_cast<cudaStream_t>(b.stream), &capture));
        if (capture != cudaStreamCaptureStatusNone)
            throw Failure(APXINF_STATUS_UNSUPPORTED, "Prepare source-grouped execution outside capture");
        int device = -1;
        check(cudaGetDevice(&device));
        if (device != runtime->device)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "Source-grouped runtime device mismatch");
        cudaDeviceProp caps{};
        check(cudaGetDeviceProperties(&caps, device));
        if (caps.major * 10 + caps.minor != 110)
            throw Failure(APXINF_STATUS_UNSUPPORTED, "Source-grouped execution requires SM110");
        auto prepared = std::make_unique<apxinf_moe_source_grouped_graph_plan>(
            device, spec->tokens, spec->dtype == APXINF_DTYPE_F16, b, flags);
        *output = prepared.release();
    });
}

extern "C" apxinf_status_t apxinf_moe_source_grouped_graph_enqueue(apxinf_moe_source_grouped_graph_plan* plan) {
    return apxinf::framework::abi_boundary([&] {
        if (!plan) throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "Null source-grouped plan");
        int device = -1;
        check(cudaGetDevice(&device));
        if (device != plan->device)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "Source-grouped plan device mismatch");
        plan->execution.enqueue();
    });
}

extern "C" apxinf_status_t apxinf_moe_source_grouped_graph_destroy(apxinf_moe_source_grouped_graph_plan* plan) {
    return apxinf::framework::abi_boundary([&] {
        if (!plan) return;
        int device = -1;
        check(cudaGetDevice(&device));
        if (device != plan->device)
            throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "Destroy source-grouped plan on its owning device");
        cudaStreamCaptureStatus capture{};
        check(cudaStreamIsCapturing(plan->execution.stream(), &capture));
        if (capture != cudaStreamCaptureStatusNone)
            throw Failure(APXINF_STATUS_UNSUPPORTED, "Destroy source-grouped plan outside capture");
        check(cudaStreamSynchronize(plan->execution.stream()));
        delete plan;
    });
}
