#include "../../include/apxinf_cuda/moe.h"
#include "../../framework/runtime_internal.h"
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "resident_qdq.h"
#include "source_combine.cuh"

namespace {
constexpr int kHidden = 2048;
constexpr int kIntermediate = 512;
constexpr int kExperts = 256;
constexpr int kTop = 8;
constexpr int kThreads = 256;
constexpr int kWorkspace = 1024 * 1024;
namespace rounding = apxinf::nvfp4_moe_source;
namespace qdq = qwen4::resident_qdq;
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
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n * k) output[i] = qdq::weight(packed, scales, *global, i / k, i % k, k, intermediate);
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

struct Weights {
    const uint8_t *fc1, *scale1, *fc2, *scale2;
    const float *weight1, *input1, *weight2, *input2;
};

template <bool F16>
void routed(int tokens, const uint16_t* input, const int32_t* ids, const float* weights, const Weights& w,
            uint16_t* output, Scratch scratch, cudaStream_t stream, bool scalar_rows) {
    const int routes = tokens * kTop;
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
    Blas blas;
    blas.bind(stream,scratch_buffers.blas);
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
        unpack_weight<<<grid(fc1_elements),kThreads,0,stream>>>(2*kIntermediate,kHidden,kIntermediate,
            w.fc1+e*(fc1_elements/2),w.scale1+e*(fc1_elements/16),w.weight1+e,scratch_buffers.b);
        check(cudaGetLastError());
        blas.linear(scratch_buffers.a,scratch_buffers.b,scratch_buffers.c,m,2*kIntermediate,kHidden,scalar_rows);
        swiglu<F16><<<grid(m*kIntermediate),kThreads,0,stream>>>(m,scratch_buffers.c,scratch_buffers.activated);
        quantize<F16,false><<<grid(m*kIntermediate/16),kThreads,0,stream>>>(m,kIntermediate,scratch_buffers.activated,
            nullptr,w.input2+e,scratch_buffers.packed,scratch_buffers.scales);
        unpack_activation<<<grid(m*kIntermediate),kThreads,0,stream>>>(m,kIntermediate,scratch_buffers.packed,scratch_buffers.scales,w.input2+e,scratch_buffers.a);
        constexpr size_t fc2_elements = kHidden * kIntermediate;
        unpack_weight<<<grid(fc2_elements),kThreads,0,stream>>>(kHidden,kIntermediate,0,
            w.fc2+e*(fc2_elements/2),w.scale2+e*(fc2_elements/16),w.weight2+e,scratch_buffers.b);
        check(cudaGetLastError());
        blas.linear(scratch_buffers.a,scratch_buffers.b,scratch_buffers.c,m,kHidden,kIntermediate,scalar_rows);
        scatter<F16><<<grid(m*kHidden),kThreads,0,stream>>>(m,route,scratch_buffers.c,scratch_buffers.expert_output);
        check(cudaGetLastError());
    }
    rounding::metadata<<<grid(routes),kThreads,0,stream>>>(ids,scratch_buffers.slots,scratch_buffers.ones,routes);
    rounding::combine<F16><<<grid(tokens*kHidden),kThreads,0,stream>>>(scratch_buffers.expert_output,weights,scratch_buffers.slots,
        output,tokens*kHidden,kHidden);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(stream));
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
        if (capture != cudaStreamCaptureStatusNone)
            throw Failure(APXINF_STATUS_UNSUPPORTED,"Source-exact W4A4 requires eager execution");
        const Weights w{static_cast<const uint8_t*>(b.fc1_weight),static_cast<const uint8_t*>(b.fc1_scales),
                        static_cast<const uint8_t*>(b.fc2_weight),static_cast<const uint8_t*>(b.fc2_scales),
                        b.fc1_alpha,b.input_global_scale,b.fc2_alpha,b.down_input_scale};
        const Scratch scratch{b.workspace,b.workspace_bytes};
        const auto* input = static_cast<const uint16_t*>(b.input);
        auto* output = static_cast<uint16_t*>(b.output);
        if (spec->dtype == APXINF_DTYPE_F16) {
            routed<true>(spec->tokens,input,b.expert_ids,b.expert_weights,w,output,scratch,stream,scalar_rows);
        } else {
            routed<false>(spec->tokens,input,b.expert_ids,b.expert_weights,w,output,scratch,stream,scalar_rows);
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
