// Source-profile grouped execution. Requires the unchanged source_exact.cu first.
// Ordinary grouped GEMMs retain the actual number of tokens assigned to an
// expert. This is separate from the source-exact scalar verifier operation.
#pragma once
#include <memory>
#include <cstring>

namespace source_grouped {

__global__ void validate_routes(const int32_t* ids, const float* weights, int rows, int* flags) {
    const int route = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (route >= rows * kTop) return;
    const int id = ids[route];
    bool bad = id < 0 || id >= kExperts || !isfinite(weights[route]) || weights[route] < 0;
    for (int slot = 0; slot < route % kTop; ++slot)
        bad |= ids[(route / kTop) * kTop + slot] == id;
    if (bad) atomicOr(flags, 1);
}

__global__ void group_routes(const int32_t* ids, int rows, int32_t* counts, int32_t* map) {
    const int expert = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (expert >= kExperts) return;
    int count = 0;
    // Match torch.where(expert_mask[expert]): slot first, then token.
    for (int slot = 0; slot < kTop; ++slot)
        for (int token = 0; token < rows; ++token) {
            const int route = token * kTop + slot;
            if (ids[route] == expert && count < rows) map[expert * rows + count++] = route;
        }
    counts[expert] = count;
}

__global__ void begin(int32_t* cursor, const int32_t* flags, cudaGraphConditionalHandle loop) {
    if (!threadIdx.x) {
        *cursor = 0;
        cudaGraphSetConditional(loop, *flags == 0);
    }
}

__global__ void choose(const int32_t* cursor, const int32_t* counts, int rows,
                       int32_t* flags, cudaGraphConditionalHandle choice) {
    if (!threadIdx.x) {
        const int expert = *cursor;
        int count = expert >= 0 && expert < kExperts ? counts[expert] : -1;
        if (count < 0 || count > rows) {
            atomicOr(flags, 2);
            count = rows + 1; // No switch branch: never compute with a bad count.
        }
        cudaGraphSetConditional(choice, unsigned(count));
    }
}

__global__ void advance(int32_t* cursor, const int32_t* flags, cudaGraphConditionalHandle loop) {
    if (!threadIdx.x) {
        const int expert = ++*cursor;
        cudaGraphSetConditional(loop, expert < kExperts && *flags == 0);
    }
}

template <bool F16, bool Gather>
__global__ void quantize_group(int count, int k, const uint16_t* input, const int32_t* map,
                               int rows, const int32_t* cursor, const float* globals,
                               uint8_t* packed, uint8_t* scales) {
    const int index = int(blockIdx.x) * blockDim.x + threadIdx.x;
    const int columns = k / 16;
    if (index >= count * columns) return;
    const int row = index / columns, col = index % columns;
    const int expert = *cursor;
    const int logical = Gather ? map[expert * rows + row] / kTop : row;
    const uint16_t* source = input + logical * k + col * 16;
    float values[16], peak = 0;
    for (int j = 0; j < 16; ++j) {
        values[j] = rounding::load<F16>(source[j]);
        peak = fmaxf(peak, fabsf(values[j]));
    }
    const float global = globals[expert];
    const __nv_fp8_e4m3 sf(fminf(448.0F, __fdiv_rn(__fdiv_rn(peak, 6.0F), global)));
    scales[index] = sf.__x;
    const float combined = __fmul_rn(static_cast<float>(sf), global);
    for (int j = 0; j < 8; ++j) {
        const float lo = combined == 0 ? 0 : __fdiv_rn(values[j * 2], combined);
        const float hi = combined == 0 ? 0 : __fdiv_rn(values[j * 2 + 1], combined);
        packed[index * 8 + j] = code(lo) | (code(hi) << 4);
    }
}

__global__ void activation_group(int count, int k, const uint8_t* packed, const uint8_t* scales,
                                 const float* globals, const int32_t* cursor, float* output) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count * k) output[i] = qdq::activation(packed, scales, globals[*cursor], i / k, i % k, k);
}

__global__ void weight_group(int n, int k, int intermediate, const uint8_t* packed,
                             const uint8_t* scales, const float* globals,
                             const int32_t* cursor, float* output) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n * k) return;
    const int expert = *cursor;
    output[i] = qdq::weight(packed + size_t(expert) * n * k / 2,
        scales + size_t(expert) * n * k / 16, globals[expert], i / k, i % k, k, intermediate);
}

template <bool F16>
__global__ void scatter_group(int count, int rows, const int32_t* map, const int32_t* cursor,
                              const float* values, uint16_t* output) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count * kHidden) {
        const int route = map[*cursor * rows + i / kHidden];
        output[route * kHidden + i % kHidden] = rounding::round<F16>(values[i]);
    }
}

template <bool F16>
__global__ void combine_guarded(const uint16_t* raw, const float* weights, const int32_t* slots,
                                uint16_t* output, int count, const int32_t* flags) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count || *flags) return;
    const int token = i / kHidden, col = i % kHidden;
    float sum = 0;
    for (int rank = 0; rank < kTop; ++rank) {
        const int route = token * kTop + slots[token * kTop + rank];
        const float value = rounding::load<F16>(raw[route * kHidden + col]);
        const float weighted = rounding::load<F16>(rounding::round<F16>(__fmul_rn(value, weights[route])));
        sum = rounding::load<F16>(rounding::round<F16>(__fadd_rn(sum, weighted)));
    }
    output[i] = rounding::round<F16>(sum);
}

template <class F, class... A>
cudaGraphNode_t add_kernel(cudaGraph_t graph, const std::vector<cudaGraphNode_t>& dependencies,
                           F function, int blocks, A&... args) {
    void* params[] = {static_cast<void*>(&args)...};
    cudaKernelNodeParams value{};
    value.func = reinterpret_cast<void*>(function);
    value.gridDim = dim3(blocks); value.blockDim = dim3(kThreads); value.kernelParams = params;
    cudaGraphNode_t node = nullptr;
    check(cudaGraphAddKernelNode(&node, graph, dependencies.data(), dependencies.size(), &value));
    return node;
}

struct Plan {
    int rows;
    bool fp16;
    apxinf_moe_edge_nvfp4_bindings_t bindings;
    Scratch scratch;
    Buffers buffers;
    Blas blas;
    int32_t *flags, *counts = nullptr, *map = nullptr, *cursor = nullptr;
    cudaStream_t capture_stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    std::vector<cudaGraph_t> branches;

    static Scratch checked_scratch(int rows, const apxinf_moe_edge_nvfp4_bindings_t& b) {
        if (rows < 1 || rows > 128) throw std::runtime_error("Grouped rows must be in1..128");
        cudaStreamCaptureStatus status{};
        check(cudaStreamIsCapturing(static_cast<cudaStream_t>(b.stream), &status));
        if (status != cudaStreamCaptureStatusNone) throw std::runtime_error("Prepare grouped plan outside capture");
        if (!b.workspace || reinterpret_cast<uintptr_t>(b.workspace) % 256)
            throw std::runtime_error("Invalid grouped workspace");
        return Scratch{b.workspace, b.workspace_bytes};
    }
    Plan(int rows, bool fp16, apxinf_moe_edge_nvfp4_bindings_t b, int32_t* flags)
        : rows(rows), fp16(fp16), bindings(b), scratch(checked_scratch(rows, b)),
          buffers(scratch, rows), flags(flags) {
        try {
            if (!flags) throw std::runtime_error("Grouped flag binding is required");
            check(cudaMalloc(&counts, kExperts * sizeof(int32_t)));
            check(cudaMalloc(&map, kExperts * rows * sizeof(int32_t)));
            check(cudaMalloc(&cursor, sizeof(int32_t)));
            check(cudaStreamCreateWithFlags(&capture_stream, cudaStreamNonBlocking));
            blas.bind(capture_stream, buffers.blas);
            // Prime the exact grouped shapes on private workspace only. Never
            // read or overwrite user input/output/weights during preparation.
            check(cudaMemsetAsync(buffers.a, 0, rows * kHidden * sizeof(float), capture_stream));
            check(cudaMemsetAsync(buffers.b, 0, 2 * kIntermediate * kHidden * sizeof(float), capture_stream));
            for (int n = 1; n <= rows; ++n) {
                blas.linear(buffers.a, buffers.b, buffers.c, n, 2 * kIntermediate, kHidden, false);
                blas.linear(buffers.a, buffers.b, buffers.c, n, kHidden, kIntermediate, false);
            }
            check(cudaStreamSynchronize(capture_stream));
            if (fp16) prepare_branches<true>(); else prepare_branches<false>();
            check(cudaGraphCreate(&graph, 0));
            if (fp16) append<true>(graph, {}); else append<false>(graph, {});
            cudaGraphInstantiateParams ip{};
            check(cudaGraphInstantiateWithParams(&executable, graph, &ip));
        } catch (...) { release(); throw; }
    }
    Plan(const Plan&) = delete;
    Plan& operator=(const Plan&) = delete;
    ~Plan() { release(); }
    cudaStream_t stream() const { return static_cast<cudaStream_t>(bindings.stream); }
    void release() noexcept {
        if (executable) cudaStreamSynchronize(stream());
        if (capture_stream) cudaStreamSynchronize(capture_stream);
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
        for (auto branch : branches) if (branch) cudaGraphDestroy(branch);
        branches.clear();
        if (capture_stream) cudaStreamDestroy(capture_stream);
        if (cursor) cudaFree(cursor);
        if (map) cudaFree(map);
        if (counts) cudaFree(counts);
        executable = nullptr; graph = nullptr; capture_stream = nullptr;
        cursor = nullptr; map = nullptr; counts = nullptr;
    }
    template <bool F16> void pipeline(int n) {
        const auto& b = bindings;
        const Weights w{static_cast<const uint8_t*>(b.fc1_weight), static_cast<const uint8_t*>(b.fc1_scales),
            static_cast<const uint8_t*>(b.fc2_weight), static_cast<const uint8_t*>(b.fc2_scales),
            b.fc1_alpha, b.input_global_scale, b.fc2_alpha, b.down_input_scale};
        quantize_group<F16, true><<<grid(n*kHidden/16), kThreads, 0, capture_stream>>>(n, kHidden,
            static_cast<const uint16_t*>(b.input), map, rows, cursor, w.input1, buffers.packed, buffers.scales);
        activation_group<<<grid(n*kHidden), kThreads, 0, capture_stream>>>(n, kHidden,
            buffers.packed, buffers.scales, w.input1, cursor, buffers.a);
        weight_group<<<grid(2*kIntermediate*kHidden), kThreads, 0, capture_stream>>>(2*kIntermediate,
            kHidden, kIntermediate, w.fc1, w.scale1, w.weight1, cursor, buffers.b);
        blas.linear(buffers.a, buffers.b, buffers.c, n, 2*kIntermediate, kHidden, false);
        swiglu<F16><<<grid(n*kIntermediate), kThreads, 0, capture_stream>>>(n, buffers.c, buffers.activated);
        quantize_group<F16, false><<<grid(n*kIntermediate/16), kThreads, 0, capture_stream>>>(n, kIntermediate,
            buffers.activated, map, rows, cursor, w.input2, buffers.packed, buffers.scales);
        activation_group<<<grid(n*kIntermediate), kThreads, 0, capture_stream>>>(n, kIntermediate,
            buffers.packed, buffers.scales, w.input2, cursor, buffers.a);
        weight_group<<<grid(kHidden*kIntermediate), kThreads, 0, capture_stream>>>(kHidden,
            kIntermediate, 0, w.fc2, w.scale2, w.weight2, cursor, buffers.b);
        blas.linear(buffers.a, buffers.b, buffers.c, n, kHidden, kIntermediate, false);
        scatter_group<F16><<<grid(n*kHidden), kThreads, 0, capture_stream>>>(n, rows,
            map, cursor, buffers.c, buffers.expert_output);
        check(cudaGetLastError());
    }
    template <bool F16> void prepare_branches() {
        for (int n = 1; n <= rows; ++n) {
            cudaGraph_t branch = nullptr;
            check(cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeRelaxed));
            pipeline<F16>(n);
            check(cudaStreamEndCapture(capture_stream, &branch));
            branches.push_back(branch);
        }
    }
    template <bool F16> cudaGraphNode_t append(cudaGraph_t graph,
        const std::vector<cudaGraphNode_t>& dependencies) {
        auto ids = bindings.expert_ids; auto weights = bindings.expert_weights;
        auto valid = add_kernel(graph, dependencies, validate_routes, grid(rows*kTop), ids, weights, rows, flags);
        auto groups = add_kernel(graph, {valid}, group_routes, 1, ids, rows, counts, map);
        cudaGraphConditionalHandle loop{};
        check(cudaGraphConditionalHandleCreate(&loop, graph, 0, cudaGraphCondAssignDefault));
        auto start = add_kernel(graph, {groups}, begin, 1, cursor, flags, loop);
        cudaGraphNodeParams wp{}; wp.type = cudaGraphNodeTypeConditional;
        wp.conditional.handle = loop; wp.conditional.type = cudaGraphCondTypeWhile; wp.conditional.size = 1;
        cudaGraphNode_t while_node = nullptr;
        check(cudaGraphAddNode(&while_node, graph, &start, nullptr, 1, &wp));
        cudaGraph_t body = wp.conditional.phGraph_out[0];
        cudaGraphConditionalHandle choice{};
        check(cudaGraphConditionalHandleCreate(&choice, body, 0, cudaGraphCondAssignDefault));
        auto choose_node = add_kernel(body, {}, choose, 1, cursor, counts, rows, flags, choice);
        cudaGraphNodeParams sp{}; sp.type = cudaGraphNodeTypeConditional;
        sp.conditional.handle = choice; sp.conditional.type = cudaGraphCondTypeSwitch; sp.conditional.size = rows+1;
        cudaGraphNode_t switch_node = nullptr;
        check(cudaGraphAddNode(&switch_node, body, &choose_node, nullptr, 1, &sp));
        cudaGraphNode_t empty = nullptr;
        check(cudaGraphAddEmptyNode(&empty, sp.conditional.phGraph_out[0], nullptr, 0));
        for (int n = 1; n <= rows; ++n) {
            cudaGraphNode_t child = nullptr;
            check(cudaGraphAddChildGraphNode(&child, sp.conditional.phGraph_out[n],
                nullptr, 0, branches[n-1]));
        }
        add_kernel(body, {switch_node}, advance, 1, cursor, flags, loop);
        // Metadata is bounds-safe even for invalid IDs; final publication is
        // suppressed if this request or any earlier request set a sticky flag.
        auto slots = buffers.slots; auto ones = buffers.ones;
        int route_count = rows*kTop;
        auto meta = add_kernel(graph, {while_node}, rounding::metadata, grid(route_count), ids, slots, ones, route_count);
        auto raw = static_cast<const uint16_t*>(buffers.expert_output);
        auto output = static_cast<uint16_t*>(bindings.output); int total = rows*kHidden;
        return add_kernel(graph, {meta}, combine_guarded<F16>, grid(total), raw, weights, slots, output, total, flags);
    }
    void enqueue() {
        cudaStreamCaptureStatus status{}; unsigned long long id = 0;
        cudaGraph_t outer = nullptr;
        const cudaGraphNode_t* dependencies = nullptr;
        const cudaGraphEdgeData* edges = nullptr;
        size_t count = 0;
        check(cudaStreamGetCaptureInfo(stream(), &status, &id, &outer, &dependencies, &edges, &count));
        if (status == cudaStreamCaptureStatusNone) {
            check(cudaGraphLaunch(executable, stream()));
            return;
        }
        if (status != cudaStreamCaptureStatusActive || !outer)
            throw std::runtime_error("Invalid caller capture for grouped MoE");
        std::vector<cudaGraphNode_t> owned;
        if (count) owned.assign(dependencies, dependencies+count);
        const cudaGraphEdgeData empty{};
        for (size_t i=0; i<count; ++i)
            if (!edges || std::memcmp(edges+i, &empty, sizeof(empty)))
                throw std::runtime_error("Unsupported nondefault capture edge");
        auto last = fp16 ? append<true>(outer, owned) : append<false>(outer, owned);
        check(cudaStreamUpdateCaptureDependencies(stream(), &last, nullptr, 1, cudaStreamSetCaptureDependencies));
    }
};
} // namespace source_grouped
