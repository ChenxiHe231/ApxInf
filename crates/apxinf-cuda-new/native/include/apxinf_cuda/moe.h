#pragma once

#include "moe_types.h"
#include "runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

apxinf_status_t apxinf_moe_route_topk(
    apxinf_runtime_t runtime, const apxinf_moe_route_spec_t* spec,
    const apxinf_moe_route_bindings_t* bindings);

apxinf_status_t apxinf_moe_route_topk_only(
    apxinf_runtime_t runtime, const apxinf_moe_route_spec_t* spec,
    const apxinf_moe_route_bindings_t* bindings);
apxinf_status_t apxinf_moe_route_topk_source_order(
    apxinf_runtime_t runtime, const apxinf_moe_route_spec_t* spec,
    const apxinf_moe_route_bindings_t* bindings);

apxinf_status_t apxinf_moe_combine(
    apxinf_runtime_t runtime, const apxinf_moe_combine_spec_t* spec,
    const apxinf_moe_combine_bindings_t* bindings);

apxinf_status_t apxinf_moe_add_shared(
    apxinf_runtime_t runtime, const apxinf_moe_combine_spec_t* spec,
    const apxinf_moe_add_shared_bindings_t* bindings);

apxinf_status_t apxinf_moe_nvfp4_experts(
    apxinf_runtime_t runtime, const apxinf_moe_nvfp4_experts_spec_t* spec,
    const apxinf_moe_nvfp4_experts_bindings_t* bindings);

apxinf_status_t apxinf_moe_edge_nvfp4_workspace_size(
    const apxinf_moe_edge_nvfp4_spec_t* spec, size_t* workspace_bytes);

/* Preload the declared profile's fixed modules outside capture. Does not
 * execute model data, tune, or allocate an inference workspace. */
apxinf_status_t apxinf_moe_edge_nvfp4_prepare_profile(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    void* stream);

/* Separate FC1 profile: round linear outputs, SiLU and product to spec.dtype
 * before NVFP4 requantization. Original fused-F32 entry points are unchanged. */
apxinf_status_t apxinf_moe_edge_nvfp4_prepare_source_activation(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    void* stream);

apxinf_status_t apxinf_moe_edge_nvfp4_source_activation(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings);

/* Full profile rounding, including FC2 before routing and expert-ID-ordered
 * partial sums. Uses prepare_source_activation and the same workspace size. */
apxinf_status_t apxinf_moe_edge_nvfp4_source_profile(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings);

apxinf_status_t apxinf_moe_edge_nvfp4(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings);

/* Compact source-order FP32 GEMM on both NVFP4 QDQ operands. Eager only.
 * The workspace is bound once and may be reused serially on one stream. */
apxinf_status_t apxinf_moe_source_exact_workspace_size(size_t* workspace_bytes);
apxinf_status_t apxinf_moe_source_exact(apxinf_runtime_t runtime,
    const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings);
/* Single-row source-exact decode whose combine kernel writes the shared
 * write result (`WriteWithSharedLogits`, groups == 1) directly to
 * shared_bindings->output instead of materialising the routed vector. */
apxinf_status_t apxinf_moe_source_exact_shared_write(apxinf_runtime_t runtime,
    const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings,
    const apxinf_moe_source_exact_shared_bindings_t* shared);
/* Split single-row decode: the expert chain (quantize + FC1 + SwiGLU/QDQ +
 * FC2) and the combining shared write may be enqueued as two stages so the
 * caller can schedule independent peer work between them. Both use the same
 * workspace and stream, and must run in order. */
apxinf_status_t apxinf_moe_source_exact_decode_experts(apxinf_runtime_t runtime,
    const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings);
apxinf_status_t apxinf_moe_source_exact_decode_combine(apxinf_runtime_t runtime,
    const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings,
    const apxinf_moe_source_exact_shared_bindings_t* shared);
/* Two/four-row verification preserves single-token GEMM reductions while
 * sharing expert QDQ and unpacked weights. Same workspace, eager only. */
apxinf_status_t apxinf_moe_source_exact_verifier(apxinf_runtime_t runtime,
    const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings);

// Same numerical/workspace contract as apxinf_moe_edge_nvfp4. The caller
// supplies independently scheduled peer work; this function creates no stream.
// Qualified CUDA13.2+ SM110/20-SM M4 Qwen geometry reserves two SMs for that
// peer. All other geometries retain the full persistent grid.
apxinf_status_t apxinf_moe_edge_nvfp4_concurrent(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings);

apxinf_status_t apxinf_moe_edge_bf16_decode_workspace_size(
    const apxinf_moe_edge_bf16_decode_spec_t* spec, size_t* workspace_bytes);

apxinf_status_t apxinf_moe_edge_bf16_decode(
    apxinf_runtime_t runtime, const apxinf_moe_edge_bf16_decode_spec_t* spec,
    const apxinf_moe_edge_bf16_decode_bindings_t* bindings);


/* Prepared short-row source-exact execution: T1 scalar / T2,T4 verifier only.
 * Fixed bindings and owning stream; no route readback or launch-time allocation.
 * Sticky I32[1] error_flags OR1 for invalid IDs/duplicates/nonfinite or negative
 * route weights. Caller clears at request boundaries and checks before commit. */
typedef struct apxinf_moe_source_exact_graph_plan apxinf_moe_source_exact_graph_plan;
apxinf_status_t apxinf_moe_source_exact_graph_create(apxinf_runtime_t runtime,
    const apxinf_moe_edge_nvfp4_spec_t* spec, const apxinf_moe_edge_nvfp4_bindings_t* bindings,
    int32_t* error_flags, apxinf_moe_source_exact_graph_plan** output);
apxinf_status_t apxinf_moe_source_exact_graph_enqueue(apxinf_moe_source_exact_graph_plan* plan);
apxinf_status_t apxinf_moe_source_exact_graph_destroy(apxinf_moe_source_exact_graph_plan* plan);

// Ordinary grouped source-profile Prefill, actual expert rows1..128.
typedef struct apxinf_moe_source_grouped_graph_plan apxinf_moe_source_grouped_graph_plan;
apxinf_status_t apxinf_moe_source_grouped_graph_create(apxinf_runtime_t runtime,
    const apxinf_moe_edge_nvfp4_spec_t* spec, const apxinf_moe_edge_nvfp4_bindings_t* bindings,
    int32_t* error_flags, apxinf_moe_source_grouped_graph_plan** output);
apxinf_status_t apxinf_moe_source_grouped_graph_enqueue(apxinf_moe_source_grouped_graph_plan* plan);
apxinf_status_t apxinf_moe_source_grouped_graph_destroy(apxinf_moe_source_grouped_graph_plan* plan);

#ifdef __cplusplus
}
#endif
