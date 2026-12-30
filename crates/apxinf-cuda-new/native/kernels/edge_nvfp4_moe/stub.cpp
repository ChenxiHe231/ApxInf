// SPDX-License-Identifier: Apache-2.0

#include "../../include/apxinf_cuda/moe.h"
#include "../../framework/runtime_internal.h"

using apxinf::framework::Failure;

namespace {
[[noreturn]] void unsupported() {
  throw Failure(
      APXINF_STATUS_UNSUPPORTED,
      "TensorRT-Edge-LLM NVFP4 MoE is available only in the aarch64 SM110 build");
}
}  // namespace

extern "C" apxinf_status_t apxinf_moe_edge_nvfp4_workspace_size(
    const apxinf_moe_edge_nvfp4_spec_t*, size_t*) {
  return apxinf::framework::abi_boundary([] { unsupported(); });
}

extern "C" apxinf_status_t apxinf_moe_edge_nvfp4_prepare_profile(
    apxinf_runtime_t,const apxinf_moe_edge_nvfp4_spec_t*,void*) {
  return apxinf::framework::abi_boundary([] {unsupported();});
}

extern "C" apxinf_status_t apxinf_moe_edge_nvfp4_prepare_source_activation(
    apxinf_runtime_t,const apxinf_moe_edge_nvfp4_spec_t*,void*) {
  return apxinf::framework::abi_boundary([] {unsupported();});
}
extern "C" apxinf_status_t apxinf_moe_edge_nvfp4_source_activation(
    apxinf_runtime_t,const apxinf_moe_edge_nvfp4_spec_t*,
    const apxinf_moe_edge_nvfp4_bindings_t*) {
  return apxinf::framework::abi_boundary([] {unsupported();});
}

extern "C" apxinf_status_t apxinf_moe_edge_nvfp4_source_profile(
    apxinf_runtime_t,const apxinf_moe_edge_nvfp4_spec_t*,
    const apxinf_moe_edge_nvfp4_bindings_t*) {
  return apxinf::framework::abi_boundary([] {unsupported();});
}

extern "C" apxinf_status_t apxinf_moe_edge_nvfp4(
    apxinf_runtime_t, const apxinf_moe_edge_nvfp4_spec_t*,
    const apxinf_moe_edge_nvfp4_bindings_t*) {
  return apxinf::framework::abi_boundary([] { unsupported(); });
}

extern "C" apxinf_status_t apxinf_moe_edge_nvfp4_concurrent(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings) {
  return apxinf_moe_edge_nvfp4(runtime, spec, bindings);
}

extern "C" apxinf_status_t apxinf_moe_source_exact_workspace_size(size_t*) {
  return apxinf::framework::abi_boundary([] { unsupported(); });
}

extern "C" apxinf_status_t apxinf_moe_source_exact(
    apxinf_runtime_t, const apxinf_moe_edge_nvfp4_spec_t*, const apxinf_moe_edge_nvfp4_bindings_t*) {
  return apxinf::framework::abi_boundary([] { unsupported(); });
}

extern "C" apxinf_status_t apxinf_moe_source_exact_verifier(
    apxinf_runtime_t, const apxinf_moe_edge_nvfp4_spec_t*, const apxinf_moe_edge_nvfp4_bindings_t*) {
  return apxinf::framework::abi_boundary([] { unsupported(); });
}

extern "C" apxinf_status_t apxinf_moe_source_exact_shared_write(
    apxinf_runtime_t, const apxinf_moe_edge_nvfp4_spec_t*,
    const apxinf_moe_edge_nvfp4_bindings_t*,
    const apxinf_moe_source_exact_shared_bindings_t*) {
  return apxinf::framework::abi_boundary([] { unsupported(); });
}

extern "C" apxinf_status_t apxinf_moe_source_exact_decode_experts(
    apxinf_runtime_t, const apxinf_moe_edge_nvfp4_spec_t*,
    const apxinf_moe_edge_nvfp4_bindings_t*) {
  return apxinf::framework::abi_boundary([] { unsupported(); });
}

extern "C" apxinf_status_t apxinf_moe_source_exact_decode_combine(
    apxinf_runtime_t, const apxinf_moe_edge_nvfp4_spec_t*,
    const apxinf_moe_edge_nvfp4_bindings_t*,
    const apxinf_moe_source_exact_shared_bindings_t*) {
  return apxinf::framework::abi_boundary([] { unsupported(); });
}

extern "C" apxinf_status_t apxinf_moe_source_exact_graph_create(apxinf_runtime_t,
    const apxinf_moe_edge_nvfp4_spec_t*, const apxinf_moe_edge_nvfp4_bindings_t*,
    int32_t*, apxinf_moe_source_exact_graph_plan**) { return APXINF_STATUS_UNSUPPORTED; }
extern "C" apxinf_status_t apxinf_moe_source_exact_graph_enqueue(apxinf_moe_source_exact_graph_plan*) {
    return APXINF_STATUS_UNSUPPORTED;
}
extern "C" apxinf_status_t apxinf_moe_source_exact_graph_destroy(apxinf_moe_source_exact_graph_plan*) {
    return APXINF_STATUS_UNSUPPORTED;
}

extern "C" apxinf_status_t apxinf_moe_source_grouped_graph_create(apxinf_runtime_t,
    const apxinf_moe_edge_nvfp4_spec_t*, const apxinf_moe_edge_nvfp4_bindings_t*,
    int32_t*, apxinf_moe_source_grouped_graph_plan**) { return APXINF_STATUS_UNSUPPORTED; }
extern "C" apxinf_status_t apxinf_moe_source_grouped_graph_enqueue(apxinf_moe_source_grouped_graph_plan*) {
    return APXINF_STATUS_UNSUPPORTED;
}
extern "C" apxinf_status_t apxinf_moe_source_grouped_graph_destroy(apxinf_moe_source_grouped_graph_plan*) {
    return APXINF_STATUS_UNSUPPORTED;
}
