#include "../../framework/runtime_internal.h"
#include "../../kernels/paged_qkv/prepare.cuh"

extern "C" apxinf_status_t apxinf_paged_gated_qkv_prepare(apxinf_runtime_t runtime,
    const apxinf_paged_gated_qkv_spec_t* spec,const apxinf_paged_gated_qkv_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    auto require=[](bool ok) {if(!ok) throw apxinf::framework::Failure(
        APXINF_STATUS_INVALID_ARGUMENT,"invalid paged gated QKV contract");};
    require(runtime && spec && bindings);
    const auto& s=*spec;const auto& b=*bindings;
    require(s.version==APXINF_PAGED_GATED_QKV_VERSION);
    require(s.dtype==APXINF_DTYPE_BF16 || s.dtype==APXINF_DTYPE_F16);
    require(s.tokens>0 && s.tokens<=32768 && s.capacity>=s.tokens && s.capacity<=1048576);
    require(s.flat_pages>0 && s.flat_pages%2==0 && s.flat_pages>=2*((s.capacity+127)/128)
        && s.flat_pages<=32768 && s.pool_width>=256 && s.pool_width<=4096 && s.pool_width%8==0);
    require(b.query_gate && b.key && b.value && b.q_gamma && b.k_gamma && b.cos_sin
        && b.position && b.pages && b.query && b.gate && b.pool && b.error_flags);
    auto result=s.dtype==APXINF_DTYPE_F16
        ? apxinf::cuda_new::paged_qkv::launch<__half>(s,b)
        : apxinf::cuda_new::paged_qkv::launch<__nv_bfloat16>(s,b);
    apxinf::framework::check_cuda(result);
  });
}
