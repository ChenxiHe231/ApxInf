#include "../../framework/runtime_internal.h"
#include "../../kernels/block_indexer/prepare.cuh"

extern "C" apxinf_status_t apxinf_block_indexer_prepare(apxinf_runtime_t runtime,
    const apxinf_block_indexer_spec_t* spec, const apxinf_block_indexer_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    auto require = [](bool ok) { if (!ok) throw apxinf::framework::Failure(
        APXINF_STATUS_INVALID_ARGUMENT, "invalid block indexer prepare contract"); };
    require(runtime && spec && bindings);
    const auto& s = *spec; const auto& b = *bindings;
    require(s.version == APXINF_BLOCK_INDEXER_SPEC_VERSION);
    require(s.dtype == APXINF_DTYPE_F16 || s.dtype == APXINF_DTYPE_BF16);
    require(s.tokens > 0 && s.tokens <= 32768 && s.capacity >= s.tokens && s.capacity <= 1048576);
    require(b.projection && b.q_gamma && b.k_gamma && b.cos_sin && b.position
        && b.query && b.raw_cache && b.compressed_cache && b.error_flags);
    auto status = s.dtype == APXINF_DTYPE_F16
        ? apxinf::cuda_new::block_indexer::launch<__half>(s,b)
        : apxinf::cuda_new::block_indexer::launch<__nv_bfloat16>(s,b);
    apxinf::framework::check_cuda(status);
  });
}
