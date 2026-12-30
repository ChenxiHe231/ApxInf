#include "../../framework/runtime_internal.h"
#include "../../kernels/embedding/fp8_lookup.cuh"
#include <cmath>
#include <climits>
extern "C" apxinf_status_t apxinf_fp8_embedding_launch(apxinf_runtime_t runtime,
    const apxinf_fp8_embedding_spec_t* spec, const apxinf_fp8_embedding_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    auto require=[](bool ok){if(!ok)throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,"invalid FP8 embedding contract");};
    require(runtime && spec && bindings);const auto&s=*spec;const auto&b=*bindings;
    require(s.version==APXINF_FP8_EMBEDDING_SPEC_VERSION && (s.output_dtype==APXINF_DTYPE_F16 || s.output_dtype==APXINF_DTYPE_BF16));
    require(s.rows>0 && s.rows<=INT_MAX && s.cols>0 && s.cols<=INT_MAX && s.table_rows>0 && s.table_rows<=INT_MAX);
    require(b.table && b.ids && b.output && std::isfinite(b.scale) && b.scale>0);
    apxinf::framework::check_cuda(apxinf::cuda_new::fp8_embedding::launch(s,b));
  });
}
