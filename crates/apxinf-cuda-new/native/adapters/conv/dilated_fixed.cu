#include "../../framework/runtime_internal.h"
#include "../../kernels/conv/dilated_conv.cuh"
#include <climits>

extern "C" apxinf_status_t apxinf_dilated_conv_launch(apxinf_runtime_t runtime,
    const apxinf_dilated_conv_spec_t* spec, const apxinf_dilated_conv_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    auto require = [](bool ok) { if (!ok) throw apxinf::framework::Failure(
        APXINF_STATUS_INVALID_ARGUMENT, "invalid dilated convolution contract"); };
    require(runtime && spec && bindings);
    const auto& s = *spec; const auto& b = *bindings;
    require(s.version == APXINF_DILATED_CONV_SPEC_VERSION);
    require(s.dtype == APXINF_DTYPE_F16 || s.dtype == APXINF_DTYPE_BF16);
    require(s.tokens > 0 && s.tokens <= INT_MAX && s.channels > 0 && s.channels <= INT_MAX / 9);
    require(b.input && b.history && b.weight && b.output);
    cudaError_t status = s.dtype == APXINF_DTYPE_F16
        ? apxinf::cuda_new::dilated_conv::launch_typed<__half>(s, b)
        : apxinf::cuda_new::dilated_conv::launch_typed<__nv_bfloat16>(s, b);
    apxinf::framework::check_cuda(status);
  });
}
