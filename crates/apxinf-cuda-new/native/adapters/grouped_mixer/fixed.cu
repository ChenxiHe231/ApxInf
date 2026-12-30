// Single fixed implementation: no recipes, allocation or selection at enqueue.
#include "../../framework/runtime_internal.h"
#include "../../kernels/grouped_mixer/kernels.cuh"
#include <cmath>
#include <climits>
#include <algorithm>
namespace apxinf::cuda_new::grouped_mixer {
cudaError_t launch(const apxinf_grouped_mixer_spec_t& s,
                   const apxinf_grouped_mixer_bindings_t& b) {
  return s.dtype == APXINF_DTYPE_F16 ? launch_typed<__half>(s, b) : launch_typed<__nv_bfloat16>(s, b);
}
}
extern "C" apxinf_status_t apxinf_grouped_mixer_launch(
    apxinf_runtime_t runtime, const apxinf_grouped_mixer_spec_t* spec,
    const apxinf_grouped_mixer_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    auto require = [](bool ok) { if (!ok) throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid grouped mixer contract"); };
    require(runtime && spec && bindings);
    const auto& s = *spec; const auto& b = *bindings;
    require(s.version == APXINF_GROUPED_MIXER_SPEC_VERSION && s.operation <= 10);
    require(s.dtype == APXINF_DTYPE_F16 || s.dtype == APXINF_DTYPE_BF16);
    require(s.tokens > 0 && s.tokens <= INT_MAX && s.groups > 0 && s.groups <= 32 && s.cols > 0 && s.cols <= INT_MAX);
    require(s.tokens <= INT_MAX / s.groups && s.cols <= INT_MAX / s.groups);
    require(b.input && b.output);
    if (s.operation == 0 || s.operation == 6) require(b.weight && std::isfinite(b.epsilon) && b.epsilon > 0);
    if (s.operation == 6 || s.operation == 10 || (s.operation == 5 && s.reserved != 0)) {
      require(s.cols == 2048);
      require(s.reserved == 0 || s.reserved == 32 || s.reserved == 64 ||
          s.reserved == 128 || s.reserved == 256 || s.reserved == 512);
    } else {
      require(s.reserved == 0);
    }
    if (s.operation == 2 || s.operation == 4 || s.operation == 5 ||
        s.operation == 7 || s.operation == 8 || s.operation == 9 ||
        s.operation == 10) require(b.auxiliary);
    if (s.operation == 4 || s.operation == 5 || s.operation == 7 || s.operation == 8 ||
        s.operation == 10) require(b.weight);
    if (s.operation == 10)
      require(b.next_gamma && b.normalized_next && std::isfinite(b.epsilon) && b.epsilon > 0);
    if (s.operation == 5) require(std::isfinite(b.epsilon) && b.epsilon > 0);
    apxinf::framework::check_cuda(apxinf::cuda_new::grouped_mixer::launch(s, b));
  });
}
