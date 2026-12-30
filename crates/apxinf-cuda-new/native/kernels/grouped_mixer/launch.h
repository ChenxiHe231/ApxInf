#pragma once
#include "../../include/apxinf_cuda/grouped_mixer.h"
#include <cuda_runtime_api.h>
namespace apxinf::cuda_new::grouped_mixer {
cudaError_t launch(const apxinf_grouped_mixer_spec_t& spec,
                   const apxinf_grouped_mixer_bindings_t& bindings);
}
