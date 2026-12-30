#pragma once
#include "gemm_types.h"
#ifdef __cplusplus
extern "C" {
#endif
#define APXINF_GROUPED_MIXER_SPEC_VERSION 1u
/* Operations: 0 group RMS(+1 gamma), 1 scaled SiLU, 2 sigmoid group
 * read/mean, 3 scaled sigmoid injection weights, 4 grouped residual write,
 * 5 signed-sqrt dot gate with shared value broadcast,
 * 6 ordered group RMS (cols2048, fixed four-accumulator/128-lane tree),
 * 10 op7 residual write plus ordered RMS norm of its output (cols2048,
 * reserved = next norm lanes, epsilon = next norm epsilon, next_gamma and
 * normalized_next bindings carry the following read's gamma and output).
 * All tensors share dtype F16/BF16, all output storage is caller-owned. */
typedef struct {
  uint32_t version, operation, dtype;
  // Operation 5 accepts the ordered reduction width for 2048-column rows.
  // Zero uses the fixed dot-gate reduction. Operation 6 uses 128 lanes at zero.
  uint32_t reserved;
  int64_t tokens, groups, cols;
} apxinf_grouped_mixer_spec_t;
typedef struct {
  const void* input;
  const void* auxiliary;
  const void* weight;
  void* output;
  apxinf_cuda_stream_t stream;
  float epsilon;
  const void* next_gamma;
  void* normalized_next;
} apxinf_grouped_mixer_bindings_t;
apxinf_status_t apxinf_grouped_mixer_launch(
    apxinf_runtime_t runtime, const apxinf_grouped_mixer_spec_t* spec,
    const apxinf_grouped_mixer_bindings_t* bindings);
#ifdef __cplusplus
}
#endif
