#pragma once
#include "gemm_types.h"
#ifdef __cplusplus
extern "C" {
#endif
#define APXINF_DILATED_CONV_SPEC_VERSION 1u
/* Four-tap depthwise causal convolution, dilation 3, no bias, SiLU.
 * Input/output [tokens,channels], history [9,channels], weight [channels,4].
 * History and inputs are read-only. Convolution is rounded before SiLU. */
typedef struct {
  uint32_t version, dtype;
  int64_t tokens, channels;
} apxinf_dilated_conv_spec_t;
typedef struct {
  const void* input;
  const void* history;
  const void* weight;
  void* output;
  apxinf_cuda_stream_t stream;
} apxinf_dilated_conv_bindings_t;
apxinf_status_t apxinf_dilated_conv_launch(apxinf_runtime_t runtime,
    const apxinf_dilated_conv_spec_t* spec, const apxinf_dilated_conv_bindings_t* bindings);
#ifdef __cplusplus
}
#endif
