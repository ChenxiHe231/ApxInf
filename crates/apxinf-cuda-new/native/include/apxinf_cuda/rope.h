#pragma once

#include "rope_types.h"

#ifdef __cplusplus
extern "C" {
#endif

apxinf_status_t apxinf_rope_partial(
    void* data, const void* positions, int64_t tokens, int64_t heads,
    int64_t head_dim, int64_t rotary_dim, float theta,
    apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_rope_launch(
    apxinf_runtime_t runtime, const apxinf_rope_spec_t* spec,
    const apxinf_rope_bindings_t* bindings);

// Reads 32 host frequencies; produces device [rows,64], cosine then sine.
apxinf_status_t apxinf_rope_text_table_f32(
    const float* inverse_frequency, float* table, int32_t rows, apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_rope_rms_precomputed_launch(apxinf_runtime_t runtime,
    const apxinf_rms_precomputed_rope_spec_t* spec,
    const apxinf_rms_precomputed_rope_bindings_t* bindings);
#ifdef __cplusplus
}
#endif
