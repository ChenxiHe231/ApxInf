#pragma once
#include "gemm_types.h"
#ifdef __cplusplus
extern "C" {
#endif
#define APXINF_FP8_EMBEDDING_SPEC_VERSION 1u
typedef struct {
  uint32_t version, output_dtype;
  int64_t rows, cols, table_rows;
} apxinf_fp8_embedding_spec_t;
typedef struct {
  const uint8_t* table;
  const int32_t* ids;
  void* output;
  apxinf_cuda_stream_t stream;
  float scale;
} apxinf_fp8_embedding_bindings_t;
apxinf_status_t apxinf_fp8_embedding_launch(apxinf_runtime_t runtime,
    const apxinf_fp8_embedding_spec_t* spec, const apxinf_fp8_embedding_bindings_t* bindings);
#ifdef __cplusplus
}
#endif
