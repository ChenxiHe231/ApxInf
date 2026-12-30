#pragma once
#include "gemm_types.h"
#ifdef __cplusplus
extern "C" {
#endif
#define APXINF_NGRAM_HASH_SPEC_VERSION 1u
typedef struct {
  uint32_t version, ngram_size, heads_per_ngram, token_vocab_size;
  int32_t eos_token_id;
  uint32_t reserved;
  int64_t tokens, table_rows;
} apxinf_ngram_hash_spec_t;
typedef struct {
  const int32_t* tokens;
  const int32_t* previous_context;
  const int64_t* multipliers;
  const int64_t* vocab_sizes;
  const int64_t* offsets;
  int32_t* indices;
  int32_t* context_after;
  int32_t* error_flags;
  apxinf_cuda_stream_t stream;
} apxinf_ngram_hash_bindings_t;
apxinf_status_t apxinf_ngram_hash_launch(apxinf_runtime_t runtime,
    const apxinf_ngram_hash_spec_t* spec, const apxinf_ngram_hash_bindings_t* bindings);
#ifdef __cplusplus
}
#endif
