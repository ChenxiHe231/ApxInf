#pragma once
#include "gemm_types.h"
#ifdef __cplusplus
extern "C" {
#endif
#define APXINF_BLOCK_INDEXER_SPEC_VERSION 1u
/* Fixed Q4/K1 D128, mean compression4, zero-centered RMS gamma, neox RoPE64.
 * Profile casts occur after mean, norm, cos/sin, each rotary product and sum.
 * Position is device I32[1]; invalid positions OR bit1 into sticky flags,
 * zero query output and do not write either cache. No implicit position commit. */
typedef struct {
  uint32_t version, dtype;
  int64_t tokens, capacity;
} apxinf_block_indexer_spec_t;
typedef struct {
  const void* projection;      /* T[tokens,640] */
  const void* q_gamma;         /* T[128], raw checkpoint gamma */
  const void* k_gamma;         /* T[128], raw checkpoint gamma */
  const float* cos_sin;        /* F32[capacity,64]: cos32, sin32 */
  const int32_t* position;     /* I32[1], committed prefix length */
  void* query;                 /* T[tokens,4,128] */
  void* raw_cache;             /* T[capacity,128] */
  void* compressed_cache;      /* T[ceil(capacity/4),128] */
  int32_t* error_flags;        /* I32[1], caller clears once per request */
  apxinf_cuda_stream_t stream;
} apxinf_block_indexer_bindings_t;
apxinf_status_t apxinf_block_indexer_prepare(apxinf_runtime_t runtime,
    const apxinf_block_indexer_spec_t* spec, const apxinf_block_indexer_bindings_t* bindings);
/* Bounded score/selection tile. Scores are sum_h relu(dot_f32(q_h,k))/sqrt(128).
 * Stable highest-512 block membership uses ascending block ID for cutoff ties.
 * Output is ascending physical token IDs, then the incomplete tail, then -1.
 * Invalid dynamic position: flags|=2, scores=-inf, indices=-1. Nonfinite visible
 * scores: flags|=4 and indices=-1 for that row. No position/state advance. */
typedef struct {
  uint32_t version, dtype;
  int64_t rows, capacity, row_offset;
  /* Highest block group scored by apxinf_block_indexer_select; groups at or
   * beyond this are never read because visible <= group_limit. */
  int64_t group_limit;
} apxinf_block_indexer_select_spec_t;
typedef struct {
  const void* query;             /* T[rows,4,128] */
  const void* compressed_cache;  /* T[ceil(capacity/4),128] */
  const int32_t* position;       /* I32[1], prefix before original query chunk */
  float* scores;                 /* F32[rows,ceil(capacity/4)] */
  int32_t* indices;              /* I32[rows,2051] */
  int32_t* error_flags;
  apxinf_cuda_stream_t stream;
} apxinf_block_indexer_select_bindings_t;
apxinf_status_t apxinf_block_indexer_select(apxinf_runtime_t runtime,
    const apxinf_block_indexer_select_spec_t* spec,
    const apxinf_block_indexer_select_bindings_t* bindings);
/* Rank FP32 source-order dots [rows,4,ceil((prefix+row_offset+rows)/4)].
 * All output storage follows select_bindings. The device position must match
 * the host prefix used to size the dot matrix. */
apxinf_status_t apxinf_block_indexer_rank_source(apxinf_runtime_t runtime,
    const apxinf_block_indexer_select_spec_t* spec,
    const apxinf_block_indexer_select_bindings_t* bindings,
    const float* dots, int64_t prefix);
#ifdef __cplusplus
}
#endif
