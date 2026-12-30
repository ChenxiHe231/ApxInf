#pragma once
#include "gemm_types.h"
#ifdef __cplusplus
extern "C" {
#endif
#define APXINF_PAGED_SPARSE_ATTENTION_VERSION 1u
typedef struct apxinf_paged_sparse_attention_execution* apxinf_paged_sparse_attention_execution_t;
typedef struct {
  uint32_t version, dtype;
  int64_t rows, capacity, flat_pages, pool_width, row_offset;
  float scale;
  // 0 selects the AOT path. 1 selects staged attention and requires
  // rows * 16 * 2051 * 4 bytes at partial_output. 2 selects source-order
  // BF16/FP16 prefill, appending rows * (1025 + 2051) * 2 bytes there.
  // 3: complete source-oriented query profile;4: per-row scalar verifier.
  // Both append rows*head_classes*(1025+2051)*2 bytes. classes is the
  // vector alignment period(4 BF16/8 F16 dividedby gcdwithqueryrows)
  // for3, and4/8 for4. Mode4 admits atmost8rows.
  uint32_t reserved;
} apxinf_paged_sparse_attention_spec_t;
typedef struct {
  const void* query;       /* T[rows,16,256] */
  const void* pool;        /* T[flat_pages,128,2,pool_width] */
  const int32_t* pages;    /* I32[2,ceil(capacity/128)], independent planes */
  const int32_t* indices;  /* I32[rows,2051], packed ascending physical IDs */
  const int32_t* position; /* I32[1], prefix before original append */
  void* output;            /* T[rows,16,256] */
  int32_t* checked_indices;/* I32[rows,2051], private prepared scratch */
  int32_t* lengths;        /* I32[8]: query count at0, context at4 (16-byte aligned) */
  float* partial_output;  /* F32[16,16,256] */
  float* partial_stats;   /* F32[16,2,16] */
  int32_t* counters;      /* I32[2], reset each enqueue */
  int32_t* error_flags;   /* sticky invalid position bit1, index/page bit3 */
  apxinf_cuda_stream_t stream;
} apxinf_paged_sparse_attention_bindings_t;
apxinf_status_t apxinf_paged_sparse_attention_prepare(apxinf_runtime_t runtime,
    const apxinf_paged_sparse_attention_spec_t* spec,
    const apxinf_paged_sparse_attention_bindings_t* bindings,
    apxinf_paged_sparse_attention_execution_t* out);
apxinf_status_t apxinf_paged_sparse_attention_enqueue(apxinf_paged_sparse_attention_execution_t execution);
apxinf_status_t apxinf_paged_sparse_attention_destroy(apxinf_paged_sparse_attention_execution_t execution);
#ifdef __cplusplus
}
#endif
