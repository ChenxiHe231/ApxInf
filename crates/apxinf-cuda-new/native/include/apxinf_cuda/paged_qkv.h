#pragma once
#include "gemm_types.h"
#ifdef __cplusplus
extern "C" {
#endif
#define APXINF_PAGED_GATED_QKV_VERSION 1u
/* Q16/KV2/D256, interleaved per-head Q256+gate256 projection. Raw RMS
 * gamma is zero-centered; normalization and each partial-RoPE64 product/sum
 * round to the BF16/F16 profile. Page width128, independent K/V planes. */
typedef struct {
  uint32_t version, dtype;
  int64_t tokens, capacity, flat_pages, pool_width;
} apxinf_paged_gated_qkv_spec_t;
typedef struct {
  const void* query_gate; /* T[tokens,16,512] */
  const void* key;        /* T[tokens,2,256] */
  const void* value;      /* T[tokens,2,256] */
  const void* q_gamma;    /* T[256] */
  const void* k_gamma;    /* T[256] */
  const float* cos_sin;   /* F32[capacity,64], cos32 then sin32 */
  const int32_t* position;/* I32[1], prefix before this phase */
  const int32_t* pages;   /* I32[2,ceil(capacity/128)], V IDs pre-offset */
  void* query;            /* T[tokens,16,256] */
  void* gate;             /* T[tokens,16,256], copied exactly */
  void* pool;             /* T[flat_pages,128,2,pool_width] */
  int32_t* error_flags;   /* sticky: invalid position bit1, invalid page bit3 */
  apxinf_cuda_stream_t stream;
} apxinf_paged_gated_qkv_bindings_t;
apxinf_status_t apxinf_paged_gated_qkv_prepare(apxinf_runtime_t runtime,
    const apxinf_paged_gated_qkv_spec_t* spec,
    const apxinf_paged_gated_qkv_bindings_t* bindings);
#ifdef __cplusplus
}
#endif
