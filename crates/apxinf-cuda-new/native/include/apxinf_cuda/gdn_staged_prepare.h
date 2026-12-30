#pragma once
#include "gemm_types.h"
#ifdef __cplusplus
extern "C" {
#endif
#define APXINF_GDN_STAGED_PREPARE_VERSION 1u
typedef struct {
  uint32_t version,dtype;
  int64_t tokens;
} apxinf_gdn_staged_prepare_spec_t;
typedef struct {
  const void* qkv;             /* T[tokens,8192]: Q2048,K2048,V4096 */
  const void* conv_weight;     /* T[8192,4], oldest to newest */
  const void* history;         /* T[4,8192], chronological, read-only */
  const void* a;               /* T[tokens,32] */
  const void* b;               /* T[tokens,32] */
  const void* a_log;           /* T[32] */
  const void* dt_bias;         /* T[32] */
  float* query;               /* F32[tokens,16,128], L2 normalized, unscaled */
  float* key;                 /* F32[tokens,16,128], L2 normalized */
  void* value;                /* T[tokens,32,128] */
  float* gate_log;            /* F32[tokens,32] */
  float* beta;                /* F32[tokens,32], sigmoid rounded through T */
  void* proposed_history;     /* T[4,8192], explicit proposal, no publication */
  apxinf_cuda_stream_t stream;
} apxinf_gdn_staged_prepare_bindings_t;
apxinf_status_t apxinf_gdn_staged_prepare(apxinf_runtime_t runtime,
    const apxinf_gdn_staged_prepare_spec_t* spec,
    const apxinf_gdn_staged_prepare_bindings_t* bindings);

/* Same source profile boundaries, using the source vectorized FP32 Q/K sum.
 * The original entry keeps its arithmetic unchanged. */
apxinf_status_t apxinf_gdn_staged_prepare_source_order(apxinf_runtime_t runtime,
    const apxinf_gdn_staged_prepare_spec_t* spec,
    const apxinf_gdn_staged_prepare_bindings_t* bindings);

/* Extends readonly-source verification to separate normalized FP32 Q/K.
 * Spec version1 uses dtype for V/output and tokens in [1,8]. Geometry is
 * K16/V32/D128. State/checkpoints are FP32, all arrays contiguous. */
typedef struct {
  const float* source;        /* [32,128,128], read-only committed state */
  const float* query;         /* [tokens,16,128], normalized, unscaled */
  const float* key;           /* [tokens,16,128], normalized */
  const void* value;          /* T[tokens,32,128] */
  const float* gate_log;      /* [tokens,32] */
  const float* beta;          /* [tokens,32] */
  float* state;               /* [32,128,128], final proposed state */
  void* output;              /* T[tokens,32,128] */
  float* checkpoints;         /* [tokens,32,128,128], last slot untouched */
  apxinf_cuda_stream_t stream;
} apxinf_gdn_recurrent_verify_bindings_t;
apxinf_status_t apxinf_gdn_recurrent_verify_f32_qk(apxinf_runtime_t runtime,
    const apxinf_gdn_staged_prepare_spec_t* spec,
    const apxinf_gdn_recurrent_verify_bindings_t* bindings);
/* Source-order FP32 recurrence, same layouts and disjoint/readonly contracts.
 * Null checkpoints: final-state-only scan, tokens1..32768. Non-null checkpoints:
 * tokens1..8, first T-1 prefixes written, final slot intentionally untouched. */
apxinf_status_t apxinf_gdn_recurrent_scan_f32_qk(apxinf_runtime_t runtime,
    const apxinf_gdn_staged_prepare_spec_t* spec,
    const apxinf_gdn_recurrent_verify_bindings_t* bindings);

#ifdef __cplusplus
}
#endif
