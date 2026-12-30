#pragma once
#include "runtime.h"
#include "gemm_types.h"
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define APXINF_MOE_DENSE_SPEC_VERSION 1u
typedef struct {
  uint32_t version,dtype,tokens,experts,top_k,hidden,intermediate;
} apxinf_moe_dense_spec_t;
typedef struct {
  const void* input;               /* T[tokens,H] */
  const int32_t* expert_ids;        /* [tokens,top_k] */
  const float* expert_weights;     /* [tokens,top_k], profile-rounded */
  const void* gate_up_weight;      /* T[E,2*I,H], gate then up */
  const void* down_weight;         /* T[E,H,I] */
  void* output;                    /* T[tokens,H] */
  int32_t* error_flags;            /* [1], sticky OR1 for invalid route/weight */
  void* workspace;
  size_t workspace_bytes;
  apxinf_cuda_stream_t stream;
} apxinf_moe_dense_bindings_t;
typedef struct apxinf_moe_dense_execution* apxinf_moe_dense_execution_t;
apxinf_status_t apxinf_moe_dense_workspace_size(const apxinf_moe_dense_spec_t*,size_t*);
apxinf_status_t apxinf_moe_dense_prepare(apxinf_runtime_t,const apxinf_moe_dense_spec_t*,
    const apxinf_moe_dense_bindings_t*,apxinf_moe_dense_execution_t*);
apxinf_status_t apxinf_moe_dense_enqueue(apxinf_moe_dense_execution_t);
apxinf_status_t apxinf_moe_dense_destroy(apxinf_moe_dense_execution_t);
#ifdef __cplusplus
}
#endif
