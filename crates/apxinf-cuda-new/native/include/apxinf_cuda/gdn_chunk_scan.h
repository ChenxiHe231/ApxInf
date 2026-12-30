// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gemm_types.h"
#ifdef __cplusplus
extern "C" {
#endif
#define APXINF_GDN_CHUNK_SCAN_VERSION 1u
typedef struct { uint32_t version,dtype; int64_t tokens; } apxinf_gdn_chunk64_spec_t;
typedef struct {
 const float* query; const float* key; const void* value;
 const float* gate_log; const float* beta; const float* source;
 float* state; void* output;
 void* workspace; uint64_t workspace_bytes;
 apxinf_cuda_stream_t stream;
} apxinf_gdn_chunk64_bindings_t;
typedef struct apxinf_gdn_chunk64_execution* apxinf_gdn_chunk64_execution_t;
apxinf_status_t apxinf_gdn_chunk64_workspace_bytes(const apxinf_gdn_chunk64_spec_t*,uint64_t*);
apxinf_status_t apxinf_gdn_chunk64_prepare(apxinf_runtime_t,const apxinf_gdn_chunk64_spec_t*,const apxinf_gdn_chunk64_bindings_t*,apxinf_gdn_chunk64_execution_t*);
apxinf_status_t apxinf_gdn_chunk64_enqueue(apxinf_gdn_chunk64_execution_t);
apxinf_status_t apxinf_gdn_chunk64_destroy(apxinf_gdn_chunk64_execution_t);
#ifdef __cplusplus
}
#endif
