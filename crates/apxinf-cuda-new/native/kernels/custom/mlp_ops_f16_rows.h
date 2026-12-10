// Copyright 2026 ApxInf contributors.
#pragma once
#include <cuda_runtime_api.h>
namespace apxinf::cuda_new::mlp_ops_f16 {
// Fixed small-row specialization of the scalar FP8 projection contract.
int fp8_gemv_rows(const void*,const void*,void*,int,int,int,float,cudaStream_t);
}
