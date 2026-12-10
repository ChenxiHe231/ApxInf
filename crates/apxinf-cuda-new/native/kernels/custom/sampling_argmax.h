// Copyright 2026 ApxInf contributors.
#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace apxinf::cuda_new::sampling {

int argmax_bf16(const void* logits, int32_t* index, int count,
                cudaStream_t stream);

int argmax_f16(const void*, int32_t*, int, const int32_t*, cudaStream_t);
}  // namespace apxinf::cuda_new::sampling
