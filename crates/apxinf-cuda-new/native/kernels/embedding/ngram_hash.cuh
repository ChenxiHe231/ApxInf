#pragma once
#include "../../include/apxinf_cuda/ngram_hash.h"
#include <cuda_runtime.h>
namespace apxinf::cuda_new::ngram_hash {
__device__ int32_t token_at(const apxinf_ngram_hash_spec_t& s,
                           const apxinf_ngram_hash_bindings_t& b, int64_t position) {
  const int32_t id = position < 0 ? b.previous_context[s.ngram_size - 1 + position] : b.tokens[position];
  if (id < 0 || static_cast<uint32_t>(id) >= s.token_vocab_size) {
    atomicOr(b.error_flags, 1); return s.eos_token_id;
  }
  return id;
}
__global__ void hash_kernel(apxinf_ngram_hash_spec_t s, apxinf_ngram_hash_bindings_t b) {
  const int heads = (s.ngram_size - 1) * s.heads_per_ngram;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < s.tokens * heads; i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t token = i / heads;
    const int head = i % heads;
    const int order = 2 + head / s.heads_per_ngram;
    int64_t mixed = static_cast<int64_t>(token_at(s, b, token)) * b.multipliers[0];
    for (int shift = 1; shift < order; ++shift) {
      bool crossed_eos = false;
      for (int k = 1; k < shift; ++k)
        crossed_eos |= token_at(s, b, token - k) == s.eos_token_id;
      const int32_t id = crossed_eos ? s.eos_token_id : token_at(s, b, token - shift);
      // Prepared metadata proves every product is in [0, INT64_MAX].
      mixed ^= static_cast<int64_t>(id) * b.multipliers[shift];
    }
    b.indices[i] = static_cast<int32_t>(mixed % b.vocab_sizes[head] + b.offsets[head]);
    if (head == 0) {
      for (int j = 0; j < static_cast<int>(s.ngram_size) - 1; ++j)
        b.context_after[token * (s.ngram_size - 1) + j] = token_at(s, b, token - (s.ngram_size - 2) + j);
    }
  }
}
inline cudaError_t launch(const apxinf_ngram_hash_spec_t& s,
                          const apxinf_ngram_hash_bindings_t& b) {
  auto stream = reinterpret_cast<cudaStream_t>(b.stream);
  int64_t work = s.tokens * (s.ngram_size - 1) * s.heads_per_ngram;
  int blocks = static_cast<int>((work + 255) / 256); blocks = blocks > 4096 ? 4096 : blocks;
  hash_kernel<<<blocks,256,0,stream>>>(s,b);
  return cudaGetLastError();
}
}
