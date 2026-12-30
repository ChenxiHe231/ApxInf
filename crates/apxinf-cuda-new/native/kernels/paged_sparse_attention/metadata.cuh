#pragma once
#include "../../include/apxinf_cuda/paged_sparse_attention.h"
#include <cuda_runtime.h>

namespace apxinf::cuda_new::paged_sparse_attention {
// The AOT gather requires a packed valid-index prefix. Validate its actual
// dynamic contents and causal/page bounds before handing it to that kernel.
// This same pass prepares lengths and resets the split-K merge counters.
__global__ void metadata(apxinf_paged_sparse_attention_spec_t s,
    apxinf_paged_sparse_attention_bindings_t b) {
  const int row=blockIdx.x,tid=threadIdx.x;
  const int past=b.position[0];
  const int64_t end=static_cast<int64_t>(past)+s.row_offset+s.rows;
  const bool phase_valid=past>=0 && end<=s.capacity;
  if(!row && !tid) {
    b.lengths[0]=phase_valid?s.rows:0;
    b.lengths[4]=phase_valid?end:0;
    b.counters[0]=0;b.counters[1]=0;
    if(!phase_valid) atomicOr(b.error_flags,2);
  }
  __shared__ int invalid;
  if(!tid) invalid=phase_valid?0:1;
  __syncthreads();
  const int64_t context=static_cast<int64_t>(past)+s.row_offset+row+1;
  const int logical_pages=(s.capacity+127)/128;
  const int32_t* input=b.indices+static_cast<int64_t>(row)*2051;
  int32_t* output=b.checked_indices+static_cast<int64_t>(row)*2051;
  if(phase_valid) {
    for(int j=tid;j<2051;j+=blockDim.x) {
      const int index=input[j];
      bool bad=index < -1 || index>=context;
      if(index>=0) {
        // Reject holes, duplicates and decreasing IDs. Values are checked
        // before deriving a page address, so malformed indices cannot gather.
        bad=bad || (j>0 && (input[j-1]<0 || input[j-1]>=index));
        if(!bad) {
          const int page=index/128;
          const int k=b.pages[page],v=b.pages[logical_pages+page];
          bad=k<0 || k>=s.flat_pages/2 || v<s.flat_pages/2 || v>=s.flat_pages;
        }
      }
      if(bad) atomicExch(&invalid,1);
    }
  }
  __syncthreads();
  if(invalid && phase_valid && !tid) atomicOr(b.error_flags,8);
  for(int j=tid;j<2051;j+=blockDim.x) output[j]=invalid?-1:input[j];
}
inline cudaError_t prepare_metadata(const apxinf_paged_sparse_attention_spec_t& s,
    const apxinf_paged_sparse_attention_bindings_t& b) {
  metadata<<<s.rows,256,0,reinterpret_cast<cudaStream_t>(b.stream)>>>(s,b);
  return cudaGetLastError();
}
}
