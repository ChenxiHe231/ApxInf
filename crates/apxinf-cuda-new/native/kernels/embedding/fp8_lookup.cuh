#pragma once
#include "../../include/apxinf_cuda/gather_fp8.h"
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
namespace apxinf::cuda_new::fp8_embedding {
template<typename T> __device__ T cast_output(float value);
template<> __device__ __half cast_output(float value) { return __float2half_rn(value); }
template<> __device__ __nv_bfloat16 cast_output(float value) { return __float2bfloat16_rn(value); }
template<typename T>
__global__ void lookup_kernel(const uint8_t* table, const int32_t* ids, T* output,
                              int64_t rows, int64_t cols, int64_t table_rows, float scale) {
  for(int64_t i=static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
      i<rows*cols;i+=static_cast<int64_t>(blockDim.x)*gridDim.x) {
    int32_t row=ids[i/cols];float value=0;
    if(row>=0 && row<table_rows) {
      __nv_fp8_e4m3 encoded;encoded.__x=table[static_cast<int64_t>(row)*cols+i%cols];
      value=static_cast<float>(encoded)*scale;
    }
    output[i]=cast_output<T>(value);
  }
}
inline cudaError_t launch(const apxinf_fp8_embedding_spec_t& s,
                          const apxinf_fp8_embedding_bindings_t& b) {
  int64_t work=s.rows*s.cols;int64_t grid=(work+255)/256;int blocks=static_cast<int>(grid>4096?4096:grid);
  auto stream=reinterpret_cast<cudaStream_t>(b.stream);
  if(s.output_dtype==APXINF_DTYPE_F16)lookup_kernel<<<blocks,256,0,stream>>>(b.table,b.ids,static_cast<__half*>(b.output),s.rows,s.cols,s.table_rows,b.scale);
  else lookup_kernel<<<blocks,256,0,stream>>>(b.table,b.ids,static_cast<__nv_bfloat16*>(b.output),s.rows,s.cols,s.table_rows,b.scale);
  return cudaGetLastError();
}
}
