#pragma once
#include "../../include/apxinf_cuda/paged_qkv.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace apxinf::cuda_new::paged_qkv {
template<class T> __device__ float value(T x);
template<> __device__ float value(__half x) { return __half2float(x); }
template<> __device__ float value(__nv_bfloat16 x) { return __bfloat162float(x); }
template<class T> __device__ T cast(float x);
template<> __device__ __half cast(float x) { return __float2half_rn(x); }
template<> __device__ __nv_bfloat16 cast(float x) { return __float2bfloat16_rn(x); }
template<class T> __device__ float rounded(float x) { return value(cast<T>(x)); }
__device__ float sum(float x) {
  for (int delta=16; delta; delta>>=1) x += __shfl_down_sync(0xffffffffu,x,delta);
  return __shfl_sync(0xffffffffu,x,0);
}
template<class T> __device__ float rotate(const float* x,const float* table,int d) {
  if (d>=64) return x[d];
  int half=d&31;
  float c=rounded<T>(table[half]),s=rounded<T>(table[32+half]);
  float a=rounded<T>(__fmul_rn(x[d],c));
  float b=rounded<T>(__fmul_rn(d<32?-x[d+32]:x[d-32],s));
  return rounded<T>(__fadd_rn(a,b));
}

template<class T> __global__ void query_gate(const T* input,const T* gamma,
    const float* table,const int32_t* position,T* query,T* gate,int32_t* flags,
    int tokens,int capacity) {
  int token=blockIdx.x/16,head=blockIdx.x%16,lane=threadIdx.x;
  int past=position[0];
  int64_t end=static_cast<int64_t>(past)+tokens;
  int64_t output=(static_cast<int64_t>(token)*16+head)*256;
  if (past<0 || end>capacity) {
    if (!blockIdx.x && !lane) atomicOr(flags,2);
    for (int i=0;i<8;++i) { query[output+lane*8+i]=cast<T>(0); gate[output+lane*8+i]=cast<T>(0); }
    return;
  }
  int64_t start=(static_cast<int64_t>(token)*16+head)*512;
  float values[8];
  for (int i=0;i<8;++i) {
    int d=lane*4+i%4+(i/4)*128;values[i]=value(input[start+d]);
  }
  // Match the source FP32 mean reduction: each lane owns two contiguous
  // four-value fragments, 128 columns apart. Reuse those same values for
  // normalization so the compatibility path does not add another input read.
  float partial[4];
  #pragma unroll
  for(int j=0;j<4;++j)partial[j]=__fadd_rn(__fmul_rn(values[j],values[j]),__fmul_rn(values[j+4],values[j+4]));
  const float squares=__fadd_rn(__fadd_rn(__fadd_rn(partial[0],partial[1]),partial[2]),partial[3]);
  float inverse=rsqrtf(sum(squares)/256.0f+1e-6f);
  __shared__ float normalized[256];
  for (int i=0;i<8;++i) {
    int d=lane*4+i%4+(i/4)*128;
    normalized[d]=rounded<T>(__fmul_rn(__fmul_rn(values[i],inverse),__fadd_rn(1.0f,value(gamma[d]))));
    gate[output+d]=input[start+256+d];
  }
  __syncwarp();
  const float* rope=table+(static_cast<int64_t>(past)+token)*64;
  for(int i=0;i<8;++i) {int d=lane*4+i%4+(i/4)*128;query[output+d]=cast<T>(rotate<T>(normalized,rope,d));}
}

template<class T> __global__ void key_value(const T* key,const T* v,const T* gamma,
    const float* table,const int32_t* position,const int32_t* pages,T* pool,
    int32_t* flags,int tokens,int capacity,int flat_pages,int width) {
  int token=blockIdx.x/2,head=blockIdx.x%2,lane=threadIdx.x;
  int past=position[0];
  if (past<0 || static_cast<int64_t>(past)+tokens>capacity) return;
  int absolute=past+token,logical=absolute/128,offset=absolute%128;
  int logical_pages=(capacity+127)/128;
  int kp=pages[logical],vp=pages[logical_pages+logical];
  // Both page IDs must be valid before either plane is written. Keeping
  // their domains disjoint prevents same-token K/V overwrite.
  if (kp<0 || kp>=flat_pages/2 || vp<flat_pages/2 || vp>=flat_pages) {
    if (!lane) atomicOr(flags,8);
    return;
  }
  int64_t input=(static_cast<int64_t>(token)*2+head)*256;
  // The K and Q projections use the same 256-channel source RMSNorm.
  // Pair the two four-value fragments before the horizontal warp reduction.
  float values[8];
  for (int i = 0; i < 8; ++i) {
    const int d = lane * 4 + i % 4 + (i / 4) * 128;
    values[i] = value(key[input + d]);
  }
  float partial[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    partial[i] = __fadd_rn(__fmul_rn(values[i], values[i]),
                         __fmul_rn(values[i + 4], values[i + 4]));
  }
  const float squares = __fadd_rn(__fadd_rn(__fadd_rn(partial[0], partial[1]), partial[2]), partial[3]);
  const float inverse = rsqrtf(sum(squares) / 256.0f + 1e-6f);
  __shared__ float normalized[256];
  for (int i = 0; i < 8; ++i) {
    const int d = lane * 4 + i % 4 + (i / 4) * 128;
    const float gamma_scale = __fadd_rn(1.0f, value(gamma[d]));
    normalized[d] = rounded<T>(__fmul_rn(__fmul_rn(values[i], inverse), gamma_scale));
  }
  __syncwarp();
  const float* rope=table+static_cast<int64_t>(absolute)*64;
  int64_t ko=((static_cast<int64_t>(kp)*128+offset)*2+head)*width;
  int64_t vo=((static_cast<int64_t>(vp)*128+offset)*2+head)*width;
  for(int i=0;i<8;++i) {int d=lane*8+i;pool[ko+d]=cast<T>(rotate<T>(normalized,rope,d));pool[vo+d]=v[input+d];}
}

template<class T> cudaError_t launch(const apxinf_paged_gated_qkv_spec_t& s,
    const apxinf_paged_gated_qkv_bindings_t& b) {
  auto stream=reinterpret_cast<cudaStream_t>(b.stream);
  query_gate<T><<<s.tokens*16,32,0,stream>>>(static_cast<const T*>(b.query_gate),
      static_cast<const T*>(b.q_gamma),b.cos_sin,b.position,static_cast<T*>(b.query),
      static_cast<T*>(b.gate),b.error_flags,s.tokens,s.capacity);
  auto status=cudaGetLastError(); if(status!=cudaSuccess) return status;
  key_value<T><<<s.tokens*2,32,0,stream>>>(static_cast<const T*>(b.key),static_cast<const T*>(b.value),
      static_cast<const T*>(b.k_gamma),b.cos_sin,b.position,b.pages,static_cast<T*>(b.pool),
      b.error_flags,s.tokens,s.capacity,s.flat_pages,s.pool_width);
  return cudaGetLastError();
}
}
