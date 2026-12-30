// Copyright 2026 ApxInf contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
namespace apxinf::cuda_new::dense_moe {
template<class T> __device__ inline float value(T x);
template<> __device__ inline float value(__half x){return __half2float(x);}
template<> __device__ inline float value(__nv_bfloat16 x){return __bfloat162float(x);}
template<class T> __device__ inline T cast(float x);
template<> __device__ inline __half cast(float x){return __float2half_rn(x);}
template<> __device__ inline __nv_bfloat16 cast(float x){return __float2bfloat16_rn(x);}
struct Metadata {int32_t* shapes;int32_t* strides;int64_t* addresses;};
template<class T> __device__ inline void descriptor(Metadata m,int e,int rows,int offset,
    int n,int k,const T* a,const T* b,T* out){
  int s=e*4;m.shapes[s]=rows;m.shapes[s+1]=n;m.shapes[s+2]=k;m.shapes[s+3]=1;
  s=e*6;m.strides[s]=k;m.strides[s+1]=1;m.strides[s+2]=k;m.strides[s+3]=1;
  m.strides[s+4]=n;m.strides[s+5]=1;
  s=e*3;m.addresses[s]=reinterpret_cast<int64_t>(a+int64_t(offset)*k);
  m.addresses[s+1]=reinterpret_cast<int64_t>(b+int64_t(e)*n*k);
  m.addresses[s+2]=reinterpret_cast<int64_t>(out+int64_t(offset)*n);
}
// Exactly one CTA; each expert scans routes in their original order. Counts,
// offsets and inverse mappings are deterministic without atomic assignment.
template<class T> __global__ void setup(const int32_t* ids,const float* weights,
    int routes,int* sorted,int* inverse,Metadata fc1,Metadata fc2,T* gathered,
    const T* gate_up,const T* down,T* raw,T* activated,T* projected,int* flags){
  __shared__ int counts[256],offsets[257];
  const int expert=threadIdx.x;
  for(int i=expert;i<routes;i+=256){
    sorted[i]=0;inverse[i]=0;
    const int id=ids[i];bool invalid=id<0 || id>=256 || !isfinite(weights[i]) || weights[i]<0;
    for(int j=(i/8)*8;j<i;++j)invalid|=ids[j]==id;
    if(invalid)atomicOr(flags,1);
  }
  int count=0;for(int r=0;r<routes;++r)count+=ids[r]==expert;counts[expert]=count;
  __syncthreads();
  if(!expert){offsets[0]=0;for(int e=0;e<256;++e)offsets[e+1]=offsets[e]+counts[e];}
  __syncthreads();
  int cursor=offsets[expert];
  for(int r=0;r<routes;++r)if(ids[r]==expert){sorted[cursor]=r;inverse[r]=cursor;++cursor;}
  descriptor(fc1,expert,count,offsets[expert],1024,2048,gathered,gate_up,raw);
  descriptor(fc2,expert,count,offsets[expert],2048,512,activated,down,projected);
}
template<class T> __global__ void gather(const T* input,T* output,const int* sorted,int routes){
  const int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<int64_t(routes)*2048)output[i]=input[int64_t(sorted[i/2048]/8)*2048+i%2048];
}
template<class T> __global__ void activate(const T* raw,T* output,int routes){
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=routes*512)return;
  const int row=i/512,col=i%512;
  const float gate=value(raw[row*1024+col]),up=value(raw[row*1024+512+col]);
  const float silu=value(cast<T>(__fdiv_rn(gate,__fadd_rn(1.f,expf(-gate)))));
  output[i]=cast<T>(__fmul_rn(silu,up));
}
template<class T> __global__ void combine(const T* projected,const int* inverse,
    const int* ids,const float* weights,T* out,const int* flags,int tokens){
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=tokens*2048)return;
  if(*flags){out[i]=cast<T>(0.f);return;}
  const int token=i/2048,col=i%2048;
  float result=0;int previous=-1;
  // The original source loops over ascending expert IDs and index_adds into
  // the profile tensor. Both the weighted value and every sum round to T.
  for(int n=0;n<8;++n){
    int chosen=256,slot=0;
    for(int j=0;j<8;++j){const int e=ids[token*8+j];if(e>previous && e<chosen){chosen=e;slot=j;}}
    previous=chosen;const int route=token*8+slot;
    const float weighted=value(cast<T>(__fmul_rn(value(projected[inverse[route]*2048+col]),weights[route])));
    result=value(cast<T>(__fadd_rn(result,weighted)));
  }
  out[i]=cast<T>(result);
}
}
