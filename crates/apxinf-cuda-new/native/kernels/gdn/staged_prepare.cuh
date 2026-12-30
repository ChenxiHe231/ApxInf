#pragma once
#include "../../include/apxinf_cuda/gdn_staged_prepare.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace apxinf::cuda_new::gdn_staged {
template<class T> __device__ inline float value(T);
template<> __device__ inline float value(__half x){return __half2float(x);}
template<> __device__ inline float value(__nv_bfloat16 x){return __bfloat162float(x);}
template<class T> __device__ inline T cast(float);
template<> __device__ inline __half cast(float x){return __float2half_rn(x);}
template<> __device__ inline __nv_bfloat16 cast(float x){return __float2bfloat16_rn(x);}
__device__ inline float sum(float x){
  for(int delta=16;delta;delta>>=1)x=__fadd_rn(x,__shfl_down_sync(0xffffffffu,x,delta));
  return __shfl_sync(0xffffffffu,x,0);
}

// One warp owns one 128-channel head and one token. Q/K normalization keeps
// its FP32 values; only the explicit convolution/SiLU source boundaries round.
template<class T, bool SourceOrder = false> __global__ void convolution(
    apxinf_gdn_staged_prepare_spec_t s,apxinf_gdn_staged_prepare_bindings_t b){
  const int token=blockIdx.x,head=blockIdx.y,lane=threadIdx.x;
  const auto* input=static_cast<const T*>(b.qkv);
  const auto* weight=static_cast<const T*>(b.conv_weight);
  const auto* history=static_cast<const T*>(b.history);
  float values[4],squares=0;
  for(int i=0;i<4;++i){
    const int channel=head*128+lane+i*32;
    float accumulated=0;
    for(int tap=0;tap<4;++tap){
      const int source=token-3+tap;
      const float x=value(source>=0?input[static_cast<int64_t>(source)*8192+channel]
          :history[(4+source)*8192+channel]);
      accumulated=__fadd_rn(accumulated,__fmul_rn(x,value(weight[channel*4+tap])));
    }
    // Original conv1d returns T before the activation is evaluated.
    const float rounded=value(cast<T>(accumulated));
    values[i]=value(cast<T>(rounded/(1.f+expf(-rounded))));
    squares=__fadd_rn(squares,__fmul_rn(values[i],values[i]));
  }
  if constexpr (SourceOrder) {
    if(head<32) {
      // ATen's vectorized inner128 FP32 sum owns four consecutive values
      // per lane. Preserve the convolution/SiLU profile boundaries above.
      squares=0;
      for(int j=0;j<4;++j) {
        const int source_lane=(lane%8)*4+j;
        const float a=__shfl_sync(0xffffffffu,values[0],source_lane);
        const float b=__shfl_sync(0xffffffffu,values[1],source_lane);
        const float c=__shfl_sync(0xffffffffu,values[2],source_lane);
        const float d=__shfl_sync(0xffffffffu,values[3],source_lane);
        const float selected=lane<8?a:lane<16?b:lane<24?c:d;
        squares=__fadd_rn(squares,__fmul_rn(selected,selected));
      }
    }
  }
  const float inverse=head<32?rsqrtf(__fadd_rn(sum(squares),1e-6f)):0;
  for(int i=0;i<4;++i){
    const int d=lane+i*32;
    if(head<16)b.query[(static_cast<int64_t>(token)*16+head)*128+d]=__fmul_rn(values[i],inverse);
    else if(head<32)b.key[(static_cast<int64_t>(token)*16+head-16)*128+d]=__fmul_rn(values[i],inverse);
    else static_cast<T*>(b.value)[(static_cast<int64_t>(token)*32+head-32)*128+d]=cast<T>(values[i]);
    if(token==s.tokens-1){
      const int channel=head*128+d;
      for(int row=0;row<4;++row){
        const int source=s.tokens-4+row;
        static_cast<T*>(b.proposed_history)[row*8192+channel]=source>=0
            ?input[static_cast<int64_t>(source)*8192+channel]:history[(4+source)*8192+channel];
      }
    }
  }
}
template<class T> __global__ void gates(
    apxinf_gdn_staged_prepare_spec_t s,apxinf_gdn_staged_prepare_bindings_t b){
  const int index=blockIdx.x*blockDim.x+threadIdx.x;
  if(index>=s.tokens*32)return;
  const int head=index%32;
  const float shifted=__fadd_rn(value(static_cast<const T*>(b.a)[index]),
      value(static_cast<const T*>(b.dt_bias)[head]));
  const float softplus=shifted>20.f?shifted:log1pf(expf(shifted));
  b.gate_log[index]=__fmul_rn(-expf(value(static_cast<const T*>(b.a_log)[head])),softplus);
  const float raw=value(static_cast<const T*>(b.b)[index]);
  b.beta[index]=value(cast<T>(1.f/(1.f+expf(-raw))));
}
template<class T, bool SourceOrder = false> cudaError_t launch(const apxinf_gdn_staged_prepare_spec_t& s,
    const apxinf_gdn_staged_prepare_bindings_t& b){
  const auto stream=reinterpret_cast<cudaStream_t>(b.stream);
  convolution<T,SourceOrder><<<dim3(s.tokens,64),32,0,stream>>>(s,b);
  auto status=cudaGetLastError();if(status!=cudaSuccess)return status;
  gates<T><<<(s.tokens*32+255)/256,256,0,stream>>>(s,b);
  return cudaGetLastError();
}
}
