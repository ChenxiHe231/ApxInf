#pragma once
#include "staged_prepare.cuh"
namespace apxinf::cuda_new::gdn_staged {
// A complete FP32 state row remains in registers. Q/K are normalized FP32;
// V and O retain the declared profile, with no conversion through BF16.
template<class T> __device__ inline void recurrent_fp32_qk_row(float4& current,
    const float* q,const float* k,const T* v,const float* gate_log,
    const float* beta,T* output,int row,int lane){
  const int head=row/128,key_head=head/2;
  const int d=lane*4;
  const float alpha=expf(gate_log[head]);
  const float key[4]={k[key_head*128+d],k[key_head*128+d+1],
      k[key_head*128+d+2],k[key_head*128+d+3]};
  current.x=__fmul_rn(current.x,alpha);current.y=__fmul_rn(current.y,alpha);
  current.z=__fmul_rn(current.z,alpha);current.w=__fmul_rn(current.w,alpha);
  float prediction=__fmul_rn(current.x,key[0]);
  prediction=__fadd_rn(prediction,__fmul_rn(current.y,key[1]));
  prediction=__fadd_rn(prediction,__fmul_rn(current.z,key[2]));
  prediction=__fadd_rn(prediction,__fmul_rn(current.w,key[3]));
  prediction=sum(prediction);
  const float delta=__fmul_rn(__fsub_rn(value(v[row]),prediction),beta[head]);
  current.x=__fadd_rn(current.x,__fmul_rn(delta,key[0]));
  current.y=__fadd_rn(current.y,__fmul_rn(delta,key[1]));
  current.z=__fadd_rn(current.z,__fmul_rn(delta,key[2]));
  current.w=__fadd_rn(current.w,__fmul_rn(delta,key[3]));
  // Scale each Q element before multiplication, matching original FP32 math.
  constexpr float scale=0.08838834764831844055f;
  float result=__fmul_rn(current.x,__fmul_rn(q[key_head*128+d],scale));
  result=__fadd_rn(result,__fmul_rn(current.y,__fmul_rn(q[key_head*128+d+1],scale)));
  result=__fadd_rn(result,__fmul_rn(current.z,__fmul_rn(q[key_head*128+d+2],scale)));
  result=__fadd_rn(result,__fmul_rn(current.w,__fmul_rn(q[key_head*128+d+3],scale)));
  result=sum(result);
  if(!lane)output[row]=cast<T>(result);
}

template<class T> __global__ void recurrent_fp32_qk(float* state,const float* q,
    const float* k,const T* v,const float* gate_log,const float* beta,T* output){
  const int lane=threadIdx.x%32,row=blockIdx.x*4+threadIdx.x/32;
  if(row>=32*128)return;
  auto* storage=reinterpret_cast<float4*>(state+static_cast<int64_t>(row)*128);
  float4 current=storage[lane];
  recurrent_fp32_qk_row(current,q,k,v,gate_log,beta,output,row,lane);
  storage[lane]=current;
}

// Same arithmetic as the canonical step. The committed source is never
// modified; the last checkpoint slot is intentionally left untouched.
template<class T> __global__ void verify_fp32_qk(
    apxinf_gdn_recurrent_verify_bindings_t b,int tokens){
  const int lane=threadIdx.x%32,row=blockIdx.x*4+threadIdx.x/32;
  if(row>=32*128)return;
  constexpr int64_t state_elements=32*128*128;
  const int64_t row_offset=static_cast<int64_t>(row)*128;
  float4 current=reinterpret_cast<const float4*>(b.source+row_offset)[lane];
  for(int token=0;token<tokens;++token){
    recurrent_fp32_qk_row(current,b.query+token*2048,b.key+token*2048,
        static_cast<const T*>(b.value)+token*4096,b.gate_log+token*32,
        b.beta+token*32,static_cast<T*>(b.output)+token*4096,row,lane);
    if(token+1<tokens)
      reinterpret_cast<float4*>(b.checkpoints+token*state_elements+row_offset)[lane]=current;
  }
  reinterpret_cast<float4*>(b.state+row_offset)[lane]=current;
}
}
