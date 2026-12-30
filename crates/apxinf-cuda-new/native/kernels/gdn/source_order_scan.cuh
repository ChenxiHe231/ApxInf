#pragma once
#include "staged_prepare.cuh"
namespace apxinf::cuda_new::gdn_staged {
// Source-compatible FP32 reduction for K16/V32/D128, retaining the declared
// BF16/F16 V/output boundaries. Committed state is read-only; each launch
// proposes the final state without an initial state copy or per-token launch.
// The pinned ATen FP32 non-inner128 sum uses four strided accumulators and
// a four-way Y reduction. Matching it matters near a profile rounding boundary.
// ATen Reduce.cuh: output-vectorized float32 sum with blockY=4, vt0=4.
// A subgroup owns one value column; each lane holds K indices y+4*i.
__device__ inline float source_order_sum_y4(float a0,float a1,float a2,float a3) {
  float value=__fadd_rn(__fadd_rn(__fadd_rn(a0,a1),a2),a3);
  value=__fadd_rn(value,__shfl_xor_sync(0xffffffffu,value,2,4));
  value=__fadd_rn(value,__shfl_xor_sync(0xffffffffu,value,1,4));
  return __shfl_sync(0xffffffffu,value,0,4);
}

template<class T, bool Checkpoints = false>
__global__ void source_order_scan(const float* q,const float* k,const T* v,
    const float* g,const float* beta,const float* source,float* state,T* output,
    int tokens, float* checkpoints = nullptr) {
  // Stage 32 rows of state through padded shared memory so global accesses are
  // coalesced float4 (128B) transactions; arithmetic order is unchanged.
  __shared__ __align__(16) float sh[32][132];
  const int block_row=blockIdx.x*32;
  const int tid=threadIdx.x;
  for(int idx=tid;idx<1024;idx+=blockDim.x) {
    const int r=idx>>5,c4=(idx&31)*4;
    *reinterpret_cast<float4*>(&sh[r][c4])=
        *reinterpret_cast<const float4*>(source+(int64_t)(block_row+r)*128+c4);
  }
  __syncthreads();
  const int row_local=tid/4;
  const int row=block_row+row_local;
  const int y=tid%4;
  const int head=row/128,key_head=head/2;
  float current[32];
  #pragma unroll
  for(int i=0;i<32;++i)current[i]=sh[row_local][y+4*i];
  constexpr float scale=0.08838834764831844055f;
  for(int token=0;token<tokens;++token) {
    float keys[32];const float alpha=expf(g[token*32+head]);
    float a0=0,a1=0,a2=0,a3=0;
    #pragma unroll
    for(int i=0;i<32;++i) {
      keys[i]=k[token*2048+key_head*128+y+4*i];
      current[i]=__fmul_rn(current[i],alpha);
      const float product=__fmul_rn(current[i],keys[i]);
      if(i%4==0)a0=__fadd_rn(a0,product);
      else if(i%4==1)a1=__fadd_rn(a1,product);
      else if(i%4==2)a2=__fadd_rn(a2,product);
      else a3=__fadd_rn(a3,product);
    }
    const float prediction=source_order_sum_y4(a0,a1,a2,a3);
    const float delta=__fmul_rn(__fsub_rn(value(v[token*4096+row]),prediction),beta[token*32+head]);
    a0=0;a1=0;a2=0;a3=0;
    #pragma unroll
    for(int i=0;i<32;++i) {
      current[i]=__fadd_rn(current[i],__fmul_rn(keys[i],delta));
      const float query=__fmul_rn(q[token*2048+key_head*128+y+4*i],scale);
      const float product=__fmul_rn(current[i],query);
      if(i%4==0)a0=__fadd_rn(a0,product);
      else if(i%4==1)a1=__fadd_rn(a1,product);
      else if(i%4==2)a2=__fadd_rn(a2,product);
      else a3=__fadd_rn(a3,product);
    }
    const float result=source_order_sum_y4(a0,a1,a2,a3);
    if(!y)output[token*4096+row]=cast<T>(result);
    if constexpr (Checkpoints) {
      // The last checkpoint is deliberately untouched; final state has its own proposal.
      if(token+1<tokens) {
        #pragma unroll
        for(int i=0;i<32;++i)
          checkpoints[static_cast<int64_t>(token)*32*128*128+row*128+y+4*i]=current[i];
      }
    }
  }
  #pragma unroll
  for(int i=0;i<32;++i)sh[row_local][y+4*i]=current[i];
  __syncthreads();
  for(int idx=tid;idx<1024;idx+=blockDim.x) {
    const int r=idx>>5,c4=(idx&31)*4;
    *reinterpret_cast<float4*>(state+(int64_t)(block_row+r)*128+c4)=
        *reinterpret_cast<const float4*>(&sh[r][c4]);
  }
}


} // namespace apxinf::cuda_new::gdn_staged
