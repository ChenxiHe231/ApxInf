// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
namespace apxinf::cuda_new::gdn_chunk {
constexpr int C=64,D=128,H=32;
// Numerical topology follows pinned ATen ScanUtils.cuh inner scans and the
// original FP32 unit-triangular chunk transform. Vendor resources live in L1.
template<class T>__device__ float val(T);
template<>__device__ float val(__half x){return __half2float(x);}
template<>__device__ float val(__nv_bfloat16 x){return __bfloat162float(x);}
template<class T>__device__ T cast(float);
template<>__device__ __half cast(float x){return __float2half_rn(x);}
template<>__device__ __nv_bfloat16 cast(float x){return __float2bfloat16_rn(x);}
__global__ void prefix(const float*g,float*cum,int tokens,int chunks,int scan_x){
 int row=blockIdx.x,head=row/chunks,chunk=row%chunks,tid=threadIdx.x;__shared__ float b[1024];float carry=0;
 for(int start=0;start<C;start+=2*scan_x){
  if(tid<scan_x){int t0=chunk*C+start+tid,t1=t0+scan_x;b[tid]=t0<tokens?g[t0*H+head]:0;b[tid+scan_x]=t1<tokens?g[t1*H+head]:0;if(tid==0)b[0]=__fadd_rn(b[0],carry);}__syncthreads();
  for(int step=1;step<=scan_x;step*=2){if(tid<scan_x){int a=(tid/step)*(2*step)+step;int target=a+tid%step;b[target]=__fadd_rn(b[target],b[a-1]);}__syncthreads();}
  if(tid<scan_x){if(start+tid<C)cum[row*C+start+tid]=b[tid];if(start+tid+scan_x<C)cum[row*C+start+tid+scan_x]=b[tid+scan_x];}carry=b[2*scan_x-1];__syncthreads();
 }
}
template<class T>__global__ void unpack(const float*q,const float*k,const T*v,const float*beta,const float*cum,float*qq,float*kk,float*kb,float*vb,float*kc,float*qd,float*kt,int tokens,int chunks){
 int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x,n=int64_t(H)*chunks*C*D;if(i>=n)return;
 int d=i%D,row=i/D,within=row%C,chunk=(row/C)%chunks,head=row/(C*chunks),token=chunk*C+within;bool live=token<tokens;int kh=head/2;
 float key=live?k[(int64_t(token)*16+kh)*D+d]:0.f;float query=live?__fmul_rn(q[(int64_t(token)*16+kh)*D+d],0.08838834764831844055f):0.f;
 float b=live?beta[token*H+head]:0.f;float e=expf(cum[row]);qq[i]=query;kk[i]=key;kb[i]=__fmul_rn(key,b);vb[i]=__fmul_rn(live?val(v[(int64_t(token)*H+head)*D+d]):0.f,b);kc[i]=__fmul_rn(kb[i],e);qd[i]=__fmul_rn(query,e);kt[i]=__fmul_rn(key,expf(__fsub_rn(cum[(head*chunks+chunk)*C+C-1],cum[row])));
}
__global__ void pairwise(float*ut,float*at,const float*cum,int count){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;int matrix=i/(C*C),row=i/C%C,col=i%C;float e=row>=col?expf(__fsub_rn(cum[matrix*C+row],cum[matrix*C+col])):0.f;ut[i]=__fmul_rn(ut[i],e);at[i]=__fmul_rn(at[i],e);}
__global__ void state_layout(const float*src,float*dst){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<H*D*D){int head=i/(D*D),r=i/D%D,c=i%D;dst[i]=src[(head*D+c)*D+r];}}
__global__ void subtract(float*u,const float*pred,int chunk,int chunks){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<H*C*D){int head=i/(C*D),j=i%(C*D);int off=(head*chunks+chunk)*C*D+j;u[off]=__fsub_rn(u[off],pred[i]);}}
template<class T>__global__ void output(const float*inter,const float*intra,T*out,int tokens,int chunk){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<H*C*D){int head=i/(C*D),r=i/D%C,d=i%D,token=chunk*C+r;if(token<tokens)out[(token*H+head)*D+d]=cast<T>(__fadd_rn(inter[i],intra[i]));}}
__global__ void state_update(float*state,const float*update,const float*cum,int chunk,int chunks){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<H*D*D){int head=i/(D*D);state[i]=__fadd_rn(__fmul_rn(state[i],expf(cum[(head*chunks+chunk)*C+C-1])),update[i]);}}

} // namespace apxinf::cuda_new::gdn_chunk
