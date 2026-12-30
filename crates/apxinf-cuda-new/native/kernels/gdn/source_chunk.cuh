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

// ---- Single-token (decode) specialization --------------------------------
// For tokens==1 the 64-row chunk has only row 0 live; rows 1..63 of the
// q/k/kb/u/kc/qd/kt workspace stay zero (zeroed at prepare and never
// written), and the chunk arithmetic reduces bit-identically to the
// operations below. Buffers that cuBLAS reads (at, kc, u, kt) keep the exact
// same shapes/orders so the vendor reduction orders are unchanged.
template<class T>__global__ void token1_prep(const float*q,const float*k,const T*v,const float*beta,const float*g,
 float*qq,float*kk,float*kb,float*u,float*kc,float*qd,float*kt){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=H*D)return;
 int h=i/D,d=i%D,kh=h/2;
 float e=expf(g[h]);
 float Q=__fmul_rn(q[kh*D+d],0.08838834764831844055f);
 float K=k[kh*D+d];
 float b=beta[h];
 float kbb=__fmul_rn(K,b);
 float vb=__fmul_rn(val(v[h*D+d]),b);
 int off=h*C*D+d;
 qq[off]=Q;kk[off]=K;kb[off]=kbb;u[off]=vb;kc[off]=__fmul_rn(kbb,e);qd[off]=__fmul_rn(Q,e);kt[off]=K;
}
__global__ void token1_pairwise(float*at){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=H*C*C)return;
 int r=(i/C)%C,c=i%C;
 at[i]=__fmul_rn(at[i],r>=c?1.0f:0.0f);
}
template<class T>__global__ void token1_output(const float*inter,const float*intra,T*out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=H*D)return;
 int h=i/D,d=i%D;
 out[h*D+d]=cast<T>(__fadd_rn(inter[h*C*D+d],intra[h*C*D+d]));
}
__global__ void token1_state_final(const float*state_t,const float*update,const float*g,float*dst){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=H*D*D)return;
 int h=i/(D*D),rem=i%(D*D),r=rem/D,c=rem%D;
 float e=expf(g[h]);
 int src=h*D*D+c*D+r;
 dst[i]=__fadd_rn(__fmul_rn(state_t[src],e),update[src]);
}
// Fully fused single-token GDN step (replaces the whole chunk64 pipeline).
// One block per value head; thread d owns dimension d. cuBLAS pedantic
// SGEMM for these shapes reduces each dot with sequential FP32 FMA over k,
// so the chunk-64 algebra for one live row reduces exactly to:
//   at00 = sum_k Q[k]*K[k]; pred[d] = sum_c kc[c]*S[d][c];
//   u[d] = vb[d] - pred[d]; inter[d] = sum_c qd[c]*S[d][c];
//   out[d] = cast(inter[d] + at00*u[d]);
//   S'[r][c] = S[r][c]*e + K[c]*u[r].
template<class T>__global__ void token1_fused(const float*q,const float*k,const T*v,const float*beta,
 const float*g,const float*source,T*out,float*dst){
 __shared__ float sQ[D],sK[D],sKc[D],sQd[D],sAt;
 const int h=blockIdx.x,d=threadIdx.x,kh=h>>1;
 const float e=expf(g[h]);
 const float Q=__fmul_rn(q[kh*D+d],0.08838834764831844055f);
 const float K=k[kh*D+d];
 const float b=beta[h];
 const float kb=__fmul_rn(K,b);
 const float vb=__fmul_rn(val(v[h*D+d]),b);
 sQ[d]=Q;sK[d]=K;sKc[d]=__fmul_rn(kb,e);sQd[d]=__fmul_rn(Q,e);
 __syncthreads();
 if(d==0){float at=0.0f;for(int c=0;c<D;++c)at=__fmaf_rn(sQ[c],sK[c],at);sAt=at;}
 const float*S=source+size_t(h)*D*D+size_t(d)*D;
 float pred=0.0f;
 for(int c=0;c<D;++c)pred=__fmaf_rn(sKc[c],S[c],pred);
 const float u=__fsub_rn(vb,pred);
 float inter=0.0f;
 for(int c=0;c<D;++c)inter=__fmaf_rn(sQd[c],S[c],inter);
 __syncthreads();
 const float intra=__fmaf_rn(sAt,u,0.0f);
 out[h*D+d]=cast<T>(__fadd_rn(inter,intra));
 float*Drow=dst+size_t(h)*D*D+size_t(d)*D;
 for(int c=0;c<D;++c)
   Drow[c]=__fadd_rn(__fmul_rn(S[c],e),__fmaf_rn(sK[c],u,0.0f));
}

// ---- Exact-order batched GEMM / triangular solve replacements ------------
// cuBLAS PEDANTIC SGEMM for the chunk-scan shapes reduces every output element
// to a single ascending-k chain of __fmaf_rn from 0.0f; the batch GEMMs below
// reproduce that order bitwise while fusing the pairwise decay mask into the
// systems epilogue. MODE 0 (NT): C=A*B^T; 1 (NN): C=A*B; 2 (TN): C=A^T*B
// (A, B, C row-major per batch, matching the vendor call bindings above).
template <int MODE, bool PAIRWISE>
__global__ void __launch_bounds__(128) seq_bmm(
    const float* __restrict__ A, int lda, long long sa,
    const float* __restrict__ B, int ldb, long long sb,
    float* __restrict__ C, int ldc, long long sc,
    int M, int N, int K, const float* __restrict__ cum) {
  constexpr int BK = 32;
  constexpr int PAD = 1;
  __shared__ float sA[64][BK + PAD];
  __shared__ float sB[MODE == 0 ? 64 : BK][(MODE == 0 ? BK : 64) + PAD];
  const int bat = blockIdx.z;
  const int m0 = blockIdx.x * 64;
  const int n0 = blockIdx.y * 64;
  const int tid = threadIdx.x;
  const float* Ab = A + (long long)bat * sa;
  const float* Bb = B + (long long)bat * sb;
  float acc[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
  const int rg = tid >> 4;
  const int cg = tid & 15;
  for (int k0 = 0; k0 < K; k0 += BK) {
    if (MODE == 2) {
      for (int t = tid; t < 32 * 16; t += 128) {
        int r = t >> 4;
        int c = (t & 15) * 4;
        int kk = k0 + r;
        int m = m0 + c;
        float tmp[4] = {0.f, 0.f, 0.f, 0.f};
        if (kk < K && m + 3 < M)
          *reinterpret_cast<float4*>(tmp) = *reinterpret_cast<const float4*>(Ab + (long long)kk * lda + m);
        else
          for (int e = 0; e < 4; ++e)
            if (kk < K && m + e < M) tmp[e] = Ab[(long long)kk * lda + m + e];
        for (int e = 0; e < 4; ++e) sA[c + e][r] = tmp[e];
      }
    } else {
      for (int t = tid; t < 64 * 8; t += 128) {
        int r = t >> 3;
        int c = (t & 7) * 4;
        int m = m0 + r;
        int kk = k0 + c;
        float tmp[4] = {0.f, 0.f, 0.f, 0.f};
        if (m < M && kk + 3 < K)
          *reinterpret_cast<float4*>(tmp) = *reinterpret_cast<const float4*>(Ab + (long long)m * lda + kk);
        else
          for (int e = 0; e < 4; ++e)
            if (m < M && kk + e < K) tmp[e] = Ab[(long long)m * lda + kk + e];
        for (int e = 0; e < 4; ++e) sA[r][c + e] = tmp[e];
      }
    }
    if (MODE == 0) {
      for (int t = tid; t < 64 * 8; t += 128) {
        int r = t >> 3;
        int c = (t & 7) * 4;
        int n = n0 + r;
        int kk = k0 + c;
        float tmp[4] = {0.f, 0.f, 0.f, 0.f};
        if (n < N && kk + 3 < K)
          *reinterpret_cast<float4*>(tmp) = *reinterpret_cast<const float4*>(Bb + (long long)n * ldb + kk);
        else
          for (int e = 0; e < 4; ++e)
            if (n < N && kk + e < K) tmp[e] = Bb[(long long)n * ldb + kk + e];
        for (int e = 0; e < 4; ++e) sB[r][c + e] = tmp[e];
      }
    } else {
      for (int t = tid; t < 32 * 16; t += 128) {
        int r = t >> 4;
        int c = (t & 15) * 4;
        int kk = k0 + r;
        int n = n0 + c;
        float tmp[4] = {0.f, 0.f, 0.f, 0.f};
        if (kk < K && n + 3 < N)
          *reinterpret_cast<float4*>(tmp) = *reinterpret_cast<const float4*>(Bb + (long long)kk * ldb + n);
        else
          for (int e = 0; e < 4; ++e)
            if (kk < K && n + e < N) tmp[e] = Bb[(long long)kk * ldb + n + e];
        for (int e = 0; e < 4; ++e) sB[r][c + e] = tmp[e];
      }
    }
    __syncthreads();
    const int rb = rg * 8;
    const int cb = cg * 4;
#pragma unroll
    for (int l = 0; l < BK; ++l) {
      float a0 = sA[rb + 0][l], a1 = sA[rb + 1][l], a2 = sA[rb + 2][l], a3 = sA[rb + 3][l];
      float a4 = sA[rb + 4][l], a5 = sA[rb + 5][l], a6 = sA[rb + 6][l], a7 = sA[rb + 7][l];
      float b0, b1, b2, b3;
      if (MODE == 0) {
        b0 = sB[cb + 0][l]; b1 = sB[cb + 1][l]; b2 = sB[cb + 2][l]; b3 = sB[cb + 3][l];
      } else {
        b0 = sB[l][cb + 0]; b1 = sB[l][cb + 1]; b2 = sB[l][cb + 2]; b3 = sB[l][cb + 3];
      }
      acc[0][0] = __fmaf_rn(a0, b0, acc[0][0]); acc[0][1] = __fmaf_rn(a0, b1, acc[0][1]); acc[0][2] = __fmaf_rn(a0, b2, acc[0][2]); acc[0][3] = __fmaf_rn(a0, b3, acc[0][3]);
      acc[1][0] = __fmaf_rn(a1, b0, acc[1][0]); acc[1][1] = __fmaf_rn(a1, b1, acc[1][1]); acc[1][2] = __fmaf_rn(a1, b2, acc[1][2]); acc[1][3] = __fmaf_rn(a1, b3, acc[1][3]);
      acc[2][0] = __fmaf_rn(a2, b0, acc[2][0]); acc[2][1] = __fmaf_rn(a2, b1, acc[2][1]); acc[2][2] = __fmaf_rn(a2, b2, acc[2][2]); acc[2][3] = __fmaf_rn(a2, b3, acc[2][3]);
      acc[3][0] = __fmaf_rn(a3, b0, acc[3][0]); acc[3][1] = __fmaf_rn(a3, b1, acc[3][1]); acc[3][2] = __fmaf_rn(a3, b2, acc[3][2]); acc[3][3] = __fmaf_rn(a3, b3, acc[3][3]);
      acc[4][0] = __fmaf_rn(a4, b0, acc[4][0]); acc[4][1] = __fmaf_rn(a4, b1, acc[4][1]); acc[4][2] = __fmaf_rn(a4, b2, acc[4][2]); acc[4][3] = __fmaf_rn(a4, b3, acc[4][3]);
      acc[5][0] = __fmaf_rn(a5, b0, acc[5][0]); acc[5][1] = __fmaf_rn(a5, b1, acc[5][1]); acc[5][2] = __fmaf_rn(a5, b2, acc[5][2]); acc[5][3] = __fmaf_rn(a5, b3, acc[5][3]);
      acc[6][0] = __fmaf_rn(a6, b0, acc[6][0]); acc[6][1] = __fmaf_rn(a6, b1, acc[6][1]); acc[6][2] = __fmaf_rn(a6, b2, acc[6][2]); acc[6][3] = __fmaf_rn(a6, b3, acc[6][3]);
      acc[7][0] = __fmaf_rn(a7, b0, acc[7][0]); acc[7][1] = __fmaf_rn(a7, b1, acc[7][1]); acc[7][2] = __fmaf_rn(a7, b2, acc[7][2]); acc[7][3] = __fmaf_rn(a7, b3, acc[7][3]);
    }
    __syncthreads();
  }
  float* Cb = C + (long long)bat * sc;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int m = m0 + rg * 8 + i;
    if (m >= M) continue;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int n = n0 + cg * 4 + j;
      if (n >= N) continue;
      float v = acc[i][j];
      if (PAIRWISE) {
        float e = (m >= n) ? expf(__fsub_rn(cum[bat * 64 + m], cum[bat * 64 + n])) : 0.f;
        v = __fmul_rn(v, e);
      }
      Cb[(long long)m * ldc + n] = v;
    }
  }
}

// Forward substitution X = U^{-1} B with U lower unit row-major [64][64],
// B/X row-major [64][128] per batch; one thread per value column.
__global__ void __launch_bounds__(128) seq_strsm_batched(
    const float* __restrict__ ut, long long sut,
    const float* __restrict__ b, long long sb,
    float* __restrict__ out, long long so) {
  const int bat = blockIdx.x;
  const int d = threadIdx.x;
  const float* U = ut + (long long)bat * sut;
  const float* B = b + (long long)bat * sb;
  float* Y = out + (long long)bat * so;
  float y[64];
#pragma unroll
  for (int j = 0; j < 64; ++j) {
    float acc = 0.0f;
#pragma unroll
    for (int l = 0; l < j; ++l) acc = __fmaf_rn(U[j * 64 + l], y[l], acc);
    y[j] = __fsub_rn(B[(long long)j * 128 + d], acc);
  }
#pragma unroll
  for (int j = 0; j < 64; ++j) Y[(long long)j * 128 + d] = y[j];
}

} // namespace apxinf::cuda_new::gdn_chunk
