#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>
#include <type_traits>
namespace apxinf::cuda_new::paged_sparse_source {
namespace wmma=nvcuda::wmma;
template<class T> __device__ float read(T x);
template<> __device__ inline float read(__half x){return __half2float(x);}
template<> __device__ inline float read(__nv_bfloat16 x){return __bfloat162float(x);}
template<class T> __device__ T pack(float x);
template<> __device__ inline __half pack(float x){return __float2half_rn(x);}
template<> __device__ inline __nv_bfloat16 pack(float x){return __float2bfloat16_rn(x);}
template<class T> __device__ unsigned pair(T a,T b){
 union Word{T x[2];unsigned bits;};Word word;word.x[0]=a;word.x[1]=b;return word.bits;
}
template<class T> __device__ void mma8(float&d0,float&d1,float&d2,float&d3,unsigned a0,unsigned a1,unsigned b0);
template<> __device__ inline void mma8<__nv_bfloat16>(float&d0,float&d1,float&d2,float&d3,unsigned a0,unsigned a1,unsigned b0){
 asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3):"r"(a0),"r"(a1),"r"(b0));
}
template<> __device__ inline void mma8<__half>(float&d0,float&d1,float&d2,float&d3,unsigned a0,unsigned a1,unsigned b0){
 asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3):"r"(a0),"r"(a1),"r"(b0));
}
__device__ int context(const int32_t*position,int rows,int token,bool scalar,int capacity){
 const long long past=position[0],end=past+(scalar?token+1:rows);
 return past>=0&&end<=capacity?int(end):0;
}
// 0: aligned tensor math;1: unaligned single-query GEMV math;
// 2: BF16 odd-width k8 tensor math;3: other unaligned tensor math.
template<class T> __device__ int kind(int width,int rows,bool scalar){
 if(width%8==0)return 0;
 if(scalar)return 1;
 if(std::is_same_v<T,__nv_bfloat16> && width%2)return 2;
 if(std::is_same_v<T,__half> && width%2 && rows>=128)return 2;
 return 3;
}
template<class T> __device__ int score_kind(int width,int rows,bool scalar){
 if(std::is_same_v<T,__half> && !scalar && width%2){
  if(rows>=64)return 2;
 }
 return kind<T>(width,rows,scalar);
}
template<class T> __device__ int residue_tile(int width,int rows){
 if(std::is_same_v<T,__half> && width%2 && rows<128)return 128;
 // The ordinary two-row small-K profile uses a32-element source tile.
 if(std::is_same_v<T,__nv_bfloat16> && rows==2 && width<512)return 32;
 return 64;
}
template<class T> __device__ T pool(const T*values,const int32_t*pages,int key,int head,int d,int plane,int capacity,int flat,int width){
 if(key<0||key>=capacity)return pack<T>(0.f);
 int n=(capacity+127)/128,page=pages[plane*n+key/128];
 if((!plane&&(page<0||page>=flat/2))||(plane&&(page<flat/2||page>=flat)))return pack<T>(0.f);
 return values[((int64_t(page)*128+key%128)*2+head)*width+d];
}
template<class T> __global__ void scalar_scores(const T*q,const T*values,const int32_t*pages,const int32_t*ids,const int32_t*position,T*out,int rows,int capacity,int flat,int width,float scale,bool scalar){
 const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rows*16*2051)return;
 const int slot=i%2051,head=i/2051%16,token=i/(2051*16);
 if(score_kind<T>(context(position,rows,token,scalar,capacity),rows,scalar)!=1)return;
 const int key=ids[token*2051+slot];if(key<0){out[i]=pack<T>(-CUDART_INF_F);return;}
 // Original scalar GEMVX QK: eight FP32 reduction lanes, descending tree.
 float partial[8]{};
 for(int d=0;d<256;++d){
  const float product=__fmul_rn(read(q[(token*16+head)*256+d]),read(pool(values,pages,key,head/8,d,0,capacity,flat,width)));
  const int group=d%8;partial[group]=__fadd_rn(partial[group],product);
 }
 for(int delta=4;delta;delta/=2)
  for(int group=0;group<delta;++group)partial[group]=__fadd_rn(partial[group],partial[group+delta]);
 const float sum=partial[0];
 out[i]=pack<T>(__fmul_rn(read(pack<T>(sum)),scale));
}
// Frozen source scalar-PV arithmetic profile: SM110/20 SM, cuBLAS13.3.0.5.
// Alignment-aware boundaries are reference-profile data (455 observed shapes),
// not runtime tuning. Position remains a GPU input during Graph replay.
static __device__ __constant__ int kHalfSerialMin[8]={33793,1081,1098,1083,1100,1077,1094,1079};
static __device__ __constant__ int kHalfWideMin[8]={33793,6825,6890,6819,6884,6821,6886,6823};
template<class T> __global__ void scalar_values(const T*p,const T*values,const int32_t*pages,const int32_t*ids,const int32_t*position,T*out,int rows,int capacity,int flat,int width,bool scalar){
 const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rows*16*256)return;
 const int d=i%256,head=i/256%16,token=i/(256*16);
 const int extent=context(position,rows,token,scalar,capacity);
 if(kind<T>(extent,rows,scalar)!=1)return;
 if constexpr(std::is_same_v<T,__half>){
  const int alignment=extent%8;
  if(extent>=kHalfSerialMin[alignment]&&extent<kHalfWideMin[alignment]){
   // gemv2N:32 contiguous spans,16-key pieces, then serial span reduction.
   // Physical boundaries retain the same ordering when sparse zeros are omitted.
   const int span=(extent+31)/32;
   float total=0.f,group_sum=0.f,piece_sum=0.f;int current_group=0,current_piece=0;
   for(int slot=0;slot<2051;++slot){const int key=ids[token*2051+slot];if(key<0)break;
    const int group=key/span,piece=(key-group*span)/16;
    if(group!=current_group||piece!=current_piece){group_sum=__fadd_rn(group_sum,piece_sum);piece_sum=0.f;}
    if(group!=current_group){total=__fadd_rn(total,group_sum);group_sum=0.f;}
    current_group=group;current_piece=piece;
    const float product=__fmul_rn(read(p[(token*16+head)*2051+slot]),read(pool(values,pages,key,head/8,d,1,capacity,flat,width)));
    piece_sum=__fadd_rn(piece_sum,product);
   }
   group_sum=__fadd_rn(group_sum,piece_sum);out[i]=pack<T>(__fadd_rn(total,group_sum));return;
  }
 }
 const int wide_min=(std::is_same<T,__half>::value ? kHalfWideMin[extent%8] : 7563);
 const int groups=extent>=wide_min?32:16;
 float partial[32]{};
 for(int slot=0;slot<2051;++slot){int key=ids[token*2051+slot];if(key<0)break;
  const float product=__fmul_rn(read(p[(token*16+head)*2051+slot]),read(pool(values,pages,key,head/8,d,1,capacity,flat,width)));
  const int group=key%groups;partial[group]=__fadd_rn(partial[group],product);
 }
 for(int delta=groups/2;delta;delta/=2)
  for(int group=0;group<delta;++group)partial[group]=__fadd_rn(partial[group],partial[group+delta]);
 const float sum=partial[0];
 out[i]=pack<T>(sum);
}
template<class T> __global__ void scores16(const T*q,const T*values,const int32_t*pages,const int32_t*ids,const int32_t*position,T*out,int rows,int capacity,int flat,int width,float scale,bool scalar){
 const int token=blockIdx.z,kv=blockIdx.y,first=blockIdx.x*16,lane=threadIdx.x;
 const int dispatch=score_kind<T>(context(position,rows,token,scalar,capacity),rows,scalar);
 if(dispatch==1||dispatch==2)return;
 const int base=token*16+kv*8;const int*selected=ids+token*2051;
 __shared__ __align__(32) T a[16][256],b[16][256];__shared__ __align__(32) float c[16][16];
 for(int i=lane;i<4096;i+=32){int r=i/256,d=i%256;
  a[r][d]=r<8?q[(base+r)*256+d]:pack<T>(0.f);
  b[r][d]=pool(values,pages,first+r<2051?selected[first+r]:-1,kv,d,0,capacity,flat,width);
 }
 __syncwarp();wmma::fragment<wmma::matrix_a,16,16,16,T,wmma::row_major>af;
 wmma::fragment<wmma::matrix_b,16,16,16,T,wmma::col_major>bf;
 wmma::fragment<wmma::accumulator,16,16,16,float>cf;wmma::fill_fragment(cf,0.f);
 #pragma unroll
 for(int d=0;d<256;d+=16){wmma::load_matrix_sync(af,&a[0][d],256);wmma::load_matrix_sync(bf,&b[0][d],256);wmma::mma_sync(cf,af,bf,cf);}
 wmma::store_matrix_sync(&c[0][0],cf,16,wmma::mem_row_major);__syncwarp();
 for(int i=lane;i<128;i+=32){int h=i/16,key=first+i%16;if(key<2051)out[(base+h)*2051+key]=pack<T>(selected[key]>=0?__fmul_rn(read(pack<T>(c[h][i%16])),scale):-CUDART_INF_F);}
}
template<class T> __global__ void scores8(const T*q,const T*values,const int32_t*pages,const int32_t*ids,const int32_t*position,T*out,int rows,int capacity,int flat,int width,float scale,bool scalar){
 const int token=blockIdx.z,kv=blockIdx.y,first=blockIdx.x*8,lane=threadIdx.x,g=lane/4,t=lane%4;
 if(score_kind<T>(context(position,rows,token,scalar,capacity),rows,scalar)!=2)return;
 const int base=token*16+kv*8;const int*selected=ids+token*2051;float d0=0,d1=0,d2=0,d3=0;
 for(int k=0;k<256;k+=8){
  unsigned a0=pair(q[(base+g)*256+k+t*2],q[(base+g)*256+k+t*2+1]),a1=0;
  int key=first+g<2051?selected[first+g]:-1;
  unsigned b0=pair(pool(values,pages,key,kv,k+t*2,0,capacity,flat,width),pool(values,pages,key,kv,k+t*2+1,0,capacity,flat,width));
  mma8<T>(d0,d1,d2,d3,a0,a1,b0);
 }
 const int k0=first+t*2,k1=k0+1;
 if(k0<2051)out[(base+g)*2051+k0]=pack<T>(selected[k0]>=0?__fmul_rn(read(pack<T>(d0)),scale):-CUDART_INF_F);
 if(k1<2051)out[(base+g)*2051+k1]=pack<T>(selected[k1]>=0?__fmul_rn(read(pack<T>(d1)),scale):-CUDART_INF_F);
}
// Preserve physical k-groups after the source iterator's first residue tile.
// Unselected groups remain implicit zeros; only selected V slots are read.
template<class T,int Step> __global__ void values(const T*p,const T*values,const int32_t*pages,const int32_t*ids,const int32_t*position,T*out,int rows,int capacity,int flat,int width,bool scalar){
 const int token=blockIdx.z,kv=blockIdx.y,first=blockIdx.x*(Step==8?8:16),lane=threadIdx.x;
 const int extent=context(position,rows,token,scalar,capacity),dispatch=kind<T>(extent,rows,scalar);
 if(dispatch==1 || ((Step==8)!=(dispatch==2)))return;
 const int residue=dispatch==0?0:extent%(Step==8?32:residue_tile<T>(extent,rows));
 const int base=token*16+kv*8;const int*selected=ids+token*2051;
 int count=0;for(int i=lane;i<2051;i+=32)if(selected[i]>=0)count=i+1;
 for(int delta=16;delta;delta>>=1)count=max(count,__shfl_xor_sync(0xffffffffu,count,delta));
 __shared__ int slots[16];__shared__ __align__(32)T a[16][16],b[16][16];__shared__ __align__(32)float c[16][16];
 wmma::fragment<wmma::matrix_a,16,16,16,T,wmma::row_major>af;
 wmma::fragment<wmma::matrix_b,16,16,16,T,wmma::row_major>bf;
 wmma::fragment<wmma::accumulator,16,16,16,float>cf;wmma::fill_fragment(cf,0.f);
 float d0=0,d1=0,d2=0,d3=0;
 for(int cursor=0;cursor<count;){
  const int key=selected[cursor],origin=key<residue?0:residue;
  const int physical=origin+(key-origin)/Step*Step,bound=key<residue?residue:extent;
  if(lane<Step)slots[lane]=-1;__syncwarp();
  const int packed=cursor+lane,actual=lane<Step&&packed<count?selected[packed]:-1;
  const bool live=actual>=physical && actual<min(physical+Step,bound);
  const int consumed=__popc(__ballot_sync(0xffffffffu,live));
  if(live)slots[actual-physical]=packed;__syncwarp();
  if constexpr(Step==16){
   for(int i=lane;i<256;i+=32){int r=i/16,col=i%16,ps=slots[col],vs=slots[r];
    a[r][col]=r<8&&ps>=0?p[(base+r)*2051+ps]:pack<T>(0.f);
    b[r][col]=pool(values,pages,vs>=0?selected[vs]:-1,kv,first+col,1,capacity,flat,width);
   }
   __syncwarp();wmma::load_matrix_sync(af,&a[0][0],16);wmma::load_matrix_sync(bf,&b[0][0],16);wmma::mma_sync(cf,af,bf,cf);__syncwarp();
  }else{
   const int g=lane/4,t=lane%4,s0=slots[t*2],s1=slots[t*2+1];
   unsigned a0=pair(s0>=0?p[(base+g)*2051+s0]:pack<T>(0.f),s1>=0?p[(base+g)*2051+s1]:pack<T>(0.f));
   unsigned b0=pair(pool(values,pages,s0>=0?selected[s0]:-1,kv,first+g,1,capacity,flat,width),pool(values,pages,s1>=0?selected[s1]:-1,kv,first+g,1,capacity,flat,width));
   mma8<T>(d0,d1,d2,d3,a0,0,b0);
  }
  cursor+=consumed;
 }
 if constexpr(Step==16){wmma::store_matrix_sync(&c[0][0],cf,16,wmma::mem_row_major);__syncwarp();for(int i=lane;i<128;i+=32)out[(base+i/16)*256+first+i%16]=pack<T>(c[i/16][i%16]);}
 else{int g=lane/4,t=lane%4;out[(base+g)*256+first+t*2]=pack<T>(d0);out[(base+g)*256+first+t*2+1]=pack<T>(d1);}
}
} // namespace
