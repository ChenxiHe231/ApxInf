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
 // Eight lanes per (token, head, slot): lane g accumulates the d % 8 == g
 // residue in ascending d order, matching the original eight-partial
 // reduction; the descending xor tree then matches partial[g] += partial[g+delta].
 const int tid=blockIdx.x*blockDim.x+threadIdx.x;
 const int gid=tid>>3,g=tid&7;
 const int total=rows*16*2051;
 if(gid>=total)return;
 const int slot=gid%2051,head=gid/2051%16,token=gid/(2051*16);
 if(score_kind<T>(context(position,rows,token,scalar,capacity),rows,scalar)!=1)return;
 const int key=ids[token*2051+slot];
 const int out_index=(token*16+head)*2051+slot;
 if(key<0){if(g==0)out[out_index]=pack<T>(-CUDART_INF_F);return;}
 const int base=(token*16+head)*256;
 float sum=0.f;
#pragma unroll 8
 for(int j=0;j<32;++j){
  const int d=g+8*j;
  const float product=__fmul_rn(read(q[base+d]),read(pool(values,pages,key,head/8,d,0,capacity,flat,width)));
  sum=__fadd_rn(sum,product);
 }
 const int lane_in_warp=threadIdx.x&31;
 const unsigned mask=0xffu<<(lane_in_warp&~7);
#pragma unroll
 for(int delta=4;delta;delta>>=1)sum=__fadd_rn(sum,__shfl_xor_sync(mask,sum,delta));
 if(g==0)out[out_index]=pack<T>(__fmul_rn(read(pack<T>(sum)),scale));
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
 // Tiles with no selected slot produce only -inf outputs; skip their 16x256 loads.
 bool any=false;
 for(int j=0;j<16;++j){const int slot=first+j;if(slot<2051&&selected[slot]>=0){any=true;break;}}
 if(!any){for(int i=lane;i<128;i+=32){int h=i/16,key=first+i%16;if(key<2051)out[(base+h)*2051+key]=pack<T>(-CUDART_INF_F);}return;}
 __shared__ __align__(32) T a[16][256],b[16][256];__shared__ __align__(32) float c[16][16];
 __shared__ const T* vrow[16];
 if(lane<16){
  const int key=first+lane<2051?selected[first+lane]:-1;
  const T* ptr=nullptr;
  if(key>=0&&key<capacity){
   const int page=pages[key/128];
   if(page>=0&&page<flat/2) ptr=values+((int64_t(page)*128+key%128)*2+kv)*width;
  }
  vrow[lane]=ptr;
 }
 __syncwarp();
 for(int i=lane;i<4096;i+=32){int r=i/256,d=i%256;
  a[r][d]=r<8?q[(base+r)*256+d]:pack<T>(0.f);
  const T* vr=vrow[r];
  b[r][d]=vr?vr[d]:pack<T>(0.f);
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
 { // Skip tiles whose keys are all unselected (scores are never read for them).
  const int probe=first+lane;
  const bool live=lane<8&&probe<2051&&selected[probe]>=0;
  if(!__any_sync(0xffffffffu,live))return;
 }
 const int key8=first+g<2051?selected[first+g]:-1;
 const T* vrow8=nullptr;
 if(key8>=0&&key8<capacity){
  const int page=pages[key8/128];
  if(page>=0&&page<flat/2) vrow8=values+((int64_t(page)*128+key8%128)*2+kv)*width;
 }
 const T* qrow8=q+(base+g)*256;
 for(int k=0;k<256;k+=8){
  unsigned a0=pair(qrow8[k+t*2],qrow8[k+t*2+1]),a1=0;
  unsigned b0=vrow8?pair(vrow8[k+t*2],vrow8[k+t*2+1]):0u;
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
 int count=0;for(int i=lane;i<2051;i+=32){if(selected[i]<0)break;count=i+1;}
 for(int delta=16;delta;delta>>=1)count=max(count,__shfl_xor_sync(0xffffffffu,count,delta));
 __shared__ int slots[16];__shared__ __align__(32)T a[16][16],b[16][16];__shared__ __align__(32)float c[16][16];__shared__ const T* vptrs[16];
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
  if(lane<Step){
   const int vs=slots[lane];
   const int vk=vs>=0?selected[vs]:-1;
   const T* ptr=nullptr;
   if(vk>=0&&vk<capacity){
    const int pages_per_plane=(capacity+127)/128,page=pages[pages_per_plane+vk/128];
    if(page>=flat/2&&page<flat) ptr=values+((int64_t(page)*128+vk%128)*2+kv)*width;
   }
   vptrs[lane]=ptr;
  }
  __syncwarp();
  if constexpr(Step==16){
   for(int i=lane;i<256;i+=32){int r=i/16,col=i%16,ps=slots[col];
    a[r][col]=r<8&&ps>=0?p[(base+r)*2051+ps]:pack<T>(0.f);
    const T* vr=vptrs[r];
    b[r][col]=vr?vr[first+col]:pack<T>(0.f);
   }
   __syncwarp();wmma::load_matrix_sync(af,&a[0][0],16);wmma::load_matrix_sync(bf,&b[0][0],16);wmma::mma_sync(cf,af,bf,cf);__syncwarp();
  }else{
   const int g=lane/4,t=lane%4,s0=slots[t*2],s1=slots[t*2+1];
   unsigned a0=pair(s0>=0?p[(base+g)*2051+s0]:pack<T>(0.f),s1>=0?p[(base+g)*2051+s1]:pack<T>(0.f));
   const T* v0=vptrs[t*2];const T* v1=vptrs[t*2+1];
   unsigned b0=pair(v0?v0[first+g]:pack<T>(0.f),v1?v1[first+g]:pack<T>(0.f));
   mma8<T>(d0,d1,d2,d3,a0,0,b0);
  }
  cursor+=consumed;
 }
 if constexpr(Step==16){wmma::store_matrix_sync(&c[0][0],cf,16,wmma::mem_row_major);__syncwarp();for(int i=lane;i<128;i+=32)out[(base+i/16)*256+first+i%16]=pack<T>(c[i/16][i%16]);}
 else{int g=lane/4,t=lane%4;out[(base+g)*256+first+t*2]=pack<T>(d0);out[(base+g)*256+first+t*2+1]=pack<T>(d1);}
}

// Paired-token variants: two consecutive query rows share one 16x16 WMMA tile
// (rows 0..7 = earlier token's 8 heads, rows 8..15 = later token's 8 heads),
// so the KV tile and the WMMA instructions are reused across both tokens.
// Each output element keeps the source's exact WMMA K-accumulation order.
template<class T>
__device__ __forceinline__ void scores16_one(const T*q,const T*values,const int32_t*pages,const int32_t*ids,
  const int32_t*position,T*out,int rows,int capacity,int flat,int width,float scale,bool scalar,
  int token,int kv,int first,int lane,T (*a)[64],T (*b)[64],float (*c)[16],const T** vrow){
 const int dispatch=score_kind<T>(context(position,rows,token,scalar,capacity),rows,scalar);
 if(dispatch==1||dispatch==2)return;
 const int base=token*16+kv*8;const int*selected=ids+token*2051;
 {
  const int probe=first+lane;
  const bool live=lane<16&&probe<2051&&selected[probe]>=0;
  if(!__any_sync(0xffffffffu,live))return;
 }
 if(lane<16){
  const int key=first+lane<2051?selected[first+lane]:-1;
  const T* ptr=nullptr;
  if(key>=0&&key<capacity){
   const int page=pages[key/128];
   if(page>=0&&page<flat/2) ptr=values+((int64_t(page)*128+key%128)*2+kv)*width;
  }
  vrow[lane]=ptr;
 }
 __syncwarp();
 wmma::fragment<wmma::matrix_a,16,16,16,T,wmma::row_major>af;
 wmma::fragment<wmma::matrix_b,16,16,16,T,wmma::col_major>bf;
 wmma::fragment<wmma::accumulator,16,16,16,float>cf;wmma::fill_fragment(cf,0.f);
 const bool aligned=width%8==0;
 #pragma unroll
 for(int d0=0;d0<256;d0+=64){
  if(aligned){
   for(int k=lane;k<128;k+=32){
    const int r=k/8,c8=(k%8)*8;
    const uint4 av=r<8?*reinterpret_cast<const uint4*>(q+(base+r)*256+d0+c8):make_uint4(0,0,0,0);
    *reinterpret_cast<uint4*>(&a[r][c8])=av;
    const T* vr=vrow[r];
    const uint4 bv=vr?*reinterpret_cast<const uint4*>(vr+d0+c8):make_uint4(0,0,0,0);
    *reinterpret_cast<uint4*>(&b[r][c8])=bv;
   }
  }else{
   for(int i=lane;i<1024;i+=32){
    const int r=i/64,d=i%64;
    a[r][d]=r<8?q[(base+r)*256+d0+d]:pack<T>(0.f);
    const T* vr=vrow[r];
    b[r][d]=vr?vr[d0+d]:pack<T>(0.f);
   }
  }
  __syncwarp();
  #pragma unroll
  for(int d=0;d<64;d+=16){
   wmma::load_matrix_sync(af,&a[0][d],64);
   wmma::load_matrix_sync(bf,&b[0][d],64);
   wmma::mma_sync(cf,af,bf,cf);
  }
  __syncwarp();
 }
 wmma::store_matrix_sync(&c[0][0],cf,16,wmma::mem_row_major);__syncwarp();
 for(int i=lane;i<128;i+=32){int h=i/16,key=first+i%16;if(key<2051)out[(base+h)*2051+key]=pack<T>(selected[key]>=0?__fmul_rn(read(pack<T>(c[h][i%16])),scale):-CUDART_INF_F);}
}
constexpr int kScoreChunk = 8;
template<class T> __global__ void scores16_pair(const T*q,const T*values,const int32_t*pages,const int32_t*ids,const int32_t*position,T*out,int rows,int capacity,int flat,int width,float scale,bool scalar){
 const int pair=blockIdx.z,tokenA=pair*2,tokenB=tokenA+1,kv=blockIdx.y,lane=threadIdx.x;
 __shared__ __align__(32) T a[16][256],b[16][64];__shared__ __align__(32) float c[16][16];
 __shared__ const T* vrow[16];
 __shared__ int liveFlags[16];
 const int extent=context(position,rows,tokenA,scalar,capacity);
 const int dispatch=score_kind<T>(extent,rows,scalar);
 constexpr int kTiles=(2051+15)/16;
 const int tile0=blockIdx.x*kScoreChunk;
 const int tile1=tile0+kScoreChunk<kTiles?tile0+kScoreChunk:kTiles;
 if(dispatch==0 && extent>0 && extent<=2048 && tokenB<rows){
  const int baseA=tokenA*16+kv*8,baseB=tokenB*16+kv*8;
  bool loaded_q=false;
  for(int tile=tile0;tile<tile1;++tile){
   const int first=tile*16;
   const int slot=first+lane;
   const int selA=lane<16&&slot<2051?ids[tokenA*2051+slot]:-1;
   const int selB=lane<16&&slot<2051?ids[tokenB*2051+slot]:-1;
   const bool okA=lane>=16||selA==slot||selA==-1;
   const bool okB=lane>=16||selB==slot||selB==-1;
   if(__all_sync(0xffffffffu,okA&&okB)){
    const bool liveA=lane<16&&selA==slot;
    const bool liveB=lane<16&&selB==slot;
    if(!__any_sync(0xffffffffu,liveA||liveB))continue;
    if(lane<16){
     liveFlags[lane]=(liveA?1:0)|(liveB?2:0);
     const T* ptr=nullptr;
     const int key=slot;
     if((liveA||liveB)&&key>=0&&key<capacity){
      const int page=pages[key/128];
      if(page>=0&&page<flat/2) ptr=values+((int64_t(page)*128+key%128)*2+kv)*width;
     }
     vrow[lane]=ptr;
    }
    if(!loaded_q){
     for(int j=lane;j<512;j+=32){int r=j/32,c8=(j%32)*8;
      uint4 av=*reinterpret_cast<const uint4*>(r<8?q+(baseA+r)*256+c8:q+(baseB+r-8)*256+c8);
      *reinterpret_cast<uint4*>(&a[r][c8])=av;
     }
     loaded_q=true;
    }
    __syncwarp();
    wmma::fragment<wmma::matrix_a,16,16,16,T,wmma::row_major>af;
    wmma::fragment<wmma::matrix_b,16,16,16,T,wmma::col_major>bf;
    wmma::fragment<wmma::accumulator,16,16,16,float>cf;wmma::fill_fragment(cf,0.f);
    // Prime the first 64-dim KV block; later blocks are prefetched into
    // registers while the current block's WMMAs execute (same K order).
    for(int k=lane;k<128;k+=32){
     const int r=k/8,c8=(k%8)*8;
     const T* vr=vrow[r];
     const uint4 bv=vr?*reinterpret_cast<const uint4*>(vr+c8):make_uint4(0,0,0,0);
     *reinterpret_cast<uint4*>(&b[r][c8])=bv;
    }
    __syncwarp();
    #pragma unroll
    for(int d0=0;d0<256;d0+=64){
     uint4 nxt[4];
     if(d0+64<256){
      #pragma unroll
      for(int ii=0;ii<4;++ii){
       const int k=lane+32*ii,r=k/8,c8=(k%8)*8;
       const T* vr=vrow[r];
       nxt[ii]=vr?*reinterpret_cast<const uint4*>(vr+d0+64+c8):make_uint4(0,0,0,0);
      }
     }
     #pragma unroll
     for(int d=0;d<64;d+=16){
      wmma::load_matrix_sync(af,&a[0][d0+d],256);
      wmma::load_matrix_sync(bf,&b[0][d],64);
      wmma::mma_sync(cf,af,bf,cf);
     }
     if(d0+64<256){
      __syncwarp();
      #pragma unroll
      for(int ii=0;ii<4;++ii){
       const int k=lane+32*ii,r=k/8,c8=(k%8)*8;
       *reinterpret_cast<uint4*>(&b[r][c8])=nxt[ii];
      }
      __syncwarp();
     }
    }
    wmma::store_matrix_sync(&c[0][0],cf,16,wmma::mem_row_major);__syncwarp();
    for(int i=lane;i<256;i+=32){int t=i/128,j=i%128,h=j/16,col=j%16,slotk=first+col;
     if(slotk<2051){
      const int fl=liveFlags[col];
      if(t==0)out[(baseA+h)*2051+slotk]=pack<T>((fl&1)?__fmul_rn(read(pack<T>(c[h][col])),scale):-CUDART_INF_F);
      else out[(baseB+h)*2051+slotk]=pack<T>((fl&2)?__fmul_rn(read(pack<T>(c[8+h][col])),scale):-CUDART_INF_F);
     }
    }
    __syncwarp();
   }else{
    scores16_one<T>(q,values,pages,ids,position,out,rows,capacity,flat,width,scale,scalar,tokenA,kv,first,lane,reinterpret_cast<T(*)[64]>(a),b,c,vrow);
    __syncwarp();
    if(tokenB<rows) scores16_one<T>(q,values,pages,ids,position,out,rows,capacity,flat,width,scale,scalar,tokenB,kv,first,lane,reinterpret_cast<T(*)[64]>(a),b,c,vrow);
    __syncwarp();
   }
  }
  return;
 }
 for(int tile=tile0;tile<tile1;++tile){
  const int first=tile*16;
  scores16_one<T>(q,values,pages,ids,position,out,rows,capacity,flat,width,scale,scalar,tokenA,kv,first,lane,reinterpret_cast<T(*)[64]>(a),b,c,vrow);
  __syncwarp();
  if(tokenB<rows) scores16_one<T>(q,values,pages,ids,position,out,rows,capacity,flat,width,scale,scalar,tokenB,kv,first,lane,reinterpret_cast<T(*)[64]>(a),b,c,vrow);
  __syncwarp();
 }
}
template<class T>
__device__ __forceinline__ void values16_one(const T*p,const T*values,const int32_t*pages,const int32_t*ids,
  const int32_t*position,T*out,int rows,int capacity,int flat,int width,bool scalar,
  int token,int kv,int first,int lane,int* slots,T (*a)[16],T (*b)[16],float (*c)[16],const T** vptrs){
 const int extent=context(position,rows,token,scalar,capacity),dispatch=kind<T>(extent,rows,scalar);
 if(dispatch==1 || (dispatch==2))return;
 const int residue=dispatch==0?0:extent%residue_tile<T>(extent,rows);
 const int base=token*16+kv*8;const int*selected=ids+token*2051;
 int count=0;for(int i=lane;i<2051;i+=32)if(selected[i]>=0)count=i+1;
 for(int delta=16;delta;delta>>=1)count=max(count,__shfl_xor_sync(0xffffffffu,count,delta));
 wmma::fragment<wmma::matrix_a,16,16,16,T,wmma::row_major>af;
 wmma::fragment<wmma::matrix_b,16,16,16,T,wmma::row_major>bf;
 wmma::fragment<wmma::accumulator,16,16,16,float>cf;wmma::fill_fragment(cf,0.f);
 for(int cursor=0;cursor<count;){
  const int key=selected[cursor],origin=key<residue?0:residue;
  const int physical=origin+(key-origin)/16*16,bound=key<residue?residue:extent;
  if(lane<16)slots[lane]=-1;__syncwarp();
  const int packed=cursor+lane,actual=lane<16&&packed<count?selected[packed]:-1;
  const bool live=actual>=physical && actual<min(physical+16,bound);
  const int consumed=__popc(__ballot_sync(0xffffffffu,live));
  if(live)slots[actual-physical]=packed;__syncwarp();
  if(lane<16){
   const int vs=slots[lane];
   const int vk=vs>=0?selected[vs]:-1;
   const T* ptr=nullptr;
   if(vk>=0&&vk<capacity){
    const int pages_per_plane=(capacity+127)/128,page=pages[pages_per_plane+vk/128];
    if(page>=flat/2&&page<flat) ptr=values+((int64_t(page)*128+vk%128)*2+kv)*width;
   }
   vptrs[lane]=ptr;
  }
  __syncwarp();
  for(int i=lane;i<256;i+=32){int r=i/16,col=i%16,ps=slots[col];
   a[r][col]=r<8&&ps>=0?p[(base+r)*2051+ps]:pack<T>(0.f);
   const T* vr=vptrs[r];
   b[r][col]=vr?vr[first+col]:pack<T>(0.f);
  }
  __syncwarp();wmma::load_matrix_sync(af,&a[0][0],16);wmma::load_matrix_sync(bf,&b[0][0],16);wmma::mma_sync(cf,af,bf,cf);__syncwarp();
  cursor+=consumed;
 }
 wmma::store_matrix_sync(&c[0][0],cf,16,wmma::mem_row_major);__syncwarp();
 for(int i=lane;i<128;i+=32)out[(base+i/16)*256+first+i%16]=pack<T>(c[i/16][i%16]);
}
template<class T> __global__ void values16_pair(const T*p,const T*values,const int32_t*pages,const int32_t*ids,const int32_t*position,T*out,int rows,int capacity,int flat,int width,bool scalar){
 // Four warps handle the four 64-dim head-size quarters of one (pair, kv)
 // tile; the probability tile, pointer setup and index scan are shared.
 const int pair=blockIdx.z,tokenA=pair*2,tokenB=tokenA+1,kv=blockIdx.y;
 const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,dim0=warp*64;
 __shared__ int slots[4][16];
 __shared__ __align__(32)T a[16][16];
 __shared__ __align__(32)T b[4][4][16][16];
 __shared__ __align__(32)T fa[4][16][16];
 __shared__ __align__(32)float c[4][16][16];
 __shared__ const T* vptrs[16];
 __shared__ const T* fv[4][16];
 __shared__ int red[4][3];
 const int extent=context(position,rows,tokenA,scalar,capacity);
 const int dispatch=kind<T>(extent,rows,scalar);
 if(dispatch==0 && extent>0 && extent<=2048 && tokenB<rows){
  const int baseA=tokenA*16+kv*8,baseB=tokenB*16+kv*8;
  const int32_t* selA=ids+tokenA*2051;const int32_t* selB=ids+tokenB*2051;
  int countA=0,countB=0;bool ok=true;
  for(int i=tid;i<2051;i+=128){
   const int x=selA[i],y=selB[i];
   // Packed valid prefix followed by -1s (metadata.cuh invariant).
   if(x<0&&y<0)break;
   ok = ok && ((x==i)||(x==-1)) && ((y==i)||(y==-1));
   if(x>=0)countA=i+1;
   if(y>=0)countB=i+1;
  }
  #pragma unroll
  for(int delta=16;delta;delta>>=1){
   countA=max(countA,__shfl_xor_sync(0xffffffffu,countA,delta));
   countB=max(countB,__shfl_xor_sync(0xffffffffu,countB,delta));
  }
  const bool warp_ok=__all_sync(0xffffffffu,ok);
  if(lane==0){red[warp][0]=countA;red[warp][1]=countB;red[warp][2]=warp_ok?1:0;}
  __syncthreads();
  const bool all_ok=(red[0][2]&red[1][2]&red[2][2]&red[3][2])!=0;
  countA=max(max(red[0][0],red[1][0]),max(red[2][0],red[3][0]));
  countB=max(max(red[0][1],red[1][1]),max(red[2][1],red[3][1]));
  if(all_ok){
   const int logical_pages=(capacity+127)/128;
   wmma::fragment<wmma::matrix_a,16,16,16,T,wmma::row_major>af;
   wmma::fragment<wmma::matrix_b,16,16,16,T,wmma::row_major>bf;
   wmma::fragment<wmma::accumulator,16,16,16,float>cf0,cf1,cf2,cf3;
   wmma::fill_fragment(cf0,0.f);wmma::fill_fragment(cf1,0.f);
   wmma::fill_fragment(cf2,0.f);wmma::fill_fragment(cf3,0.f);
   const int br=lane/2,bc8=(lane%2)*8;
   for(int cursor=0;cursor<countB;cursor+=16){
    if(tid<16){
     const int idx=cursor+tid;
     const T* ptr=nullptr;
     if(idx<countB&&idx<capacity){
      const int page=pages[logical_pages+idx/128];
      if(page>=flat/2&&page<flat) ptr=values+((int64_t(page)*128+idx%128)*2+kv)*width;
     }
     vptrs[tid]=ptr;
    }
    __syncthreads();
    {
     const T* brv=vptrs[br];
     const uint4 bv0=brv?*reinterpret_cast<const uint4*>(brv+dim0+bc8):make_uint4(0,0,0,0);
     const uint4 bv1=brv?*reinterpret_cast<const uint4*>(brv+dim0+16+bc8):make_uint4(0,0,0,0);
     const uint4 bv2=brv?*reinterpret_cast<const uint4*>(brv+dim0+32+bc8):make_uint4(0,0,0,0);
     const uint4 bv3=brv?*reinterpret_cast<const uint4*>(brv+dim0+48+bc8):make_uint4(0,0,0,0);
     *reinterpret_cast<uint4*>(&b[warp][0][br][bc8])=bv0;
     *reinterpret_cast<uint4*>(&b[warp][1][br][bc8])=bv1;
     *reinterpret_cast<uint4*>(&b[warp][2][br][bc8])=bv2;
     *reinterpret_cast<uint4*>(&b[warp][3][br][bc8])=bv3;
    }
    for(int i=tid;i<256;i+=128){
     const int r=i/16,col=i%16,idx=cursor+col,rr=r&7;
     a[r][col]=r<8
       ?(idx<countA?p[(baseA+rr)*2051+idx]:pack<T>(0.f))
       :(idx<countB?p[(baseB+rr)*2051+idx]:pack<T>(0.f));
    }
    __syncthreads();
    wmma::load_matrix_sync(af,&a[0][0],16);
    wmma::load_matrix_sync(bf,&b[warp][0][0][0],16);wmma::mma_sync(cf0,af,bf,cf0);
    wmma::load_matrix_sync(bf,&b[warp][1][0][0],16);wmma::mma_sync(cf1,af,bf,cf1);
    wmma::load_matrix_sync(bf,&b[warp][2][0][0],16);wmma::mma_sync(cf2,af,bf,cf2);
    wmma::load_matrix_sync(bf,&b[warp][3][0][0],16);wmma::mma_sync(cf3,af,bf,cf3);
    __syncthreads();
   }
#define VALUES16_STORE(TF, DT) \
   wmma::store_matrix_sync(&c[warp][0][0],TF,16,wmma::mem_row_major);__syncwarp(); \
   for(int i=lane;i<256;i+=32){ \
    const int t=i/128,j=i%128,h=j/16,col=j%16; \
    if(t==0)out[(baseA+h)*256+dim0+16*(DT)+col]=pack<T>(c[warp][h][col]); \
    else out[(baseB+h)*256+dim0+16*(DT)+col]=pack<T>(c[warp][8+h][col]); \
   } \
   __syncwarp();
   VALUES16_STORE(cf0,0)
   VALUES16_STORE(cf1,1)
   VALUES16_STORE(cf2,2)
   VALUES16_STORE(cf3,3)
#undef VALUES16_STORE
   return;
  }
 }
 for(int dt=0;dt<4;++dt){
  const int first=dim0+16*dt;
  values16_one<T>(p,values,pages,ids,position,out,rows,capacity,flat,width,scalar,tokenA,kv,first,lane,slots[warp],fa[warp],b[warp][dt],c[warp],fv[warp]);
  __syncwarp();
  if(tokenB<rows) values16_one<T>(p,values,pages,ids,position,out,rows,capacity,flat,width,scalar,tokenB,kv,first,lane,slots[warp],fa[warp],b[warp][dt],c[warp],fv[warp]);
  __syncwarp();
 }
}
} // namespace
