// SPDX-License-Identifier: Apache-2.0
#include "../../include/apxinf_cuda/gdn_chunk_scan.h"
#include "../../framework/runtime_internal.h"
#include "../../kernels/gdn/source_chunk.cuh"
#include <cublas_v2.h>
#include <algorithm>
#include <limits>
#include <memory>
#include <string>
#include <vector>
namespace {
using namespace apxinf::cuda_new::gdn_chunk;
using apxinf::framework::Failure;
using apxinf::framework::check_cuda;
using Spec=apxinf_gdn_chunk64_spec_t;
using Bindings=apxinf_gdn_chunk64_bindings_t;
void require(bool ok,const char*message){if(!ok)throw Failure(APXINF_STATUS_INVALID_ARGUMENT,message);}
void blas(cublasStatus_t s){if(s!=CUBLAS_STATUS_SUCCESS)throw Failure(APXINF_STATUS_PROVIDER_ERROR,"GDN FP32 chunk scan cuBLAS status "+std::to_string(int(s)));}
void validate(const Spec&s){require(s.version==APXINF_GDN_CHUNK_SCAN_VERSION&&(s.dtype==APXINF_DTYPE_F16||s.dtype==APXINF_DTYPE_BF16)&&s.tokens>0&&s.tokens<=129,"unsupported GDN chunk scan Spec");}
struct Layout {
 uintptr_t base=0;uint64_t offset=0;
 template<class T>T* take(uint64_t count){offset=(offset+255)&~uint64_t(255);uint64_t start=offset;offset+=count*sizeof(T);return base?reinterpret_cast<T*>(base+start):nullptr;}
};
struct Resources {
 int tokens,chunks,scan_x;float *q,*k,*kb,*u,*kc,*at,*ut,*cum,*qd,*kt,*state,*pred,*inter,*intra,*update;float**ap,**up,**kp;void*vendor_workspace,*vendor_workspace2;uint64_t bytes;
 explicit Resources(const Spec&s,void*memory=nullptr):tokens(int(s.tokens)),chunks((tokens+63)/64){
  int logy=0;while((1<<logy)<H*chunks)++logy;scan_x=1<<std::max(4,std::min(9,(9+6-logy)/2));
  Layout l{reinterpret_cast<uintptr_t>(memory)};uint64_t vectors=uint64_t(H)*chunks*C*D,matrices=uint64_t(H)*chunks*C*C;
  q=l.take<float>(vectors);k=l.take<float>(vectors);kb=l.take<float>(vectors);u=l.take<float>(vectors);kc=l.take<float>(vectors);qd=l.take<float>(vectors);kt=l.take<float>(vectors);
  at=l.take<float>(matrices);ut=l.take<float>(matrices);cum=l.take<float>(uint64_t(H)*chunks*C);
  state=l.take<float>(H*D*D);pred=l.take<float>(H*C*D);inter=l.take<float>(H*C*D);intra=l.take<float>(H*C*D);update=l.take<float>(H*D*D);
  ap=l.take<float*>(H*chunks);up=l.take<float*>(H*chunks);kp=l.take<float*>(H*chunks);vendor_workspace=l.take<unsigned char>(4*1024*1024);vendor_workspace2=l.take<unsigned char>(4*1024*1024);bytes=l.offset;
 }
};
struct Span{uintptr_t lo,hi;};
Span span(const void*p,uint64_t bytes){uintptr_t lo=reinterpret_cast<uintptr_t>(p);require(p&&bytes&&bytes<=std::numeric_limits<uintptr_t>::max()-lo,"invalid GDN chunk binding range");return {lo,lo+bytes};}
void validate_bindings(const Spec&s,const Bindings&b,uint64_t bytes){
 uint64_t t=s.tokens;std::vector<Span>reads={span(b.query,t*2048*4),span(b.key,t*2048*4),span(b.value,t*4096*2),span(b.gate_log,t*32*4),span(b.beta,t*32*4),span(b.source,H*D*D*4)};
 std::vector<Span>writes={span(b.state,H*D*D*4),span(b.output,t*4096*2),span(b.workspace,b.workspace_bytes)};
 require(b.workspace_bytes>=bytes&&reinterpret_cast<uintptr_t>(b.workspace)%256==0,"GDN chunk workspace is too small or misaligned");
 for(auto a:reads)require(a.lo%16==0,"GDN chunk inputs require16-byte alignment");
 for(size_t i=0;i<writes.size();++i){auto a=writes[i];require(a.lo%16==0,"GDN chunk outputs require16-byte alignment");for(auto b:reads)require(a.hi<=b.lo||b.hi<=a.lo,"GDN chunk writable binding overlaps input");for(size_t j=0;j<i;++j){auto b=writes[j];require(a.hi<=b.lo||b.hi<=a.lo,"GDN chunk writable bindings overlap");}}
}
}
struct apxinf_gdn_chunk64_execution {
 int device;uint32_t dtype;Bindings bindings;Resources r;cublasHandle_t handle=nullptr;
 cudaStream_t side=nullptr;cublasHandle_t handle_side=nullptr;
 cudaEvent_t ev_unpack=nullptr,ev_pw=nullptr,ev_state=nullptr,ev_u=nullptr,ev_mm2=nullptr,ev_side_done=nullptr;
 // Retain async H2D pointer metadata through partial prepare failures as well.
 // The destructor drains the stream before these members are destroyed.
 std::vector<float*> host_a,host_u,host_k;
 apxinf_gdn_chunk64_execution(int d,const Spec&s,const Bindings&b):device(d),dtype(s.dtype),bindings(b),r(s,b.workspace){}
 ~apxinf_gdn_chunk64_execution(){(void)cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(bindings.stream));if(side)(void)cudaStreamSynchronize(side);
  if(handle_side)(void)cublasDestroy(handle_side);if(side)(void)cudaStreamDestroy(side);
  for(cudaEvent_t ev:{ev_unpack,ev_pw,ev_state,ev_u,ev_mm2,ev_side_done})if(ev)(void)cudaEventDestroy(ev);
  if(handle)(void)cublasDestroy(handle);}
};
namespace {
using Execution=apxinf_gdn_chunk64_execution;
void mm_h(cublasHandle_t handle,const float*a,bool ta,const float*b,bool tb,float*c,int m,int n,int k,int lda,int ldb,long long sa,long long sb,long long sc,int batch){float one=1,zero=0;blas(cublasSgemmStridedBatched(handle,tb?CUBLAS_OP_T:CUBLAS_OP_N,ta?CUBLAS_OP_T:CUBLAS_OP_N,n,m,k,&one,b,ldb,sb,a,lda,sa,&zero,c,n,sc,batch));}
void mm(Execution&e,const float*a,bool ta,const float*b,bool tb,float*c,int m,int n,int k,int lda,int ldb,long long sa,long long sb,long long sc,int batch){mm_h(e.handle,a,ta,b,tb,c,m,n,k,lda,ldb,sa,sb,sc,batch);}
void systems(Execution&e){auto&p=e.r;int count=H*p.chunks;mm(e,p.kb,false,p.k,true,p.ut,C,C,D,D,D,C*D,C*D,C*C,count);mm(e,p.q,false,p.k,true,p.at,C,C,D,D,D,C*D,C*D,C*C,count);}
void solve(Execution&e){auto&p=e.r;float one=1;blas(cublasStrsmBatched(e.handle,CUBLAS_SIDE_RIGHT,CUBLAS_FILL_MODE_UPPER,CUBLAS_OP_N,CUBLAS_DIAG_UNIT,D,C,&one,(const float*const*)p.ap,C,p.up,D,H*p.chunks));blas(cublasStrsmBatched(e.handle,CUBLAS_SIDE_RIGHT,CUBLAS_FILL_MODE_UPPER,CUBLAS_OP_N,CUBLAS_DIAG_UNIT,D,C,&one,(const float*const*)p.ap,C,p.kp,D,H*p.chunks));}
void chunk_products(Execution&e,int chunk){auto&p=e.r;long long hs=int64_t(p.chunks)*C*D,as=int64_t(p.chunks)*C*C;mm(e,p.kc+chunk*C*D,false,p.state,false,p.pred,C,D,D,D,D,hs,D*D,C*D,H);mm(e,p.qd+chunk*C*D,false,p.state,false,p.inter,C,D,D,D,D,hs,D*D,C*D,H);mm(e,p.at+chunk*C*C,false,p.u+chunk*C*D,false,p.intra,C,D,C,C,D,as,hs,C*D,H);mm(e,p.kt+chunk*C*D,true,p.u+chunk*C*D,false,p.update,D,D,C,D,D,hs,hs,D*D,H);}
void prepare(Execution&e){auto&p=e.r;auto stream=reinterpret_cast<cudaStream_t>(e.bindings.stream);check_cuda(cudaMemsetAsync(e.bindings.workspace,0,p.bytes,stream));auto&a=e.host_a;auto&u=e.host_u;auto&k=e.host_k;a.reserve(H*p.chunks);u.reserve(H*p.chunks);k.reserve(H*p.chunks);for(int i=0;i<H*p.chunks;++i){a.push_back(p.ut+i*C*C);u.push_back(p.u+i*C*D);k.push_back(p.kc+i*C*D);}check_cuda(cudaMemcpyAsync(p.ap,a.data(),a.size()*sizeof(float*),cudaMemcpyHostToDevice,stream));check_cuda(cudaMemcpyAsync(p.up,u.data(),u.size()*sizeof(float*),cudaMemcpyHostToDevice,stream));check_cuda(cudaMemcpyAsync(p.kp,k.data(),k.size()*sizeof(float*),cudaMemcpyHostToDevice,stream));
 blas(cublasCreate(&e.handle));blas(cublasSetStream(e.handle,stream));blas(cublasSetPointerMode(e.handle,CUBLAS_POINTER_MODE_HOST));blas(cublasSetMathMode(e.handle,CUBLAS_PEDANTIC_MATH));blas(cublasSetWorkspace(e.handle,p.vendor_workspace,4*1024*1024));
 check_cuda(cudaStreamCreateWithFlags(&e.side,cudaStreamNonBlocking));
 blas(cublasCreate(&e.handle_side));blas(cublasSetStream(e.handle_side,e.side));blas(cublasSetPointerMode(e.handle_side,CUBLAS_POINTER_MODE_HOST));blas(cublasSetMathMode(e.handle_side,CUBLAS_PEDANTIC_MATH));blas(cublasSetWorkspace(e.handle_side,p.vendor_workspace2,4*1024*1024));
 for(cudaEvent_t*ev:{&e.ev_unpack,&e.ev_pw,&e.ev_state,&e.ev_u,&e.ev_mm2,&e.ev_side_done})check_cuda(cudaEventCreateWithFlags(ev,cudaEventDisableTiming));
 // Warm every vendor call shape on zero private storage. No input/state/output
 // binding is inspected or executed until enqueue. UT has implicit unit diag.
 systems(e);solve(e);chunk_products(e,0);
 cudaFuncAttributes attributes;
 check_cuda(cudaFuncGetAttributes(&attributes,prefix));check_cuda(cudaFuncGetAttributes(&attributes,pairwise));check_cuda(cudaFuncGetAttributes(&attributes,state_layout));check_cuda(cudaFuncGetAttributes(&attributes,subtract));check_cuda(cudaFuncGetAttributes(&attributes,state_update));
 if(e.dtype==APXINF_DTYPE_F16){check_cuda(cudaFuncGetAttributes(&attributes,unpack<__half>));check_cuda(cudaFuncGetAttributes(&attributes,output<__half>));}
 else{check_cuda(cudaFuncGetAttributes(&attributes,unpack<__nv_bfloat16>));check_cuda(cudaFuncGetAttributes(&attributes,output<__nv_bfloat16>));}
 check_cuda(cudaStreamSynchronize(stream));
 // Warm the secondary handle's shapes on the side stream after main drains.
 mm_h(e.handle_side,p.q,false,p.k,true,p.at,C,C,D,D,D,C*D,C*D,C*C,H*p.chunks);
 float one=1;blas(cublasStrsmBatched(e.handle_side,CUBLAS_SIDE_RIGHT,CUBLAS_FILL_MODE_UPPER,CUBLAS_OP_N,CUBLAS_DIAG_UNIT,D,C,&one,(const float*const*)p.ap,C,p.kp,D,H*p.chunks));
 check_cuda(cudaStreamSynchronize(e.side));
}
// Single-token decode: one fused kernel replaces the entire chunk64
// pipeline. The chunk-64 algebra with only row 0 live reduces bit-identically
// to sequential-FMA dot products (the vendor SGEMM pedantic order for these
// shapes), so no padded buffers, transposes or vendor calls are needed.
template<class T>void enqueue_token1(Execution&e){const auto&b=e.bindings;auto stream=reinterpret_cast<cudaStream_t>(b.stream);
 token1_fused<T><<<H,D,0,stream>>>(b.query,b.key,static_cast<const T*>(b.value),b.beta,b.gate_log,b.source,static_cast<T*>(b.output),b.state);
 check_cuda(cudaGetLastError());
}
template<class T>void enqueue(Execution&e){auto&p=e.r;const auto&b=e.bindings;auto stream=reinterpret_cast<cudaStream_t>(b.stream);int vectors=H*p.chunks*C*D;
 if(p.tokens==1){enqueue_token1<T>(e);return;}
 cudaStreamCaptureStatus cap{};if(cudaStreamIsCapturing(stream,&cap)!=cudaSuccess)cap=cudaStreamCaptureStatusNone;
 const bool par=cap==cudaStreamCaptureStatusNone&&e.side&&e.handle_side;
 prefix<<<H*p.chunks,std::max(32,p.scan_x),0,stream>>>(b.gate_log,p.cum,p.tokens,p.chunks,p.scan_x);
 unpack<<<(vectors+255)/256,256,0,stream>>>(b.query,b.key,static_cast<const T*>(b.value),b.beta,p.cum,p.q,p.k,p.kb,p.u,p.kc,p.qd,p.kt,p.tokens,p.chunks);
 state_layout<<<H*D*D/256,256,0,stream>>>(b.source,p.state);
 long long hs=int64_t(p.chunks)*C*D,as=int64_t(p.chunks)*C*C;int count=H*p.chunks;float one=1.f;
 if(par){
  check_cuda(cudaEventRecord(e.ev_unpack,stream));
  check_cuda(cudaStreamWaitEvent(e.side,e.ev_unpack,0));
  seq_bmm<0,true><<<dim3(1,1,count),128,0,e.side>>>(p.q,D,C*D,p.k,D,C*D,p.at,C,C*C,C,C,D,p.cum);
  seq_bmm<0,true><<<dim3(1,1,count),128,0,stream>>>(p.kb,D,C*D,p.k,D,C*D,p.ut,C,C*C,C,C,D,p.cum);
  check_cuda(cudaEventRecord(e.ev_pw,stream));
  check_cuda(cudaStreamWaitEvent(e.side,e.ev_pw,0));
  blas(cublasStrsmBatched(e.handle_side,CUBLAS_SIDE_RIGHT,CUBLAS_FILL_MODE_UPPER,CUBLAS_OP_N,CUBLAS_DIAG_UNIT,D,C,&one,(const float*const*)p.ap,C,p.kp,D,count));
  check_cuda(cudaEventRecord(e.ev_side_done,e.side));
  blas(cublasStrsmBatched(e.handle,CUBLAS_SIDE_RIGHT,CUBLAS_FILL_MODE_UPPER,CUBLAS_OP_N,CUBLAS_DIAG_UNIT,D,C,&one,(const float*const*)p.ap,C,p.up,D,count));
  check_cuda(cudaStreamWaitEvent(stream,e.ev_side_done,0));
 }else{
  seq_bmm<0,true><<<dim3(1,1,count),128,0,stream>>>(p.kb,D,C*D,p.k,D,C*D,p.ut,C,C*C,C,C,D,p.cum);
  seq_bmm<0,true><<<dim3(1,1,count),128,0,stream>>>(p.q,D,C*D,p.k,D,C*D,p.at,C,C*C,C,C,D,p.cum);
  blas(cublasStrsmBatched(e.handle,CUBLAS_SIDE_RIGHT,CUBLAS_FILL_MODE_UPPER,CUBLAS_OP_N,CUBLAS_DIAG_UNIT,D,C,&one,(const float*const*)p.ap,C,p.up,D,count));
  blas(cublasStrsmBatched(e.handle,CUBLAS_SIDE_RIGHT,CUBLAS_FILL_MODE_UPPER,CUBLAS_OP_N,CUBLAS_DIAG_UNIT,D,C,&one,(const float*const*)p.ap,C,p.kp,D,count));
 }
 for(int chunk=0;chunk<p.chunks;++chunk){
  if(par){
   check_cuda(cudaEventRecord(e.ev_state,stream));
   check_cuda(cudaStreamWaitEvent(e.side,e.ev_state,0));
   seq_bmm<1,false><<<dim3(1,2,H),128,0,e.side>>>(p.qd+chunk*C*D,D,hs,p.state,D,D*D,p.inter,D,C*D,C,D,D,nullptr);
   check_cuda(cudaEventRecord(e.ev_mm2,e.side));
   seq_bmm<1,false><<<dim3(1,2,H),128,0,stream>>>(p.kc+chunk*C*D,D,hs,p.state,D,D*D,p.pred,D,C*D,C,D,D,nullptr);
   subtract<<<H*C*D/256,256,0,stream>>>(p.u,p.pred,chunk,p.chunks);
   check_cuda(cudaEventRecord(e.ev_u,stream));
   check_cuda(cudaStreamWaitEvent(e.side,e.ev_u,0));
   seq_bmm<2,false><<<dim3(2,2,H),128,0,e.side>>>(p.kt+chunk*C*D,D,hs,p.u+chunk*C*D,D,hs,p.update,D,D*D,D,D,C,nullptr);
   check_cuda(cudaEventRecord(e.ev_side_done,e.side));
   seq_bmm<1,false><<<dim3(1,2,H),128,0,stream>>>(p.at+chunk*C*C,C,as,p.u+chunk*C*D,D,hs,p.intra,D,C*D,C,D,C,nullptr);
   check_cuda(cudaStreamWaitEvent(stream,e.ev_mm2,0));
   output<<<H*C*D/256,256,0,stream>>>(p.inter,p.intra,static_cast<T*>(b.output),p.tokens,chunk);
   check_cuda(cudaStreamWaitEvent(stream,e.ev_side_done,0));
   state_update<<<H*D*D/256,256,0,stream>>>(p.state,p.update,p.cum,chunk,p.chunks);
  }else{
   seq_bmm<1,false><<<dim3(1,2,H),128,0,stream>>>(p.kc+chunk*C*D,D,hs,p.state,D,D*D,p.pred,D,C*D,C,D,D,nullptr);
   subtract<<<H*C*D/256,256,0,stream>>>(p.u,p.pred,chunk,p.chunks);
   seq_bmm<1,false><<<dim3(1,2,H),128,0,stream>>>(p.qd+chunk*C*D,D,hs,p.state,D,D*D,p.inter,D,C*D,C,D,D,nullptr);
   seq_bmm<1,false><<<dim3(1,2,H),128,0,stream>>>(p.at+chunk*C*C,C,as,p.u+chunk*C*D,D,hs,p.intra,D,C*D,C,D,C,nullptr);
   output<<<H*C*D/256,256,0,stream>>>(p.inter,p.intra,static_cast<T*>(b.output),p.tokens,chunk);
   seq_bmm<2,false><<<dim3(2,2,H),128,0,stream>>>(p.kt+chunk*C*D,D,hs,p.u+chunk*C*D,D,hs,p.update,D,D*D,D,D,C,nullptr);
   state_update<<<H*D*D/256,256,0,stream>>>(p.state,p.update,p.cum,chunk,p.chunks);
  }
 }
 state_layout<<<H*D*D/256,256,0,stream>>>(p.state,b.state);check_cuda(cudaGetLastError());
}
}
extern "C" apxinf_status_t apxinf_gdn_chunk64_workspace_bytes(const Spec*s,uint64_t*out){if(out)*out=0;return apxinf::framework::abi_boundary([&]{require(s&&out,"null GDN chunk workspace query");validate(*s);*out=Resources(*s).bytes;});}
extern "C" apxinf_status_t apxinf_gdn_chunk64_prepare(apxinf_runtime_t runtime,const Spec*s,const Bindings*b,apxinf_gdn_chunk64_execution_t*out){if(out)*out=nullptr;return apxinf::framework::abi_boundary([&]{require(runtime&&s&&b&&out,"null GDN chunk prepare argument");validate(*s);if(runtime->compute_major!=11||runtime->compute_minor!=0)throw Failure(APXINF_STATUS_UNSUPPORTED,"GDN chunk scan currently qualified only on SM110");validate_bindings(*s,*b,Resources(*s).bytes);check_cuda(cudaSetDevice(runtime->device));auto e=std::make_unique<Execution>(runtime->device,*s,*b);prepare(*e);*out=e.release();});}
extern "C" apxinf_status_t apxinf_gdn_chunk64_enqueue(apxinf_gdn_chunk64_execution_t e){return apxinf::framework::abi_boundary([&]{require(e,"null GDN chunk execution");check_cuda(cudaSetDevice(e->device));if(e->dtype==APXINF_DTYPE_F16)enqueue<__half>(*e);else enqueue<__nv_bfloat16>(*e);});}
extern "C" apxinf_status_t apxinf_gdn_chunk64_destroy(apxinf_gdn_chunk64_execution_t e){return apxinf::framework::abi_boundary([&]{if(e){check_cuda(cudaSetDevice(e->device));delete e;}});}
