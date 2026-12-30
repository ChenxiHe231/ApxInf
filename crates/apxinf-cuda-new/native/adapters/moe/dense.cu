// Copyright 2026 ApxInf contributors. SPDX-License-Identifier: Apache-2.0
// Fixed provider; grouped GEMM from NVIDIA Edge e8a6f4b8 (Apache-2.0).
#include "../../include/apxinf_cuda/moe_dense.h"
#include "../../framework/runtime_internal.h"
#include "../../kernels/dense_moe/kernels.cuh"
#include <algorithm>
#include <memory>
#include <mutex>
using apxinf::framework::Failure;
using apxinf::framework::check_cuda;
#define CUTE_DSL_CUDA_ERROR_CHECK(error) check_cuda(error)
#include "../../kernels/dense_moe/generated/dense_moe_sm110_grouped_bf16.h"
#include "../../kernels/dense_moe/generated/dense_moe_sm110_grouped_fp16.h"
namespace {
void require(bool ok,const char* why){if(!ok)throw Failure(APXINF_STATUS_INVALID_ARGUMENT,why);}
void validate(const apxinf_moe_dense_spec_t& s){
 require(s.version==1 && (s.dtype==APXINF_DTYPE_F16 || s.dtype==APXINF_DTYPE_BF16)
   && s.tokens>=1 && s.tokens<=128 && s.experts==256 && s.top_k==8
   && s.hidden==2048 && s.intermediate==512,"unsupported dense routed MoE contract");
}
struct Layout {size_t sorted,inverse,fc1_shapes,fc1_strides,fc1_addresses,fc2_shapes,
 fc2_strides,fc2_addresses,tensor_maps,gathered,raw,activated,projected,total;};
Layout layout(const apxinf_moe_dense_spec_t& s){
 Layout l{};size_t cursor=0,r=s.tokens*8;
 auto place=[&](size_t& o,size_t bytes){o=cursor;cursor=(cursor+bytes+255)/256*256;};
 place(l.sorted,r*4);place(l.inverse,r*4);
 place(l.fc1_shapes,256*4*4);place(l.fc1_strides,256*6*4);place(l.fc1_addresses,256*3*8);
 place(l.fc2_shapes,256*4*4);place(l.fc2_strides,256*6*4);place(l.fc2_addresses,256*3*8);
 place(l.tensor_maps,256*3*128);place(l.gathered,r*2048*2);place(l.raw,r*1024*2);
 place(l.activated,r*512*2);place(l.projected,r*2048*2);l.total=cursor;return l;
}
template<class T>T* at(void* base,size_t o){return reinterpret_cast<T*>(static_cast<char*>(base)+o);}
struct Module {
 dense_moe_sm110_grouped_bf16_Kernel_Module_t bf{};
 dense_moe_sm110_grouped_fp16_Kernel_Module_t fp{};
 ~Module(){if(bf.module)(void)cudaLibraryUnload(bf.module);if(fp.module)(void)cudaLibraryUnload(fp.module);}
};
// Generated wrappers use export-global handles. One live library per export
// is shared by all executions, including Graph-retained owners.
std::shared_ptr<Module> acquire(uint32_t dtype){
 static std::mutex mutex;static std::weak_ptr<Module> cache[2];
 std::lock_guard<std::mutex> lock(mutex);auto& weak=cache[dtype==APXINF_DTYPE_F16];
 if(auto existing=weak.lock())return existing;
 auto m=std::make_shared<Module>();
 if(dtype==APXINF_DTYPE_F16)dense_moe_sm110_grouped_fp16_Kernel_Module_Load(&m->fp);
 else dense_moe_sm110_grouped_bf16_Kernel_Module_Load(&m->bf);
 weak=m;return m;
}
void validate_bindings(const apxinf_moe_dense_spec_t& s,const apxinf_moe_dense_bindings_t& b){
 require(b.input && b.expert_ids && b.expert_weights && b.gate_up_weight && b.down_weight
   && b.output && b.error_flags && b.workspace,"missing dense routed MoE binding");
 require(b.workspace_bytes>=layout(s).total,"dense routed MoE workspace is too small");
 for(auto p:{b.input,b.gate_up_weight,b.down_weight,static_cast<const void*>(b.output)})
  require(reinterpret_cast<uintptr_t>(p)%16==0,"dense routed MoE operand requires16-byte alignment");
 require(reinterpret_cast<uintptr_t>(b.workspace)%256==0,"dense routed MoE workspace requires256-byte alignment");
 for(auto p:{static_cast<const void*>(b.expert_ids),static_cast<const void*>(b.expert_weights),static_cast<const void*>(b.error_flags)})
  require(reinterpret_cast<uintptr_t>(p)%4==0,"dense routed MoE metadata requires4-byte alignment");
 struct Range {uintptr_t start;size_t bytes;};
 auto range=[](const void* p,size_t bytes){return Range{reinterpret_cast<uintptr_t>(p),bytes};};
 const Range reads[]={range(b.input,size_t(s.tokens)*2048*2),range(b.expert_ids,s.tokens*8*4),
   range(b.expert_weights,s.tokens*8*4),range(b.gate_up_weight,size_t(256)*1024*2048*2),range(b.down_weight,size_t(256)*2048*512*2)};
 const Range writes[]={range(b.output,s.tokens*2048*2),range(b.error_flags,4),range(b.workspace,b.workspace_bytes)};
 auto disjoint=[&](Range a,Range b){
  require(a.start<=UINTPTR_MAX-a.bytes && b.start<=UINTPTR_MAX-b.bytes,"dense routed MoE address overflow");
  require(a.start+a.bytes<=b.start || b.start+b.bytes<=a.start,"dense routed MoE writable storage aliases another operand");};
 for(size_t i=0;i<3;++i){for(auto r:reads)disjoint(writes[i],r);for(size_t j=0;j<i;++j)disjoint(writes[i],writes[j]);}
}
}
struct apxinf_moe_dense_execution {
 apxinf_moe_dense_spec_t spec;apxinf_moe_dense_bindings_t bindings;
 Layout workspace;std::shared_ptr<Module> module;int active_blocks;
};
extern "C" apxinf_status_t apxinf_moe_dense_workspace_size(const apxinf_moe_dense_spec_t* s,size_t* bytes){
 return apxinf::framework::abi_boundary([&]{require(s && bytes,"null dense MoE workspace argument");validate(*s);*bytes=layout(*s).total;});
}
extern "C" apxinf_status_t apxinf_moe_dense_prepare(apxinf_runtime_t runtime,
 const apxinf_moe_dense_spec_t* s,const apxinf_moe_dense_bindings_t* b,apxinf_moe_dense_execution_t* out){
 return apxinf::framework::abi_boundary([&]{
  require(out,"null dense MoE execution output");*out=nullptr;
  require(runtime && s && b,"null dense MoE preparation argument");validate(*s);validate_bindings(*s,*b);
  check_cuda(cudaSetDevice(runtime->device));int devices=0;check_cuda(cudaGetDeviceCount(&devices));
  cudaDeviceProp props{};check_cuda(cudaGetDeviceProperties(&props,runtime->device));
  if(devices!=1 || runtime->device!=0 || props.major!=11 || props.minor!=0)
   throw Failure(APXINF_STATUS_UNSUPPORTED,"dense routed MoE requires a single SM110 GPU");
  cudaStreamCaptureStatus capture;check_cuda(cudaStreamIsCapturing(static_cast<cudaStream_t>(b->stream),&capture));
  require(capture==cudaStreamCaptureStatusNone,"dense MoE preparation is forbidden during capture");
  auto e=std::make_unique<apxinf_moe_dense_execution>();e->spec=*s;e->bindings=*b;e->workspace=layout(*s);
  e->active_blocks=std::min(256,props.multiProcessorCount);require(e->active_blocks>0,"dense MoE has no active SMs");
  e->module=acquire(s->dtype);*out=e.release();
 });
}
namespace {
template<class T>void run(apxinf_moe_dense_execution& e){
 using namespace apxinf::cuda_new::dense_moe;
 auto& b=e.bindings;auto& l=e.workspace;void* w=b.workspace;const int routes=e.spec.tokens*8;
 auto stream=static_cast<cudaStream_t>(b.stream);
 Metadata fc1{at<int>(w,l.fc1_shapes),at<int>(w,l.fc1_strides),at<int64_t>(w,l.fc1_addresses)};
 Metadata fc2{at<int>(w,l.fc2_shapes),at<int>(w,l.fc2_strides),at<int64_t>(w,l.fc2_addresses)};
 auto gathered=at<T>(w,l.gathered),raw=at<T>(w,l.raw),activated=at<T>(w,l.activated),projected=at<T>(w,l.projected);
 setup<T><<<1,256,0,stream>>>(b.expert_ids,b.expert_weights,routes,at<int>(w,l.sorted),at<int>(w,l.inverse),fc1,fc2,
  gathered,static_cast<const T*>(b.gate_up_weight),static_cast<const T*>(b.down_weight),raw,activated,projected,b.error_flags);
 check_cuda(cudaGetLastError());
 gather<T><<<(routes*2048+255)/256,256,0,stream>>>(static_cast<const T*>(b.input),gathered,at<int>(w,l.sorted),routes);
 check_cuda(cudaGetLastError());
 auto grouped=[&](Metadata m,void* a,const void* weights,void* d,int n,int k){
  const int status=e.spec.dtype==APXINF_DTYPE_F16
   ?cute_dsl_dense_moe_sm110_grouped_fp16_wrapper(&e.module->fp,a,const_cast<void*>(weights),d,m.shapes,m.strides,m.addresses,at<void>(w,l.tensor_maps),routes,n,k,256,e.active_blocks,stream)
   :cute_dsl_dense_moe_sm110_grouped_bf16_wrapper(&e.module->bf,a,const_cast<void*>(weights),d,m.shapes,m.strides,m.addresses,at<void>(w,l.tensor_maps),routes,n,k,256,e.active_blocks,stream);
  if(status)throw Failure(APXINF_STATUS_PROVIDER_ERROR,"dense grouped GEMM wrapper failed");check_cuda(cudaGetLastError());
 };
 grouped(fc1,gathered,b.gate_up_weight,raw,1024,2048);
 activate<T><<<(routes*512+255)/256,256,0,stream>>>(raw,activated,routes);check_cuda(cudaGetLastError());
 grouped(fc2,activated,b.down_weight,projected,2048,512);
 combine<T><<<(e.spec.tokens*2048+255)/256,256,0,stream>>>(projected,at<int>(w,l.inverse),b.expert_ids,b.expert_weights,static_cast<T*>(b.output),b.error_flags,e.spec.tokens);
 check_cuda(cudaGetLastError());
}
}
extern "C" apxinf_status_t apxinf_moe_dense_enqueue(apxinf_moe_dense_execution_t e){
 return apxinf::framework::abi_boundary([&]{require(e,"null dense MoE execution");check_cuda(cudaSetDevice(0));
  if(e->spec.dtype==APXINF_DTYPE_F16)run<__half>(*e);else run<__nv_bfloat16>(*e);});
}
extern "C" apxinf_status_t apxinf_moe_dense_destroy(apxinf_moe_dense_execution_t e){
 return apxinf::framework::abi_boundary([&]{delete e;});
}
