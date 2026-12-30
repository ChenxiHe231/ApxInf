#include "../../framework/runtime_internal.h"
#include "../../kernels/gdn/staged_prepare.cuh"
#include "../../kernels/gdn/recurrent_fp32_qk.cuh"
#include "../../kernels/gdn/source_order_scan.cuh"
#include "../../kernels/custom/gdn_ops.h"
static apxinf_status_t staged_prepare_impl(apxinf_runtime_t runtime,
    const apxinf_gdn_staged_prepare_spec_t* spec,
    const apxinf_gdn_staged_prepare_bindings_t* bindings,bool source_order){
  return apxinf::framework::abi_boundary([&]{
    auto require=[](bool ok){if(!ok)throw apxinf::framework::Failure(
        APXINF_STATUS_INVALID_ARGUMENT,"invalid staged GDN preparation contract");};
    require(runtime && spec && bindings);
    const auto& s=*spec;const auto& b=*bindings;
    require(s.version==APXINF_GDN_STAGED_PREPARE_VERSION && s.tokens>0 && s.tokens<=32768
        && (s.dtype==APXINF_DTYPE_F16 || s.dtype==APXINF_DTYPE_BF16));
    require(b.qkv && b.conv_weight && b.history && b.a && b.b && b.a_log && b.dt_bias
        && b.query && b.key && b.value && b.gate_log && b.beta && b.proposed_history);
    auto launch=[&](auto scalar) {
      using T=decltype(scalar);
      return source_order ? apxinf::cuda_new::gdn_staged::launch<T,true>(s,b)
                          : apxinf::cuda_new::gdn_staged::launch<T>(s,b);
    };
    apxinf::framework::check_cuda(s.dtype==APXINF_DTYPE_F16 ? launch(__half{}) : launch(__nv_bfloat16{}));
  });
}

extern "C" apxinf_status_t apxinf_gdn_staged_prepare(apxinf_runtime_t runtime,
    const apxinf_gdn_staged_prepare_spec_t* spec,
    const apxinf_gdn_staged_prepare_bindings_t* bindings){
  return staged_prepare_impl(runtime,spec,bindings,false);
}
extern "C" apxinf_status_t apxinf_gdn_staged_prepare_source_order(apxinf_runtime_t runtime,
    const apxinf_gdn_staged_prepare_spec_t* spec,
    const apxinf_gdn_staged_prepare_bindings_t* bindings){
  return staged_prepare_impl(runtime,spec,bindings,true);
}

static apxinf_status_t recurrent_impl(apxinf_runtime_t runtime,
    const apxinf_gdn_staged_prepare_spec_t* spec,
    const apxinf_gdn_recurrent_verify_bindings_t* bindings,bool source_order){
  return apxinf::framework::abi_boundary([&]{
    auto require=[](bool ok){if(!ok)throw apxinf::framework::Failure(
        APXINF_STATUS_INVALID_ARGUMENT,"invalid FP32 Q/K GDN verifier contract");};
    require(runtime && spec && bindings);
    const auto& s=*spec;const auto& b=*bindings;
    require(s.version==APXINF_GDN_STAGED_PREPARE_VERSION && s.tokens>=1
        && s.tokens<=(source_order && !b.checkpoints ? 32768 : 8)
        && (s.dtype==APXINF_DTYPE_F16 || s.dtype==APXINF_DTYPE_BF16));
    require(b.source && b.query && b.key && b.value && b.gate_log && b.beta
        && b.state && b.output && (source_order || b.checkpoints));
    require(reinterpret_cast<uintptr_t>(b.source)%16==0
        && reinterpret_cast<uintptr_t>(b.state)%16==0
        && (!b.checkpoints || reinterpret_cast<uintptr_t>(b.checkpoints)%16==0));
    // Validate all writable ranges, including the intentionally unused final
    // checkpoint. No destination may alias an input or another destination.
    struct Range{uintptr_t begin;size_t bytes;};
    constexpr size_t state_bytes=32*128*128*sizeof(float);
    const size_t tokens=static_cast<size_t>(s.tokens);
    const Range reads[]={{reinterpret_cast<uintptr_t>(b.source),state_bytes},
        {reinterpret_cast<uintptr_t>(b.query),tokens*2048*sizeof(float)},
        {reinterpret_cast<uintptr_t>(b.key),tokens*2048*sizeof(float)},
        {reinterpret_cast<uintptr_t>(b.value),tokens*4096*2},
        {reinterpret_cast<uintptr_t>(b.gate_log),tokens*32*sizeof(float)},
        {reinterpret_cast<uintptr_t>(b.beta),tokens*32*sizeof(float)}};
    const Range writes[]={{reinterpret_cast<uintptr_t>(b.state),state_bytes},
        {reinterpret_cast<uintptr_t>(b.output),tokens*4096*2},
        {reinterpret_cast<uintptr_t>(b.checkpoints),tokens*state_bytes}};
    auto disjoint=[&](Range a,Range b){
      require(a.begin<=UINTPTR_MAX-a.bytes && b.begin<=UINTPTR_MAX-b.bytes);
      require(a.begin+a.bytes<=b.begin || b.begin+b.bytes<=a.begin);
    };
    // Scalar source-order scan may update the committed state in place: each
    // thread reads its own 32 state elements before writing them back.
    const bool in_place = source_order && !b.checkpoints && s.tokens==1 && b.state==b.source;
    for(size_t i=0;i<(b.checkpoints ? 3u : 2u);++i){for(auto r:reads) {
        if(in_place && i==0 && r.begin==reinterpret_cast<uintptr_t>(b.source))continue;
        disjoint(writes[i],r);
      }
      for(size_t j=0;j<i;++j)disjoint(writes[i],writes[j]);}
    const auto stream=static_cast<cudaStream_t>(b.stream);
    auto launch=[&](auto scalar) {
      using T=decltype(scalar);
      using namespace apxinf::cuda_new::gdn_staged;
      if(source_order) {
        if(b.checkpoints)
          source_order_scan<T,true><<<128,128,0,stream>>>(b.query,b.key,
              static_cast<const T*>(b.value),b.gate_log,b.beta,b.source,b.state,
              static_cast<T*>(b.output),s.tokens,b.checkpoints);
        else
          source_order_scan<T><<<128,128,0,stream>>>(b.query,b.key,
              static_cast<const T*>(b.value),b.gate_log,b.beta,b.source,b.state,
              static_cast<T*>(b.output),s.tokens);
      } else verify_fp32_qk<T><<<1024,128,0,stream>>>(b,s.tokens);
    };
    if(s.dtype==APXINF_DTYPE_F16)launch(__half{});else launch(__nv_bfloat16{});
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_gdn_recurrent_verify_f32_qk(apxinf_runtime_t runtime,
    const apxinf_gdn_staged_prepare_spec_t* spec,
    const apxinf_gdn_recurrent_verify_bindings_t* bindings){
  return recurrent_impl(runtime,spec,bindings,false);
}
extern "C" apxinf_status_t apxinf_gdn_recurrent_scan_f32_qk(apxinf_runtime_t runtime,
    const apxinf_gdn_staged_prepare_spec_t* spec,
    const apxinf_gdn_recurrent_verify_bindings_t* bindings){
  return recurrent_impl(runtime,spec,bindings,true);
}

namespace apxinf::cuda_new::gdn_ops {
int gdn_recurrent_step_f32_qk(void* state,const void* q,const void* k,const void* v,
    const void* decay,const void* beta,void* output,bool fp16,cudaStream_t stream){
  auto launch=[&](auto scalar){
    using T=decltype(scalar);
    gdn_staged::recurrent_fp32_qk<T><<<1024,128,0,stream>>>(static_cast<float*>(state),
        static_cast<const float*>(q),static_cast<const float*>(k),static_cast<const T*>(v),
        static_cast<const float*>(decay),static_cast<const float*>(beta),static_cast<T*>(output));
  };
  if(fp16)launch(__half{});else launch(__nv_bfloat16{});
  return cudaGetLastError()==cudaSuccess?0:-2;
}
}
