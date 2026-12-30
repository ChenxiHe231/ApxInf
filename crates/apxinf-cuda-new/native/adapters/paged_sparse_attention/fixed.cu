#include "../../framework/runtime_internal.h"
#include "../../kernels/paged_sparse_attention/metadata.cuh"
#include <cmath>
#include <memory>

using apxinf::framework::Failure;
using apxinf::framework::check_cuda;

#if defined(APXINF_PAGED_SPARSE_AOT)
#include "../../kernels/paged_sparse_attention/staged_profile.cuh"
#define CUTE_DSL_CUDA_ERROR_CHECK(error) check_cuda(error)
#include "../../kernels/paged_sparse_attention/generated/cutedsl_qsa_all.h"
#undef CUTE_DSL_CUDA_ERROR_CHECK
#include "../../kernels/paged_sparse_attention/descriptors.h"
#include "../../kernels/paged_sparse_attention/module_lifetime.cuh"

namespace {
using namespace apxinf::cuda_new::sparse_aot;
using Spec=apxinf_paged_sparse_attention_spec_t;
using Bindings=apxinf_paged_sparse_attention_bindings_t;

template<class T> T bsh(const void* data,int rows) {
  return makeStridedTensor<T>(data,{1,rows,16},
      {static_cast<int64_t>(rows)*16*256,static_cast<int64_t>(16)*256});
}
template<class T> T rank1(const void* data,int length) {
  static_assert(kShapeRank<T> == 1);
  T result{};result.data=const_cast<void*>(data);result.dynamic_shapes[0]=length;
  return result;
}
template<class T> T partial(const void* data,int rows,int cols) {
  if constexpr(kShapeRank<T> == 1) return rank1<T>(data,16);
  else return makePackedTensor<T>(data,{16,rows,cols});
}

struct Kernel {
  virtual ~Kernel()=default;
  virtual void enqueue(const Spec&,const Bindings&)=0;
};

template<auto Wrapper,auto Load,auto Unload>
struct AotKernel final:Kernel {
  using Module=WrapperArgT<0,decltype(Wrapper)>;
  std::shared_ptr<Module> module;
  AotKernel():module(acquire_module_checked<Load,Module>()) {}
  void enqueue(const Spec& s,const Bindings& b) override {
    constexpr auto arity=WrapperArity<decltype(Wrapper)>::value;
    static_assert(arity==9 || arity==12,"unexpected generated QSA ABI");
    auto q=bsh<WrapperArgT<1,decltype(Wrapper)>>(b.query,s.rows);
    auto pool=makeStridedTensor<WrapperArgT<2,decltype(Wrapper)>>(b.pool,
        {static_cast<int32_t>(s.flat_pages),128,2,static_cast<int32_t>(s.pool_width)},
        {static_cast<int64_t>(128)*2*s.pool_width,2*s.pool_width,s.pool_width});
    auto pages=makePackedTensor<WrapperArgT<3,decltype(Wrapper)>>(b.pages,
        {1,2,static_cast<int32_t>((s.capacity+127)/128)});
    auto indices=makePackedTensor<WrapperArgT<4,decltype(Wrapper)>>(b.checked_indices,
        {1,static_cast<int32_t>(s.rows),2051});
    auto output=bsh<WrapperArgT<6,decltype(Wrapper)>>(b.output,s.rows);
    auto stream=reinterpret_cast<cudaStream_t>(b.stream);
    int32_t result;
    if constexpr(arity==9) {
      auto lengths=rank1<WrapperArgT<5,decltype(Wrapper)>>(b.lengths,1);
      result=Wrapper(module.get(),&q,&pool,&pages,&indices,&lengths,&output,s.scale,stream);
    } else {
      auto lengths=rank1<WrapperArgT<5,decltype(Wrapper)>>(b.lengths+4,1);
      auto partial_o=partial<WrapperArgT<7,decltype(Wrapper)>>(b.partial_output,16,256);
      auto partial_s=partial<WrapperArgT<8,decltype(Wrapper)>>(b.partial_stats,2,16);
      auto counters=rank1<WrapperArgT<9,decltype(Wrapper)>>(b.counters,2);
      result=Wrapper(module.get(),&q,&pool,&pages,&indices,&lengths,&output,
          &partial_o,&partial_s,&counters,s.scale,stream);
    }
    if(result!=0) throw Failure(APXINF_STATUS_PROVIDER_ERROR,
        "paged sparse attention AOT launch status "+std::to_string(result));
  }
};

struct StagedKernel final : Kernel {
  explicit StagedKernel(int source_smem) : source_smem(source_smem) {}
  void enqueue(const Spec& s, const Bindings& b) override {
    check_cuda(apxinf::cuda_new::paged_sparse_staged::enqueue(s, b, source_smem));
  }
  int source_smem;
};

std::unique_ptr<Kernel> make_kernel(const Spec& s, int device) {
  if (s.reserved == 1) return std::make_unique<StagedKernel>(0);
  if (s.reserved >= 2) {
    int source_smem = 0;
    check_cuda(cudaDeviceGetAttribute(&source_smem, cudaDevAttrMaxSharedMemoryPerBlock, device));
    return std::make_unique<StagedKernel>(source_smem);
  }
  if(s.rows==1) {
    if(s.dtype==APXINF_DTYPE_F16) return std::make_unique<AotKernel<
        cute_dsl_qsa_sparse_decode_d256_fp16_wrapper,
        qsa_sparse_decode_d256_fp16_Kernel_Module_Load,
        qsa_sparse_decode_d256_fp16_Kernel_Module_Unload>>();
    return std::make_unique<AotKernel<cute_dsl_qsa_sparse_decode_d256_bf16_wrapper,
        qsa_sparse_decode_d256_bf16_Kernel_Module_Load,
        qsa_sparse_decode_d256_bf16_Kernel_Module_Unload>>();
  }
  if(s.dtype==APXINF_DTYPE_F16) return std::make_unique<AotKernel<
      cute_dsl_qsa_sparse_chunk_prefill_d256_fp16_wrapper,
      qsa_sparse_chunk_prefill_d256_fp16_Kernel_Module_Load,
      qsa_sparse_chunk_prefill_d256_fp16_Kernel_Module_Unload>>();
  return std::make_unique<AotKernel<cute_dsl_qsa_sparse_chunk_prefill_d256_bf16_wrapper,
      qsa_sparse_chunk_prefill_d256_bf16_Kernel_Module_Load,
      qsa_sparse_chunk_prefill_d256_bf16_Kernel_Module_Unload>>();
}
}
#endif

struct apxinf_paged_sparse_attention_execution {
  apxinf_paged_sparse_attention_spec_t spec;
  apxinf_paged_sparse_attention_bindings_t bindings;
  int device;
#if defined(APXINF_PAGED_SPARSE_AOT)
  std::unique_ptr<Kernel> kernel;
#endif
};

extern "C" apxinf_status_t apxinf_paged_sparse_attention_prepare(apxinf_runtime_t runtime,
    const apxinf_paged_sparse_attention_spec_t* spec,
    const apxinf_paged_sparse_attention_bindings_t* bindings,
    apxinf_paged_sparse_attention_execution_t* out) {
  if(out) *out=nullptr;
  return apxinf::framework::abi_boundary([&] {
    auto require=[](bool valid) {if(!valid) throw Failure(
        APXINF_STATUS_INVALID_ARGUMENT,"invalid paged sparse attention contract");};
    require(runtime && spec && bindings && out);
    const auto& s=*spec;const auto& b=*bindings;
    require(s.version==APXINF_PAGED_SPARSE_ATTENTION_VERSION && s.reserved <= 4);
    require(s.dtype==APXINF_DTYPE_F16 || s.dtype==APXINF_DTYPE_BF16);
    require(s.reserved != 2 || (s.rows == 128 && s.row_offset == 0 && s.capacity <= 33792));
    require(s.reserved < 3 || (s.row_offset == 0 && s.capacity <= 33792));
    require(s.reserved != 4 || s.rows <= 8);
    require(s.rows>0 && s.rows<=128 && s.capacity>=s.rows && s.capacity<=1048576
        && s.row_offset>=0 && s.row_offset<=s.capacity-s.rows);
    require(s.flat_pages>0 && s.flat_pages%2==0 && s.flat_pages<=32768
        && s.flat_pages>=2*((s.capacity+127)/128)
        && s.pool_width>=256 && s.pool_width<=4096 && s.pool_width%8==0
        && std::isfinite(s.scale) && s.scale>0);
    require(b.query && b.pool && b.pages && b.indices && b.position && b.output
        && b.checked_indices && b.lengths && b.partial_output && b.partial_stats
        && b.counters && b.error_flags);
    const void* aligned_pointers[]={b.query,b.pool,static_cast<const void*>(b.pages),
        static_cast<const void*>(b.checked_indices),static_cast<const void*>(b.lengths),
        b.output,static_cast<const void*>(b.partial_output),
        static_cast<const void*>(b.partial_stats),static_cast<const void*>(b.counters)};
    for(const void* pointer:aligned_pointers)
      require(reinterpret_cast<uintptr_t>(pointer)%16==0);
    int current;check_cuda(cudaGetDevice(&current));require(current==runtime->device);
    cudaStreamCaptureStatus capture;check_cuda(cudaStreamIsCapturing(
        reinterpret_cast<cudaStream_t>(b.stream),&capture));
    require(capture==cudaStreamCaptureStatusNone);
#if defined(APXINF_PAGED_SPARSE_AOT)
    if(runtime->compute_major*10+runtime->compute_minor!=110)
      throw Failure(APXINF_STATUS_UNSUPPORTED,"paged sparse AOT requires the compiled SM110 target");
    auto execution=std::make_unique<apxinf_paged_sparse_attention_execution>();
    execution->spec=s;execution->bindings=b;execution->device=current;
    execution->kernel=make_kernel(s, current);
    *out=execution.release();
#else
    throw Failure(APXINF_STATUS_UNSUPPORTED,"paged sparse attention AOT artifacts are not compiled in");
#endif
  });
}

extern "C" apxinf_status_t apxinf_paged_sparse_attention_enqueue(
    apxinf_paged_sparse_attention_execution_t execution) {
  return apxinf::framework::abi_boundary([&] {
    if(!execution) throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"null paged sparse execution");
#if defined(APXINF_PAGED_SPARSE_AOT)
    const auto& s=execution->spec;const auto& b=execution->bindings;
    check_cuda(apxinf::cuda_new::paged_sparse_attention::prepare_metadata(s,b));
    // Invalid dynamic phases have zero query length and may leave O unwritten.
    check_cuda(cudaMemsetAsync(b.output,0,s.rows*16*256*2,
        reinterpret_cast<cudaStream_t>(b.stream)));
    execution->kernel->enqueue(s,b);
#else
    throw Failure(APXINF_STATUS_UNSUPPORTED,"paged sparse attention AOT is unavailable");
#endif
  });
}

extern "C" apxinf_status_t apxinf_paged_sparse_attention_destroy(
    apxinf_paged_sparse_attention_execution_t execution) {
  return apxinf::framework::abi_boundary([&] {
    if(!execution) return;
    int previous;check_cuda(cudaGetDevice(&previous));
    check_cuda(cudaSetDevice(execution->device));
    delete execution;
    check_cuda(cudaSetDevice(previous));
  });
}
