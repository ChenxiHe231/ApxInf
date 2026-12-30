// SPDX-License-Identifier: Apache-2.0
// Optional source-profile FC1 linear/SiLU/product rounding. Existing fused
// exports and FC2 remain unchanged. Included in the provider's private scope.
#pragma once
#if defined(APXINF_EDGE_NVFP4_SOURCE_ACTIVATION_AOT)
namespace source_activation {
__device__ float profile_float(__half value) {return __half2float(value);}
__device__ float profile_float(__nv_bfloat16 value) {return __bfloat162float(value);}

// The canonical QDQ divides each value in FP32. Approximate reciprocals can
// move representable midpoints across an E2M1 tie before cvt.rn packs them.
template<class T>
__global__ void quantize_routes(int routes,int hidden,const T* input,
    const int32_t* ids,const float* globals,uint32_t* fp4,uint8_t* scales) {
  for(int row=blockIdx.x;row<routes;row+=gridDim.x) {
    const float global=globals[ids[row]];
    for(int column=threadIdx.x;column<hidden/8;column+=blockDim.x) {
      const T* source=input+static_cast<int64_t>(row/8)*hidden+column*8;
      float2 values[4];float peak=0.f;
#pragma unroll
      for(int i=0;i<4;++i) {
        values[i]=make_float2(profile_float(source[2*i]),profile_float(source[2*i+1]));
        peak=fmaxf(peak,fmaxf(fabsf(values[i].x),fabsf(values[i].y)));
      }
      peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,1));
      const __nv_fp8_e4m3 sf(__fdiv_rn(__fdiv_rn(peak,6.f),global));
      const float scale=__fmul_rn(static_cast<float>(sf),global);
#pragma unroll
      for(int i=0;i<4;++i) {
        values[i].x=scale!=0.f?__fdiv_rn(values[i].x,scale):0.f;
        values[i].y=scale!=0.f?__fdiv_rn(values[i].y,scale):0.f;
      }
      fp4[static_cast<int64_t>(row)*hidden/8+column]=pack_e2m1(values);
      if((column&1)==0)scales[static_cast<int64_t>(row)*hidden/16+column/2]=sf.__x;
    }
  }
}
#define CUTE_DSL_CUDA_ERROR_CHECK(error) apxinf::framework::check_cuda(error)
#include "generated/nvfp4_moe_sm110_fc1_swiglu_n128_source_bf16.h"
#include "generated/nvfp4_moe_sm110_fc1_swiglu_n128_source_fp16.h"
#undef CUTE_DSL_CUDA_ERROR_CHECK
std::once_flag bf16_once, fp16_once;
nvfp4_moe_sm110_fc1_swiglu_n128_source_bf16_Kernel_Module_t bf16_module{};
nvfp4_moe_sm110_fc1_swiglu_n128_source_fp16_Kernel_Module_t fp16_module{};

template<auto Load, class Module>
void load_once(std::once_flag& once, Module& module, cudaStream_t stream) {
  cudaStreamCaptureStatus capture;
  apxinf::framework::check_cuda(cudaStreamIsCapturing(stream, &capture));
  std::call_once(once, [&] {
    if (capture != cudaStreamCaptureStatusNone)
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "source-profile NVFP4 activation requires preparation before capture");
    try { Load(&module); }
    catch (...) {
      if (module.module) { (void)cudaLibraryUnload(module.module); module.module=nullptr; }
      throw;
    }
  });
}
void ensure(uint32_t dtype, cudaStream_t stream) {
  if (dtype == APXINF_DTYPE_BF16)
    load_once<nvfp4_moe_sm110_fc1_swiglu_n128_source_bf16_Kernel_Module_Load>(bf16_once,bf16_module,stream);
  else if (dtype == APXINF_DTYPE_F16)
    load_once<nvfp4_moe_sm110_fc1_swiglu_n128_source_fp16_Kernel_Module_Load>(fp16_once,fp16_module,stream);
  else throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"invalid source-profile activation dtype");
}
template<class... Args> int launch(uint32_t dtype, Args... args) {
  if (dtype == APXINF_DTYPE_BF16)
    return cute_dsl_nvfp4_moe_sm110_fc1_swiglu_n128_source_bf16_wrapper(&bf16_module,args...);
  return cute_dsl_nvfp4_moe_sm110_fc1_swiglu_n128_source_fp16_wrapper(&fp16_module,args...);
}
}  // namespace source_activation
#endif
