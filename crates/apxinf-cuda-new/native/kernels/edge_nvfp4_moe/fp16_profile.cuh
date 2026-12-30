// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
// FP16 extension of the pinned Edge NVFP4 runner. Included inside its private
// namespace after the common layout and FC1 declarations. W4A4 bytes/scales
// are identical to the BF16 profile; activations never pass through BF16.
#pragma once
#include <cuda_fp16.h>

namespace fp16_profile {
#define CUTE_DSL_CUDA_ERROR_CHECK(error) apxinf::framework::check_cuda(error)
#include "generated/nvfp4_moe_sm110_fc2_n128_fp16.h"
#undef CUTE_DSL_CUDA_ERROR_CHECK

struct Vector {__half2 values[4];};

__device__ void quantize_row(const __half* input,int hidden,float global,
    uint32_t* fp4,uint8_t* scales) {
  const float inverse_global=1.f/fmaxf(global,kSfScaleEpsilon);
  for(int column=threadIdx.x;column<hidden/8;column+=blockDim.x) {
    const Vector packed=*reinterpret_cast<const Vector*>(input+static_cast<int64_t>(column)*8);
    float2 values[4];float peak=0.f;
#pragma unroll
    for(int i=0;i<4;++i) {
      values[i]=__half22float2(packed.values[i]);
      peak=fmaxf(peak,fmaxf(fabsf(values[i].x),fabsf(values[i].y)));
    }
    peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,1));
    const __nv_fp8_e4m3 sf(inverse_global*(peak*reciprocal_approx(6.f)));
    const float multiplier=peak!=0.f?reciprocal_approx(static_cast<float>(sf)*global):0.f;
#pragma unroll
    for(int i=0;i<4;++i) {values[i].x*=multiplier;values[i].y*=multiplier;}
    fp4[column]=pack_e2m1(values);
    if((column&1)==0)scales[column/2]=sf.__x;
  }
}

__global__ void quantize_routes(int routes,int hidden,const __half* input,
    const int32_t* ids,const float* globals,uint32_t* fp4,uint8_t* scales) {
  for(int row=blockIdx.x;row<routes;row+=gridDim.x) {
    quantize_row(input+static_cast<int64_t>(row/8)*hidden,hidden,globals[ids[row]],
        fp4+static_cast<int64_t>(row)*hidden/8,
        scales+static_cast<int64_t>(row)*hidden/16);
  }
}

__global__ void ordered_reduce(const __half* expanded,__half* output,size_t count,int hidden) {
  const size_t index=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(index>=count)return;
  const size_t token=index/hidden,column=index%hidden;
  float accumulator=__uint_as_float(0U);
#pragma unroll
  for(int slot=0;slot<8;++slot) {
    const float value=__half2float(expanded[(token*8+slot)*hidden+column]);
    float next;
    asm volatile("add.rn.f32 %0, %1, %2;":"=f"(next):"f"(accumulator),"f"(value));
    accumulator=next;
  }
  output[index]=__float2half_rn(accumulator);
}

std::once_flag module_once;
nvfp4_moe_sm110_fc2_n128_fp16_Kernel_Module_t module{};
void ensure_module(cudaStream_t stream) {
  // Preparation must execute the real path before capture. A direct first
  // call inside capture is rejected instead of lazily loading CUDA modules.
  cudaStreamCaptureStatus capture;
  apxinf::framework::check_cuda(cudaStreamIsCapturing(stream,&capture));
  if(capture!=cudaStreamCaptureStatusNone) {
    // call_once is a no-op only after successful preparation.
    std::call_once(module_once,[] {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"FP16 NVFP4 MoE must be prepared before capture");
    });
    return;
  }
  std::call_once(module_once,[] {
    ensure_fc1_module();
    try {nvfp4_moe_sm110_fc2_n128_fp16_Kernel_Module_Load(&module);}
    catch(...) {
      if(module.module) {(void)cudaLibraryUnload(module.module);module.module=nullptr;}
      throw;
    }
  });
}

void launch(const apxinf_moe_edge_nvfp4_spec_t& spec,
    const apxinf_moe_edge_nvfp4_bindings_t& bindings,
    const WorkspaceLayout& layout,const cudaDeviceProp& properties,bool source_rounded=false,
    bool source_profile=false) {
  const auto stream=reinterpret_cast<cudaStream_t>(bindings.stream);
  ensure_module(stream);
  const int routes=static_cast<int>(spec.tokens*8);
  auto* fp4=at<uint32_t>(bindings.workspace,layout.input_fp4);
  auto* scales=at<uint8_t>(bindings.workspace,layout.input_sf);
  auto* groups=at<int32_t>(bindings.workspace,layout.tile_group);
  auto* limits=at<int32_t>(bindings.workspace,layout.tile_limit);
  auto* permutation=at<int32_t>(bindings.workspace,layout.permuted_to_expanded);
  auto* tiles=at<int32_t>(bindings.workspace,layout.num_tiles);
  auto* inter=at<void>(bindings.workspace,layout.fc1_fp4);
  auto* inter_scales=at<void>(bindings.workspace,layout.fc1_sf);
  auto* expanded=at<void>(bindings.workspace,layout.expanded_bf16);
  if(uses_parallel_layout(spec.tokens)) {
    apxinf::experimental::parallel_moe_layout::launch(bindings.expert_ids,routes,layout.permuted_m,
        at<int32_t>(bindings.workspace,layout.route_block_counts),
        at<int32_t>(bindings.workspace,layout.route_ranks),
        at<int32_t>(bindings.workspace,layout.route_offsets),permutation,groups,limits,tiles,stream);
  } else {
    build_layout_kernel<<<1,256,3*spec.experts*sizeof(int32_t),stream>>>(
        bindings.expert_ids,permutation,groups,limits,tiles,routes,spec.experts,layout.permuted_m);
  }
  const int threads=std::min<int>(spec.hidden/8,512);
  const int grid=std::min(routes,properties.multiProcessorCount*4);
#if defined(APXINF_EDGE_NVFP4_SOURCE_ACTIVATION_AOT)
  if(source_rounded) {
    source_activation::quantize_routes<<<grid,threads,0,stream>>>(routes,spec.hidden,
      static_cast<const __half*>(bindings.input),bindings.expert_ids,bindings.input_global_scale,fp4,scales);
  } else
#endif
  {
  quantize_routes<<<grid,threads,0,stream>>>(routes,spec.hidden,
      static_cast<const __half*>(bindings.input),bindings.expert_ids,bindings.input_global_scale,fp4,scales);
  }
  apxinf::framework::check_cuda(cudaGetLastError());
  const int64_t expanded_elements=static_cast<int64_t>(routes)*spec.hidden;
  int result;
#if defined(APXINF_EDGE_NVFP4_SOURCE_ACTIVATION_AOT)
  if(source_rounded) {
    result=source_activation::launch(spec.dtype,
      fp4,const_cast<void*>(bindings.fc1_weight),scales,
      const_cast<void*>(bindings.fc1_scales),inter,inter_scales,expanded,expanded_elements,1,
      const_cast<float*>(bindings.fc1_alpha),const_cast<float*>(bindings.input_global_scale),
      const_cast<float*>(bindings.down_input_scale),groups,limits,permutation,tiles,routes,
      layout.permuted_m,2*static_cast<int64_t>(spec.intermediate),spec.hidden,spec.experts,
      properties.multiProcessorCount,0,stream);
  } else
#endif
  {
  result=cute_dsl_nvfp4_moe_sm110_fc1_swiglu_n128_wrapper(
      &fc1_module,fp4,const_cast<void*>(bindings.fc1_weight),scales,
      const_cast<void*>(bindings.fc1_scales),inter,inter_scales,expanded,expanded_elements,1,
      const_cast<float*>(bindings.fc1_alpha),const_cast<float*>(bindings.input_global_scale),
      const_cast<float*>(bindings.down_input_scale),groups,limits,permutation,tiles,routes,
      layout.permuted_m,2*static_cast<int64_t>(spec.intermediate),spec.hidden,spec.experts,
      properties.multiProcessorCount,0,stream);
  }
  if(result)throw Failure(APXINF_STATUS_PROVIDER_ERROR,"FP16 NVFP4 FC1 launch failed: "+std::to_string(result));
  apxinf::framework::check_cuda(cudaGetLastError());

  // FC1 has consumed input_fp4 on this serial stream. Its routes*hidden/2
  // bytes are now dead; H2048 leaves ample room for two routes*4 arrays.
  const float* fc2_route_weights = bindings.expert_weights;
  const int32_t* source_slots = nullptr;
  if (source_profile) {
    auto* slots = at<int32_t>(bindings.workspace, layout.input_fp4);
    auto* ones = reinterpret_cast<float*>(slots + routes);
    apxinf::nvfp4_moe_source::metadata<<<(routes + 255) / 256, 256, 0, stream>>>(
        bindings.expert_ids, slots, ones, routes);
    apxinf::framework::check_cuda(cudaGetLastError());
    source_slots = slots;
    fc2_route_weights = ones;
  }
  result=cute_dsl_nvfp4_moe_sm110_fc2_n128_fp16_wrapper(
      &module,inter,const_cast<void*>(bindings.fc2_weight),inter_scales,
      const_cast<void*>(bindings.fc2_scales),expanded,const_cast<float*>(bindings.fc2_alpha),
      const_cast<float*>(bindings.down_input_scale),groups,limits,permutation,tiles,
      const_cast<float*>(fc2_route_weights),layout.permuted_m,spec.hidden,spec.intermediate,
      spec.experts,routes,1,properties.multiProcessorCount,0,stream);
  if(result)throw Failure(APXINF_STATUS_PROVIDER_ERROR,"FP16 NVFP4 FC2 launch failed: "+std::to_string(result));
  apxinf::framework::check_cuda(cudaGetLastError());
  const size_t count=static_cast<size_t>(spec.tokens)*spec.hidden;
  if (source_profile) {
    apxinf::nvfp4_moe_source::combine<true><<<
        static_cast<unsigned>((count+255)/256),256,0,stream>>>(
        static_cast<const uint16_t*>(expanded),bindings.expert_weights,
        source_slots,static_cast<uint16_t*>(bindings.output),count,spec.hidden);
  } else {
    ordered_reduce<<<static_cast<unsigned>((count+255)/256),256,0,stream>>>(
        static_cast<const __half*>(expanded),static_cast<__half*>(bindings.output),count,spec.hidden);
  }
  apxinf::framework::check_cuda(cudaGetLastError());
}
}  // namespace fp16_profile
