#pragma once
#include "../../include/apxinf_cuda/dilated_conv.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>

namespace apxinf::cuda_new::dilated_conv {
template <typename T> __device__ float value(T x);
template <> __device__ float value(__half x) { return __half2float(x); }
template <> __device__ float value(__nv_bfloat16 x) { return __bfloat162float(x); }
template <typename T> __device__ T cast(float x);
template <> __device__ __half cast(float x) { return __float2half_rn(x); }
template <> __device__ __nv_bfloat16 cast(float x) { return __float2bfloat16_rn(x); }

template <typename T>
__global__ void kernel(const T* input, const T* history, const T* weight,
                       T* output, int64_t count, int channels) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t token = i / channels;
    const int channel = i % channels;
    float sum = 0;
    for (int tap = 0; tap < 4; ++tap) {
      const int64_t position = token - 9 + tap * 3;
      float x = position < 0 ? value(history[(position + 9) * channels + channel])
                             : value(input[position * channels + channel]);
      sum = __fmaf_rn(x, value(weight[channel * 4 + tap]), sum);
    }
    float rounded = value(cast<T>(sum));
    output[i] = cast<T>(rounded / (1.0f + expf(-rounded)));
  }
}

template <typename T>
cudaError_t launch_typed(const apxinf_dilated_conv_spec_t& s,
                         const apxinf_dilated_conv_bindings_t& b) {
  int64_t count = s.tokens * s.channels;
  int blocks = static_cast<int>(std::min<int64_t>((count + 255) / 256, 4096));
  kernel<T><<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(b.stream)>>>(
      static_cast<const T*>(b.input), static_cast<const T*>(b.history),
      static_cast<const T*>(b.weight), static_cast<T*>(b.output), count, s.channels);
  return cudaGetLastError();
}
}
