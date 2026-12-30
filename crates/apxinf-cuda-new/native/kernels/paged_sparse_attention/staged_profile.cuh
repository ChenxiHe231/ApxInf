#pragma once
#include "metadata.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <mma.h>

#include "source_order_softmax.cuh"
#include "source_exact_profile.cuh"

namespace apxinf::cuda_new::paged_sparse_staged {
namespace wmma = nvcuda::wmma;

constexpr int kHeads = 16;
constexpr int kHeadsPerKv = 8;
constexpr int kHeadSize = 256;
constexpr int kSparseKeys = 2051;
constexpr int kTile = 16;
constexpr int kWarp = 32;

template <class T> __device__ float to_float(T x);
template <> __device__ inline float to_float(__half x) { return __half2float(x); }
template <> __device__ inline float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }
template <class T> __device__ T round_value(float x);
template <> __device__ inline __half round_value(float x) { return __float2half_rn(x); }
template <> __device__ inline __nv_bfloat16 round_value(float x) { return __float2bfloat16_rn(x); }

template <class T>
__device__ T pool_value(const T* pool, const int32_t* pages, int index,
                        int head, int col, int plane, int capacity,
                        int flat_pages, int width) {
  if (index < 0 || index >= capacity) return round_value<T>(0.f);
  const int logical_pages = (capacity + 127) / 128;
  const int page = pages[plane * logical_pages + index / 128];
  if ((!plane && (page < 0 || page >= flat_pages / 2)) ||
      (plane && (page < flat_pages / 2 || page >= flat_pages))) {
    return round_value<T>(0.f);
  }
  return pool[((int64_t(page) * 128 + index % 128) * 2 + head) * width + col];
}

template <class T, bool VectorLoads = false>
__global__ void score(const T* query, const T* pool, const int32_t* pages,
                      const int32_t* indices, T* scores, int capacity,
                      int flat_pages, int width, float scale) {
  const int token = blockIdx.z, kv = blockIdx.y, first = blockIdx.x * kTile;
  const int lane = threadIdx.x;
  const int head_base = token * kHeads + kv * kHeadsPerKv;
  const int32_t* ids = indices + token * kSparseKeys;
  if (ids[first] < 0) {
    for (int i = lane; i < kHeadsPerKv * kTile; i += kWarp) {
      const int key = first + i % kTile;
      if (key < kSparseKeys) {
        scores[(head_base + i / kTile) * kSparseKeys + key] = round_value<T>(-CUDART_INF_F);
      }
    }
    return;
  }
  __shared__ __align__(32) T a[kTile][kHeadSize];
  __shared__ __align__(32) T b[kTile][kHeadSize];
  __shared__ __align__(32) float c[kTile][kTile];
  if constexpr (VectorLoads) {
    // Each warp fills a complete 256-element row with aligned 16-byte
    // copies. Keep the shared layout and the WMMA accumulation order.
    static_assert(kWarp * sizeof(uint4) == kHeadSize * sizeof(T));
    const int col = lane * sizeof(uint4) / sizeof(T);
    const uint4 zero{};
#pragma unroll
    for (int row = 0; row < kTile; ++row) {
      const auto q = row < kHeadsPerKv
          ? *reinterpret_cast<const uint4*>(query + (head_base + row) * kHeadSize + col) : zero;
      *reinterpret_cast<uint4*>(&a[row][col]) = q;
      // The shared page map and logical index are uniform within the warp.
      // Derive the global address only after checking both.
      const int index = first + row < kSparseKeys ? ids[first + row] : -1;
      uint4 key{};
      if (index >= 0 && index < capacity) {
        const int page = pages[index / 128];
        if (page >= 0 && page < flat_pages / 2) {
          const int64_t offset = ((int64_t(page) * 128 + index % 128) * 2 + kv) * width;
          key = *reinterpret_cast<const uint4*>(pool + offset + col);
        }
      }
      *reinterpret_cast<uint4*>(&b[row][col]) = key;
    }
  } else {
    for (int i = lane; i < kTile * kHeadSize; i += kWarp) {
      const int row = i / kHeadSize, col = i % kHeadSize;
      a[row][col] = row < kHeadsPerKv ? query[(head_base + row) * kHeadSize + col] : round_value<T>(0.f);
      const int index = first + row < kSparseKeys ? ids[first + row] : -1;
      b[row][col] = pool_value(pool, pages, index, kv, col, 0, capacity, flat_pages, width);
    }
  }
  __syncwarp();
  wmma::fragment<wmma::matrix_a, kTile, kTile, kTile, T, wmma::row_major> af;
  wmma::fragment<wmma::matrix_b, kTile, kTile, kTile, T, wmma::col_major> bf;
  wmma::fragment<wmma::accumulator, kTile, kTile, kTile, float> cf;
  wmma::fill_fragment(cf, 0.f);
#pragma unroll
  for (int col = 0; col < kHeadSize; col += kTile) {
    wmma::load_matrix_sync(af, &a[0][col], kHeadSize);
    wmma::load_matrix_sync(bf, &b[0][col], kHeadSize);
    wmma::mma_sync(cf, af, bf, cf);
  }
  wmma::store_matrix_sync(&c[0][0], cf, kTile, wmma::mem_row_major);
  __syncwarp();
  for (int i = lane; i < kHeadsPerKv * kTile; i += kWarp) {
    const int head = i / kTile, key = first + i % kTile;
    if (key < kSparseKeys) {
      // The source rounds the QK dot before scaling, and rounds the score again.
      const float dot = to_float(round_value<T>(c[head][i % kTile]));
      scores[(head_base + head) * kSparseKeys + key] =
          round_value<T>(ids[key] >= 0 ? __fmul_rn(dot, scale) : -CUDART_INF_F);
    }
  }
}

template <class T>
__global__ void probabilities(const T* scores, T* probs, int rows) {
  constexpr int steps = (kSparseKeys + kWarp - 1) / kWarp;
  const int row = blockIdx.x * 4 + threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
  if (row >= rows * kHeads) return;
  float values[steps], maximum = -CUDART_INF_F;
  for (int step = 0; step < steps; ++step) {
    const int key = step * kWarp + lane;
    values[step] = key < kSparseKeys ? to_float(scores[row * kSparseKeys + key]) : -CUDART_INF_F;
    maximum = fmaxf(maximum, values[step]);
  }
  for (int delta = 16; delta; delta >>= 1) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, delta));
  }
  float sum = 0.f;
  for (int step = 0; step < steps; ++step) {
    values[step] = isfinite(maximum) ? expf(__fsub_rn(values[step], maximum)) : 0.f;
    sum = __fadd_rn(sum, values[step]);
  }
  for (int delta = 16; delta; delta >>= 1) {
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, delta));
  }
  for (int step = 0; step < steps; ++step) {
    const int key = step * kWarp + lane;
    if (key < kSparseKeys) {
      probs[row * kSparseKeys + key] = round_value<T>(sum > 0 ? values[step] / sum : 0.f);
    }
  }
}

// Stage an aligned 16-byte value fragment per lane. Invalid tile lanes
// request zero fill from a valid address; they never derive a page from -1.
template <class T>
__device__ __forceinline__ void stage_value_async(
    T* shared, const T* pool, const int32_t* pages, const int32_t* ids,
    int start, int count, int kv, int col, int capacity, int width, int lane) {
  const int slot = start + lane / 2;
  const bool valid = slot < count;
  const T* src = pool;
  if (valid) {
    const int index = ids[slot];
    const int page = pages[(capacity + 127) / 128 + index / 128];
    const int64_t base = ((int64_t(page) * 128 + index % 128) * 2 + kv) * width;
    src += base + col + (lane % 2) * 8;
  }
  const auto address = static_cast<unsigned>(__cvta_generic_to_shared(shared + lane * 8));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(address), "l"(src), "r"(valid ? 16 : 0) : "memory");
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <class T, bool Pipeline = false>
__global__ void value_product(const T* probs, const T* pool, const int32_t* pages,
                              const int32_t* indices, const int32_t* position,
                              T* output, int capacity, int flat_pages, int width,
                              int row_offset) {
  const int token = blockIdx.z, kv = blockIdx.y, first = blockIdx.x * kTile;
  const int lane = threadIdx.x;
  const int head_base = token * kHeads + kv * kHeadsPerKv;
  const int32_t* ids = indices + token * kSparseKeys;
  int count = 0;
  bool displaced = false;
  for (int i = lane; i < kSparseKeys; i += kWarp) {
    const int index = ids[i];
    if (index >= 0) {
      count = i + 1;
      displaced |= index != i;
    }
  }
  for (int delta = 16; delta; delta >>= 1) {
    count = max(count, __shfl_xor_sync(0xffffffffu, count, delta));
  }
  __shared__ __align__(32) T a[kTile][kTile];
  __shared__ __align__(32) T b[Pipeline ? 2 : 1][kTile][kTile];
  __shared__ __align__(32) float c[kTile][kTile];
  __shared__ int physical_slots[kTile];
  wmma::fragment<wmma::matrix_a, kTile, kTile, kTile, T, wmma::row_major> af;
  wmma::fragment<wmma::matrix_b, kTile, kTile, kTile, T, wmma::row_major> bf;
  wmma::fragment<wmma::accumulator, kTile, kTile, kTile, float> cf;
  wmma::fill_fragment(cf, 0.f);
  if (__any_sync(0xffffffffu, displaced)) {
    // Keep the physical 16-token reduction groups when a pruned key shifts
    // the packed positions. Empty physical tiles have no contribution.
    const int context = position[0] + row_offset + token + 1;
    for (int cursor = 0; cursor < count;) {
      const int physical = ids[cursor] / kTile * kTile;
      if (lane < kTile) physical_slots[lane] = -1;
      __syncwarp();
      const int packed = cursor + lane;
      const int index = lane < kTile && packed < count ? ids[packed] : -1;
      const bool live = index >= physical && index < physical + kTile;
      const int consumed = __popc(__ballot_sync(0xffffffffu, live));
      if (live) physical_slots[index - physical] = packed;
      __syncwarp();
      for (int i = lane; i < kTile * kTile; i += kWarp) {
        const int row = i / kTile, col = i % kTile;
        const int slot = physical_slots[col];
        a[row][col] = row < kHeadsPerKv && slot >= 0
            ? probs[(head_base + row) * kSparseKeys + slot] : round_value<T>(0.f);
        const int key = physical + row < context ? physical + row : -1;
        b[0][row][col] = pool_value(pool, pages, key, kv, first + col, 1, capacity, flat_pages, width);
      }
      __syncwarp();
      wmma::load_matrix_sync(af, &a[0][0], kTile);
      wmma::load_matrix_sync(bf, &b[0][0][0], kTile);
      wmma::mma_sync(cf, af, bf, cf);
      __syncwarp();
      cursor += consumed;
    }
  } else {
    // The compact and physical layouts are identical for a contiguous prefix.
    int buffer = 0;
    if constexpr (Pipeline) {
      if (count != 0) {
        stage_value_async(&b[0][0][0], pool, pages, ids, 0, count, kv, first, capacity, width, lane);
      }
    }
    for (int chunk = 0; chunk < count; chunk += kTile) {
      const bool next = chunk + kTile < count;
      if constexpr (Pipeline) {
        if (next) {
          stage_value_async(&b[buffer ^ 1][0][0], pool, pages, ids, chunk + kTile,
                            count, kv, first, capacity, width, lane);
        }
      }
      for (int i = lane; i < kTile * kTile; i += kWarp) {
        const int row = i / kTile, col = i % kTile;
        a[row][col] = row < kHeadsPerKv && chunk + col < count
            ? probs[(head_base + row) * kSparseKeys + chunk + col] : round_value<T>(0.f);
        if constexpr (!Pipeline) {
          const int index = chunk + row < count ? ids[chunk + row] : -1;
          b[0][row][col] = pool_value(pool, pages, index, kv, first + col, 1, capacity, flat_pages, width);
        }
      }
      if constexpr (Pipeline) {
        if (next) {
          asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
          asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
      }
      __syncwarp();
      wmma::load_matrix_sync(af, &a[0][0], kTile);
      wmma::load_matrix_sync(bf, &b[buffer][0][0], kTile);
      wmma::mma_sync(cf, af, bf, cf);
      __syncwarp();
      if constexpr (Pipeline) buffer ^= 1;
    }
  }
  wmma::store_matrix_sync(&c[0][0], cf, kTile, wmma::mem_row_major);
  __syncwarp();
  for (int i = lane; i < kHeadsPerKv * kTile; i += kWarp) {
    const int head = i / kTile, col = i % kTile;
    output[(head_base + head) * kHeadSize + first + col] = round_value<T>(c[head][col]);
  }
}

template <class T>
cudaError_t launch(const apxinf_paged_sparse_attention_spec_t& s,
                   const apxinf_paged_sparse_attention_bindings_t& b, int source_smem = 0) {
  auto stream = reinterpret_cast<cudaStream_t>(b.stream);
  auto* scores = reinterpret_cast<T*>(b.partial_output);
  auto* probs = scores + s.rows * kHeads * kSparseKeys;
  auto* pool = static_cast<const T*>(b.pool);
  // The adapter validates pages and produces packed indices before these stages.
  const dim3 score_grid((kSparseKeys + kTile - 1) / kTile, 2, s.rows);
  const bool exact=s.reserved>=3,scalar=exact&&(s.rows==1||s.reserved==4);
  const bool need_kind2=!scalar && (s.pool_width%8!=0) && (s.pool_width%2!=0) &&
      (std::is_same<T,__nv_bfloat16>::value || s.rows>=64);
  if(exact){
    namespace e=::apxinf::cuda_new::paged_sparse_source;
    if(!scalar && (s.rows % 2 == 0)) {
      const int tiles=(kSparseKeys + kTile - 1) / kTile;
      const int chunks=(tiles + e::kScoreChunk - 1) / e::kScoreChunk;
      e::scores16_pair<T><<<dim3(chunks, 2, s.rows / 2),kWarp,0,stream>>>((const T*)b.query,pool,b.pages,b.checked_indices,b.position,scores,s.rows,s.capacity,s.flat_pages,s.pool_width,s.scale,scalar);
    } else {
      e::scores16<T><<<score_grid,kWarp,0,stream>>>((const T*)b.query,pool,b.pages,b.checked_indices,b.position,scores,s.rows,s.capacity,s.flat_pages,s.pool_width,s.scale,scalar);
    }
    auto check=cudaGetLastError();if(check!=cudaSuccess)return check;
    if(need_kind2){
      e::scores8<T><<<dim3((kSparseKeys+7)/8,2,s.rows),kWarp,0,stream>>>((const T*)b.query,pool,b.pages,b.checked_indices,b.position,scores,s.rows,s.capacity,s.flat_pages,s.pool_width,s.scale,scalar);
      check=cudaGetLastError();if(check!=cudaSuccess)return check;
    }
    if(scalar){
      e::scalar_scores<T><<<(s.rows*kHeads*kSparseKeys*8+255)/256,256,0,stream>>>((const T*)b.query,pool,b.pages,b.checked_indices,b.position,scores,s.rows,s.capacity,s.flat_pages,s.pool_width,s.scale,scalar);
      check=cudaGetLastError();if(check!=cudaSuccess)return check;
    }
  }else if (s.rows == 128 || s.rows <= 4) {
    score<T, true><<<score_grid, kWarp, 0, stream>>>(
        static_cast<const T*>(b.query), pool, b.pages, b.checked_indices, scores,
        s.capacity, s.flat_pages, s.pool_width, s.scale);
  } else {
    score<T><<<score_grid, kWarp, 0, stream>>>(
        static_cast<const T*>(b.query), pool, b.pages, b.checked_indices, scores,
        s.capacity, s.flat_pages, s.pool_width, s.scale);
  }
  auto status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  if (s.reserved >= 2) {
    namespace source = ::source_order_softmax;
    auto* offsets = reinterpret_cast<unsigned short*>(probs + s.rows * kHeads * kSparseKeys);
    const int classes=source::head_schedule_classes<T>(s.rows,scalar);
    auto* slots = offsets + s.rows * classes * (source::kReferenceThreads + 1);
    source::make_schedule<T><<<s.rows*classes, source::kThreads, 0, stream>>>(
        b.checked_indices, offsets, slots, b.lengths, source_smem, s.rows, b.position, scalar);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    source::sparse<T><<<s.rows * kHeads, source::kThreads, 0, stream>>>(
        scores, b.checked_indices, offsets, slots, probs, b.lengths, s.rows, classes, b.position, scalar);
  } else {
    probabilities<T><<<(s.rows * kHeads + 3) / 4, 4 * kWarp, 0, stream>>>(scores, probs, s.rows);
  }
  status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  // Vector copies use the validated packed indices and a 256-element pool
  // stride. The single-query and 128-query profiles use the staged pipeline.
  const dim3 value_grid(kHeadSize / kTile, 2, s.rows);
  if(exact){
    namespace e=::apxinf::cuda_new::paged_sparse_source;
    if(!scalar && (s.rows % 2 == 0)) {
      e::values16_pair<T><<<dim3(1, 2, s.rows / 2),4*kWarp,0,stream>>>(probs,pool,b.pages,b.checked_indices,b.position,(T*)b.output,s.rows,s.capacity,s.flat_pages,s.pool_width,scalar);
    } else {
      e::values<T,16><<<value_grid,kWarp,0,stream>>>(probs,pool,b.pages,b.checked_indices,b.position,(T*)b.output,s.rows,s.capacity,s.flat_pages,s.pool_width,scalar);
    }
    auto check=cudaGetLastError();if(check!=cudaSuccess)return check;
    if(need_kind2){
      e::values<T,8><<<dim3(32,2,s.rows),kWarp,0,stream>>>(probs,pool,b.pages,b.checked_indices,b.position,(T*)b.output,s.rows,s.capacity,s.flat_pages,s.pool_width,scalar);
      check=cudaGetLastError();if(check!=cudaSuccess)return check;
    }
    if(scalar){
      e::scalar_values<T><<<(s.rows*kHeads*kHeadSize+127)/128,128,0,stream>>>(probs,pool,b.pages,b.checked_indices,b.position,(T*)b.output,s.rows,s.capacity,s.flat_pages,s.pool_width,scalar);
      check=cudaGetLastError();if(check!=cudaSuccess)return check;
    }
  }else if ((s.rows == 1 || s.rows == 128) && s.pool_width == kHeadSize) {
    value_product<T, true><<<value_grid, kWarp, 0, stream>>>(
        probs, pool, b.pages, b.checked_indices, b.position, static_cast<T*>(b.output),
        s.capacity, s.flat_pages, s.pool_width, s.row_offset);
  } else {
    value_product<T><<<value_grid, kWarp, 0, stream>>>(
        probs, pool, b.pages, b.checked_indices, b.position, static_cast<T*>(b.output),
        s.capacity, s.flat_pages, s.pool_width, s.row_offset);
  }
  return cudaGetLastError();
}

inline cudaError_t enqueue(const apxinf_paged_sparse_attention_spec_t& s,
                           const apxinf_paged_sparse_attention_bindings_t& b, int source_smem = 0) {
  return s.dtype == APXINF_DTYPE_F16 ? launch<__half>(s, b, source_smem)
                                    : launch<__nv_bfloat16>(s, b, source_smem);
}
}  // namespace apxinf::cuda_new::paged_sparse_staged
