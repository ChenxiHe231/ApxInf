#include "../../framework/runtime_internal.h"
#include "../../kernels/block_indexer/select.cuh"
#include <type_traits>

extern "C" apxinf_status_t apxinf_block_indexer_select(apxinf_runtime_t runtime,
    const apxinf_block_indexer_select_spec_t* spec,
    const apxinf_block_indexer_select_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    auto require = [](bool ok) { if (!ok) throw apxinf::framework::Failure(
        APXINF_STATUS_INVALID_ARGUMENT, "invalid block indexer selection contract"); };
    require(runtime && spec && bindings);
    const auto& s = *spec; const auto& b = *bindings;
    require(s.version == APXINF_BLOCK_INDEXER_SPEC_VERSION);
    require(s.dtype == APXINF_DTYPE_F16 || s.dtype == APXINF_DTYPE_BF16);
    require(s.rows > 0 && s.rows <= 128 && s.capacity >= s.rows && s.capacity <= 1048576);
    require(s.row_offset >= 0 && s.row_offset <= s.capacity - s.rows);
    require(s.group_limit >= 0 && s.group_limit <= (s.capacity + 3) / 4);
    require(b.query && b.compressed_cache && b.position && b.scores && b.indices && b.error_flags);
    auto stream = reinterpret_cast<cudaStream_t>(b.stream);
    auto launch = [&](auto* scalar) {
      using T = std::remove_pointer_t<decltype(scalar)>;
      return apxinf::cuda_new::block_indexer::launch_selection<T>(
          static_cast<const T*>(b.query), static_cast<const T*>(b.compressed_cache),
          b.position, b.scores, b.indices, b.error_flags, s.rows, s.capacity, s.row_offset,
          s.group_limit, stream);
    };
    auto result = s.dtype == APXINF_DTYPE_F16
        ? launch(static_cast<__half*>(nullptr)) : launch(static_cast<__nv_bfloat16*>(nullptr));
    apxinf::framework::check_cuda(result);
  });
}

extern "C" apxinf_status_t apxinf_block_indexer_rank_source(apxinf_runtime_t runtime,
    const apxinf_block_indexer_select_spec_t* spec,
    const apxinf_block_indexer_select_bindings_t* bindings, const float* dots, int64_t prefix) {
  return apxinf::framework::abi_boundary([&] {
    using namespace apxinf::cuda_new::block_indexer;
    auto require = [](bool ok) { if (!ok) throw apxinf::framework::Failure(
        APXINF_STATUS_INVALID_ARGUMENT, "invalid source block indexer ranking contract"); };
    require(runtime && spec && bindings && dots);
    const auto& s = *spec;
    const auto& b = *bindings;
    require(s.version == APXINF_BLOCK_INDEXER_SPEC_VERSION);
    require(s.rows > 0 && s.rows <= 128 && s.capacity >= s.rows && s.capacity <= 33792);
    require(s.row_offset >= 0 && s.row_offset <= s.capacity - s.rows);
    require(s.group_limit >= 0 && s.group_limit <= (s.capacity + 3) / 4);
    require(prefix >= 0 && prefix <= s.capacity - s.rows - s.row_offset);
    require(b.position && b.scores && b.indices && b.error_flags);
    const int groups = (prefix + s.row_offset + s.rows + 3) / 4;
    const int stride = (s.capacity + 3) / 4;
    auto stream = reinterpret_cast<cudaStream_t>(b.stream);
    source_head_scores<<<dim3((stride + 255) / 256, s.rows), 256, 0, stream>>>(
        dots, b.position, b.scores, s.rows, s.capacity, s.row_offset, prefix, groups);
    apxinf::framework::check_cuda(cudaGetLastError());
    select_blocks<<<s.rows, 256, 0, stream>>>(
        b.scores, b.position, b.indices, b.error_flags, s.rows, s.capacity, s.row_offset, prefix);
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}
