#include "../../framework/runtime_internal.h"
#include "../../kernels/embedding/ngram_hash.cuh"
#include <climits>
extern "C" apxinf_status_t apxinf_ngram_hash_launch(apxinf_runtime_t runtime,
    const apxinf_ngram_hash_spec_t* spec, const apxinf_ngram_hash_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    auto require=[](bool ok){if(!ok)throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,"invalid ngram hash contract");};
    require(runtime && spec && bindings);
    const auto& s=*spec; const auto& b=*bindings;
    require(s.version==APXINF_NGRAM_HASH_SPEC_VERSION && s.reserved==0 && s.ngram_size>=2 && s.ngram_size<=8 && s.heads_per_ngram>=1 && s.heads_per_ngram<=16);
    require(s.token_vocab_size>=2 && s.token_vocab_size<=INT_MAX && s.eos_token_id>=0 && static_cast<uint32_t>(s.eos_token_id)<s.token_vocab_size);
    require(s.tokens>0 && s.tokens<=INT_MAX/((s.ngram_size-1)*s.heads_per_ngram) && s.table_rows>0 && s.table_rows<=INT_MAX);
    require(b.tokens && b.previous_context && b.multipliers && b.vocab_sizes && b.offsets && b.indices && b.context_after && b.error_flags);
    apxinf::framework::check_cuda(apxinf::cuda_new::ngram_hash::launch(s,b));
  });
}
