#include "../../include/apxinf_cuda/moe_dense.h"
#include "../../framework/runtime_internal.h"
namespace {apxinf_status_t missing(){return apxinf::framework::abi_boundary([]{throw apxinf::framework::Failure(APXINF_STATUS_UNSUPPORTED,"dense routed MoE requires genuine SM110 BF16/F16 AOT artifacts");});}}
extern "C" apxinf_status_t apxinf_moe_dense_workspace_size(const apxinf_moe_dense_spec_t*,size_t*){return missing();}
extern "C" apxinf_status_t apxinf_moe_dense_prepare(apxinf_runtime_t,const apxinf_moe_dense_spec_t*,const apxinf_moe_dense_bindings_t*,apxinf_moe_dense_execution_t* out){if(out)*out=nullptr;return missing();}
extern "C" apxinf_status_t apxinf_moe_dense_enqueue(apxinf_moe_dense_execution_t){return missing();}
extern "C" apxinf_status_t apxinf_moe_dense_destroy(apxinf_moe_dense_execution_t){return APXINF_STATUS_OK;}
