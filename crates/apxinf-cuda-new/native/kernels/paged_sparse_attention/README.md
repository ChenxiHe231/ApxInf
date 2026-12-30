# Paged sparse GQA AOT provider

The descriptor helpers and generated wrapper calling convention derive from
NVIDIA TensorRT-Edge-LLM, Apache-2.0, exact revision
`e8a6f4b8a5f220d283e436429878396778da2239`:
`cpp/kernels/contextAttentionKernels/cuteDslTensorDescriptors.h`,
`cpp/kernels/qsaAttention/cuteDslQsaSparseRunner.cpp`, and
`kernelSrcs/qsa_cutedsl/qsa_sparse_gqa.py`.

ApxInf removes TensorRT dependencies. Each prepared execution owns its fixed
bindings/scratch and shares a preloaded library with other live executions of
the same AOT export. CUDA Graph retention keeps that ownership alive. A weak
cache releases the library after the last owner, allowing a later reload. Metadata validates
packed causal indices and independent page planes on GPU before a gather.
The provider never compiles or loads a module during enqueue.

The fixed geometry is Q16/KV2/D256, page size128, packed index width2051,
BF16/F16, query tiles1–128, split-K decode8 with16 partial slots. The four AOT
exports are the upstream paged chunk-prefill and decode, for both dtypes.
The actual generated headers are in `generated/`; the matching static archive
is in `aot/aarch64-sm110-cuda12/`. Its SHA256 is
`558888b1e56d58e96f3ba438f11a7b82f146eeef546e0d12dcbcd93becfeaff1`.
Generated with CuTeDSL4.8.0/cu12 on Thor-1, these exports passed ten original
eager-GQA fixtures in BF16/FP16, including32K past, paged planes, Graph and
changed inputs. The previous independent-module loader passed that matrix and
complete-layer references, but a subsequent peer-destruction probe exposed an
invalid global handle (launch status400). The shared owner specifically fixes
that supported sequential scenario. It has32 host failure/lifetime checks;
its ten-case native peer-destruction/reload matrix, public Graph lifetime
regression and six complete QSA-layer fixtures now pass. These remain
component gates, not whole-model or performance acceptance. Missing artifacts return explicit unsupported;
that build does not provide a completed Qwen4 deployment path.

`generate_sm110_aot.sh` rebuilds candidates from the exact upstream revision
and an existing4.8.0 CUDA12 environment, with one compiler worker. Supply
`EDGE_LLM_ROOT`, `CUTE_DSL_VENV` and `AOT_OUTPUT_DIR`. On shared Thor boards,
invoke it through the normal disk/BoardLease guard; do not install or replace
artifacts in an active checkout. Validate candidate hashes, native numerical
and Graph results before promoting them.

Generated loader CUDA errors stop preparation immediately. A partially
published library is unloaded before the original error crosses the C ABI;
destruction is nonthrowing and does not unload an empty handle. Host fault
injection through the four exact generated loaders covers init, device-count,
device-load and cleanup failures. This checks failure control flow only;
normal GPU module loading, numerical output and Graph replay remain separate
acceptance gates.

The generated wrapper does not use its Module argument when launching. Its
loader initializes export-global kernel handles for all visible devices. Loading
independent libraries per prepared execution overwrites those globals, and
unloading a newer peer leaves the older execution unusable. Module sharing is
therefore per export across the process, not per request or per query tile.
The preparation mutex is absent from enqueue.
