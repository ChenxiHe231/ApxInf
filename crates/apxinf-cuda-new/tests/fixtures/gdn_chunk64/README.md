These deterministic 129-token fixtures exercise three source chunks (64 + 64 +
1), two Q/K head patterns feeding four repeating V heads, decay, beta and a
nonzero, nonsymmetric initial state. Inputs are generated with integer arithmetic
and powers of two in `generate.py` and `../../gdn_chunk_scan.rs`; no checkpoint
weights or ApxInf operator produces the expected values. `manifest.json` records
complete input hashes, reference source and Torch identities and expected hashes.

The original `torch_chunk_gated_delta_rule` from Transformers 5.27.1 generated
both profiles in FP32 before the final BF16/F16 output cast. The source file SHA256
is `6e0bac4c340c90ece8ecfceb5e7ce461266c76c5ea762546377bbf83dee0d9ce`.
The generator asserts that all 32 heads repeat the first four bit for bit before
retaining four output heads `[129,4,128]` and four final-state heads `[4,128,128]`
in little-endian storage. All input values V are exactly representable in both
profiles, so their FP32 state bytes are identical.

The reference image is
`sha256:5b007cd50e065907857db278500dc7a843fcc434c2b350a8d2c80a5d3b336511`
(Torch 2.11 NV26.03, CUDA 13.2, reference cuBLAS 130300). To regenerate, put the
unmodified pinned Transformers package on `PYTHONPATH`, then run
`python generate.py --output /path/to/new-directory` on the qualified GPU.
This command creates a new directory and refuses to overwrite existing evidence.
The native acceptance run used Thor SM110, CUDA 13.0 and cuBLAS 130000; the fixture
assertions require raw output and FP32 state equality. Other hardware/library
domains need separate qualification; this is not a cross-version reproducibility
promise.

Run the maintained self-contained test through `crates/apxinf-cuda-new/test-new.sh`
with `test --release -p apxinf-cuda-new --test gdn_chunk_scan`, serially under the
board lease. Also run its test binary in a fresh process with
`CUDA_MODULE_LOADING=LAZY`, selecting
`deterministic_original_chunk64_cold_capture_and_lifetime --exact`.
The first enqueue is captured before any eager invocation. It also checks
changed-Q replay, immutable inputs, proposed-state/output guards, preparation
without touching bindings, budget/dtype/alias rejection and Graph lifetime after
all caller handles and the context are dropped.

The optional ignored test `retained_original_22_boundaries` additionally needs
`APXINF_GDN_CHUNK_GOLDENS` pointing to checkpoint-derived captures named
`{bf16,fp16}-{1,3,4,5,29,63,64,65,127,128,129}`. Each folder contains `q.f32`,
`k.f32`, `v.bin`, `g.f32`, `beta.f32`, `initial.f32`, `expected.bin`, and `state.f32`
in the public operator layouts. Run it explicitly with `--ignored --exact`;
absence of those external captures does not disable the maintained default test.
Neither test certifies whole-model quality, MTP or model performance.
