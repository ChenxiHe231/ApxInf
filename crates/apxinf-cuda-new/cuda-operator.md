# CUDA L3 Operator Catalog

This document lists the model-independent L3 semantics currently exposed by `apxinf-cuda-new`. Model code must match the complete mathematical semantic and tensor contract, not only the operator name. If no interface matches completely, record an operator gap and follow [`doc/adding-new-kernels.md`](../../doc/adding-new-kernels.md).

This document describes only public contracts and does not promise a specific provider, candidate, or autotune winner. The tunable operators listed here support eager execution and `prepare_with_session` → capture → replay. Fixed model-building kernels are not required to own a session or a graph; the surrounding model/phase captures their direct stream enqueues.

## Shared Constraints

- Input, output, bias, and scale tensors must reside on the CUDA device of the current `CudaContext`.
- Tensors use contiguous row-major layout; output storage must not overlap read-only inputs.
- Shapes must be nonempty, and dimensions passed to the native layer must not exceed `i32::MAX`.
- Policy fields such as workspace, graph-safe, and deterministic affect only candidate eligibility and the recipe; they do not change the L3 mathematical semantic.
- `l3-operator` comments are machine-readable markers. A unit test compares them with the Rust semantic metadata registered by each operator family to ensure that every public semantic appears exactly once; a new family must be added to that set.

## Representation Conversion

`ops::quantization(ctx, QuantizationArgs)` also owns shape-preserving representation conversions used between L3 operators. `CastF16ToBf16` converts F16 to BF16 and `CastBf16ToF32` converts BF16 to F32; both require identical nonempty input/output shapes and distinct device buffers. The latter is the standard boundary for a BF16 backbone feeding an FP32 readout GEMM.

`CastF32ToF16` and `CastF16ToF32` provide direct FP16 representation
boundaries. F32-to-F16 uses IEEE round-to-nearest-even; expansion preserves
finite FP16 values, signed zero and infinity exactly. Both require identical
nonempty input/output shapes and distinct buffers, with no enqueue allocation.

`embedding_gather` accepts matching F32/BF16/F16 tables and outputs with I32
indices. FP16 row copies preserve their original bits, including values that
cannot be represented in BF16; no conversion through BF16 occurs.

## Shared GEMM Contract

GEMM uses `A=[M,K]` and a weight whose physical interpretation is carried by
`GemmWeightLayout`: `Kn` stores `B=[K,N]`, `OutputMajor` stores the same logical
weight as `[N,K]`, and `GateUpPairs` stores the paired gate/up encoding accepted
only by `gemm_swiglu`. `alpha` applies to the projection, and the final result is
divided by a finite positive `output_scale`. `projection(A,B)` interprets inputs
according to the following quantization contract:

- `None`: A/B have the same dtype, which is neither E4M3 nor INT8.
- `Fp8UnitScale`: A/B are both E4M3 tensors with the expected scaling already applied.
- `Fp8`: A/B are both E4M3; FP32 `row_scales=[M]` and `channel_scales=[N]` dequantize rows of A and columns of B, respectively.
- `W8A8`: A/B are both INT8 and use FP32 row/channel scales with the same shapes; output is BF16, `K <= 131071`, and the mode applies only to `gemm` and `gemm_bias`.

`RepackedWeight::upload_row_channel(ctx, host_weight)` accepts canonical CPU INT8
`[K,N]` storage and returns the device tensor together with its shared layout
state. It uploads fixed NK bytes when the compiled device backend supports the
row/channel W8A8 contract, otherwise canonical bytes. This choice is independent
of M and occurs before prepare; only one device representation is allocated.
Attach the returned state to every consumer, including vendor fallback paths.
The tensor retains its logical `[K,N]` shape and must not be read as canonical
storage after upload. Channel scales retain their original output-channel order.
- `BlockScaledWeight`: BF16 A `[M,K]`, output-major E2M1 B `[N,K/2]`, row-major E4M3 block scales `[N,K/16]`, device F32 global scale `[1]`, BF16 output. No activation quantization. The global scale multiplies the complete FP32 dot, followed by `alpha` and division by `output_scale`, then one BF16 rounding. The canonical zero-workspace SIMT candidate supports SM101/SM110, positive M, N multiples of 128 and K multiples of 64. All pointers and scale storage are retained by the ordinary GEMM Execution/session/Graph lifecycle.
- `Nvfp4`: A/B are both packed FP4 (`DType::E2M1Pair`, two E2M1 values per byte, low nibble first) with one unsigned-E4M3 scale per `block_size` elements along K. Output is BF16, `K` is a multiple of `block_size`, and the mode applies only to `gemm`.

`Nvfp4` uses operand storage different from the canonical `A=[M,K]`, `B=[K,N]`: both operands are K-packed, so `A` is stored `[M, K/2]` and `B` is stored `[N, K/2]`. That is the orientation a ModelOpt checkpoint already uses and the one the block-scaled kernel consumes, so requiring the usual layout would force a transpose that buys nothing. Any per-tensor scale a checkpoint carries alongside the block scales (ModelOpt's `weight_scale_2` and `input_scale`) multiplies the whole projection and therefore belongs in `alpha`, which also keeps it out of the tuning key.

`GemmArgs::weight_only_block_quantized(a, weight, block_scales, global_scale, out)`
constructs the `BlockScaledWeight` description; the public execution call remains
`ops::gemm(ctx, args)`. It accepts checkpoint-order weights and scales, without
caller-side tile packing. The provider selects private row tiles and decodes
weight blocks as they are read. A recipe miss with fallback allowed uses this
format-specific baseline, without persisting it as a tuned winner.

Static checkpoint consumers can instead prepare weights once with
`PreparedBlockScaledWeight::from_checkpoint(ctx, codes, block_scales, budget)`
and construct `GemmArgs::prepared_weight_only(a, prepared, global_scale, out)`.
The compute entry remains `ops::gemm`; packing and kernel selection belong to
the backend. Preparation accepts CPU checkpoint-order tensors, retains one
compressed `9*N*K/16`-byte representation, and checks the explicit budget before
packing/allocation. Clones and complete 128-row slices share storage. Tensor
extents remain logical `[N,K/2]` and `[N,K/16]`; their physical encoding is opaque.
The prepared candidates require SM101/SM110, N divisible by 128, K divisible by
64, unit `alpha` and unit `output_scale`. Stage All handles M=1/N=248320/K=2048;
WMMA handles M=4 at the same N/K; other prepared shapes use tiled SIMT with
internal row decomposition. All retain BF16 activations and use zero launch
workspace. Global scale is supplied live at each call. Ordinary execution,
session and Graph leases retain the code/scale allocations, including after
the caller drops the prepared-weight handle. Canonical mutable weights and
scales continue to use `weight_only_block_quantized`.

For `Nvfp4` (both operands quantized), block-scale tensors must be in the layout the candidate reads, which is **not** a plain `[rows, K/block_size]` array. Build them once with `ops::pack_block_scales` into a buffer sized by `ops::block_scale_buffer_bytes`; the layout depends only on `block_size`, so the result stays valid when the autotuner selects a different configuration.

Quantization occurs before the API call; the current L3 contract does not include dynamic quantization. At least one registered candidate must still support the concrete spec.

<!-- l3-operator:gemm -->
### `gemm`

| Item | Contract |
| --- | --- |
| Rust API | `ops::gemm(ctx, GemmArgs)` |
| Inputs | `A=[M,K]`, logical `B=[K,N]`; `GemmWeightLayout` records canonical `[K,N]`, checkpoint `[N,K]`, opaque prepared NVFP4, or the semantic-specific gate/up-pair encoding; supports `None`, `Fp8UnitScale`, `Fp8`, `W8A8`, `BlockScaledWeight`, and `Nvfp4` (whose operands are stored `A=[M,K/2]`, `B=[N,K/2]`) |
| Output | `Y=[M,N]` |
| Mathematical semantic | `Y = alpha * projection(A,B) / output_scale` |
| Constraints | W8A8 and NVFP4 output must be BF16; `WeightVersion` may declare immutable weights and allow prepare to cache an internal prepacked copy; `RepackedWeight` commits a model-owned layout in place; `PreparedBlockScaledWeight` owns budgeted compressed code/scale storage shared by executions; packing temporaries belong to preparation, never Execution |
| Numerical policy | `GemmNumerics::Default`, or `LegacyCublas` for the established unit-scale canonical BF16 reduction path; the model still calls `gemm` |
| Reference test | `gemm_all_candidates_match_torch`, `nvfp4_all_candidates_match_reference`, `weight_only_gemm_all_candidates_recipes_and_dynamic_scale`, `prepared_weight_only_full_head_candidates_and_lifetime` |

Plain BF16/FP32 GEMM also enumerates CUDA 13 cuBLASLt configurations
72–79: algorithm 66, 128x224 tile, 64xAUTO stages, 2x1x1 cluster, custom
options 0–7. Preparation checks library capability, actual descriptor legality,
alignment, and workspace before allocating provider resources. Configurations
0–71 retain their existing meaning; selection uses the ordinary fingerprint
and autotuner, with no model-specific dispatch.

<!-- l3-operator:gemm_bias -->
### `gemm_bias`

| Item | Contract |
| --- | --- |
| Rust API | `ops::gemm_bias(ctx, GemmBiasArgs { gemm, bias })` |
| Inputs | `A=[M,K]`, logical `B=[K,N]`, `bias=[N]`; plain BF16 checkpoint weights may use physical `[N,K]`; supports the applicable shared GEMM quantization contracts |
| Output | `Y=[M,N]` |
| Mathematical semantic | `Y = (alpha * projection(A,B) + bias) / output_scale`, with bias broadcast across M |
| Constraints | bias dtype matches the projection dtype; W8A8 output must be BF16 |
| Reference test | `gemm_bias_all_candidates_match_torch`, `gemm_bias_accepts_output_major_checkpoint_weights_and_replays` |

`GemmNumerics::PairwiseBf16Odd` requires unit-scale, unquantized BF16 output-major
GEMM+bias, F32 accumulation and even K. Projection-sized M>=128/N>=1024/K>=1024
uses 32x64 tiles, retaining the ordered pair reduction and final F32 bias/BF16
boundary. A predicated three-directed-add helper is shared with tiled staged
attention. This adds no persistent allocation; the wide CTA uses 24960 shared
bytes. Cancellation, partial M/N/K tiles, readonly inputs, guards and Graph
replay are checked by
`ordered_wide_projection_keeps_cancellation_partial_tiles_and_graph_guards`.

<!-- l3-operator:gemm_bias_residual -->
### `gemm_bias_residual`

| Item | Contract |
| --- | --- |
| Rust API | `ops::gemm_bias_residual(ctx, GemmBiasResidualArgs { gemm, bias, residual })` |
| Inputs | `A=[M,K]`, `B=[K,N]`, optional `bias=[N]`, `residual=[M,N]`; supports `Fp8UnitScale` only |
| Output | `Y=[M,N]` |
| Mathematical semantic | `Y = alpha * projection(A,B) + bias + residual`, with bias broadcast across M |
| Constraints | Requires unit-scale FP8 inputs and F16 output; bias and residual dtypes match the projection dtype; the residual must not alias the output |
| Reference test | `zero_weight_language_layer_is_residual_identity` (model-level; candidate parity is covered by the tuner's capture-replay output validation) |

<!-- l3-operator:gemm_bias_gelu -->
### `gemm_bias_gelu`

| Item | Contract |
| --- | --- |
| Rust API | `ops::gemm_bias_gelu(ctx, GemmBiasGeluArgs { gemm, bias })` |
| Inputs | `A=[M,K]`, `B=[K,N]`, `bias=[N]`; supports `None`, `Fp8UnitScale`, and `Fp8` |
| Output | `Y=[M,N]` |
| Mathematical semantic | `Y = GELU_tanh(alpha * projection(A,B) + bias) / output_scale` |
| Constraints | bias dtype matches the projection dtype; GELU uses the Torch reference's tanh approximation; W8A8 is unsupported |
| Reference test | `gemm_bias_gelu_all_candidates_match_torch` |

<!-- l3-operator:gemm_geglu -->
### `gemm_geglu`

| Item | Contract |
| --- | --- |
| Rust API | `ops::gemm_geglu(ctx, GemmGegluArgs { gemm })` |
| Inputs | `A=[M,K]`, `B=[K,2N]`; the first N columns of B are `B_gate`, and the last N columns are `B_up`; supports `None` and `Fp8UnitScale` |
| Output | `Y=[M,N]` |
| Mathematical semantic | `Y = GELU_tanh(alpha*(A@B_gate)) * (alpha*(A@B_up)) / output_scale` |
| Constraints | The second dimension of B is even; FP8 with row/channel scales and W8A8 are unsupported; candidate-specific packing may occur only internally |
| FP8 candidates | Vendor decomposition (FP16 projection for E4M3 output); dual-GeGLU at M522/M533; SM100-family split-GeGLU at M778, 2N32768, K2048; eligible decomposed candidates remain available to autotune |
| Reference tests | `gemm_geglu_all_candidates_match_torch`, `gemm_geglu_three_view_all_candidates_match_torch` (unit/non-unit scales, eager/graph) |

<!-- l3-operator:gemm_swiglu -->
### `gemm_swiglu`

| Item | Contract |
| --- | --- |
| Rust API | `ops::gemm_swiglu(ctx, GemmSwiGluArgs { gemm })` |
| Inputs | BF16 `A=[M,K]`, `B=[K,2N]`; `GemmWeightLayout::GateUpPairs { pair_width }` describes the paired gate/up column encoding |
| Output | BF16 `Y=[M,N]` |
| Mathematical semantic | rounded `SiLU(A@B_gate) * (A@B_up)` for each 256-column pair |
| Constraints | `2N` is divisible by 512; scales are unit; provider padding is private and never changes the output shape |
| Candidates | cuBLAS fallback, cuBLASLt, and fixed SM110 CUTLASS at M3387/N9216/K2560 |

## Shared Attention Contract

Attention computes `softmax(mask(scale * (Q @ K^T))) @ V`. Q/K/V have the same dtype, and `scale` is finite and positive with a default of `1/sqrt(head_dim)`. Dense and KV-cache support MHA, GQA, and MQA and require `query_heads % kv_heads == 0`.

<!-- l3-operator:attention -->
### `attention`

| Item | Contract |
| --- | --- |
| Rust API | `ops::attention(ctx, AttentionArgs)` |
| Inputs | `Q=[B,Tq,Hq,D]`, `K/V=[B,Tk,Hkv,D]`; Q/K/V share F16 or BF16 dtype; mask is `None` or `Causal` |
| Output | `Y=[B,Tq,Hq,D]`; ordinary output uses the input dtype, and F16 input may also be written as E4M3 |
| Mathematical semantic | dense scaled dot-product attention |
| Constraints | Causal requires `Tk>=Tq`, with queries aligned to the final positions of the key sequence; ordinary output requires `output_scale=1`; E4M3 stores `round_to_e4m3(attention/output_scale)` |
| Reference test | `attention_all_candidates_match_reference` |

The BF16 custom fallback parallelizes score generation for noncausal,
single-head, 384-dimensional inputs with at least 128 query/key tokens and
contiguous K/V rows, without dynamic decode metadata. It tiles K through shared
memory while preserving each dot-product accumulation order, then performs the
reference serial softmax reduction. It uses the existing probability workspace;
other shapes/masks keep the original path. `attention_wide_head.rs` covers a
nontrivial scale, batched tail tiles, CPU reference, and captured storage lifetime.
Kernel changes invalidate old recipes through the attention build fingerprint.

The BF16 D128 dense contract also exposes a persistent CUTLASS FMHA candidate
(provider 3, implementation 2, configuration 0). It preserves BF16 products and
FP32 softmax, uses a 200/64/48 register split, and omits unused inference LSE.
It requires the same 16-byte binding alignment and SM100-family capability as
the original candidate, with zero workspace. Kernel initialization happens in
preparation before Graph capture. Normal reference-gated tuning selects between
candidates; the original implementation remains available. The register variant
has a distinct scheduler/kernel type and translation unit to isolate its policy.
Derived persistent scheduler types retain the persistent shared-memory layout;
its mainloop and epilogue storage must not alias across scheduled tiles.

The existing CUTLASS FMHA candidate also covers BF16 noncausal dense attention
with B=1, Tq=1764, Tk in {512,1764}, Hq=Hkv=16 and D=128, under flexible
numerics and 16-byte binding alignment. Residual key masking excludes padding
from softmax when Tk is not a multiple of 128. Its existing 256x256, D72 domain
is retained. Provider selection stays inside the native registry and autotuner;
models do not select CUTLASS. The real-shape all-candidate reference test covers
non-default scale, nonuniform scores, uniform scores and graph capture/replay.

<!-- l3-operator:kv_cache_attention -->
### `kv_cache_attention`

| Item | Contract |
| --- | --- |
| Rust API | `ops::kv_cache_attention(ctx, KvCacheAttentionArgs)` |
| Inputs | `Q=[B,Tq,Hq,D]`, `K_cache/V_cache=[B,key_capacity,Hkv,D]`; all share F16 or BF16 dtype; mask is `None` or `Causal`; one model-owned `KvCacheDecodeMeta` supplies `[valid_key_tokens, query_start]` from a fixed device-visible address |
| Output | `Y=[B,Tq,Hq,D]`, with the same dtype as the inputs |
| Mathematical semantic | scaled dot-product attention from the query to the first `valid_key_tokens` rows of the cache |
| Constraints | `0<valid_key_tokens<=key_capacity`; when causal, token i is at `query_start+i`, and `query_start+Tq<=valid_key_tokens` is required |
| Graph/tuning identity | For dynamic decode, `key_tokens` in the Spec equals fixed `key_capacity`; exact valid length and query position live only in `decode_meta`, so one execution and graph cover all positions within capacity |
| Reference test | `kv_cache_attention_all_candidates_match_reference` |

<!-- l3-operator:segmented_attention -->
### `segmented_attention`

| Item | Contract |
| --- | --- |
| Rust API | `ops::segmented_attention(ctx, SegmentedAttentionArgs)` |
| Inputs | Q/K/V are all `[total_tokens,H,D]` with the same dtype (F16 or BF16); device U32 offsets match the contents of `host_offsets` |
| Output | `Y=[total_tokens,H,D]`, with the same dtype as the inputs |
| Mathematical semantic | independent non-causal self-attention for each segment of a packed token sequence |
| Constraints | offsets contain at least two elements, are monotonically nondecreasing, begin at 0, and end at `total_tokens`; empty segments are allowed; causal and differing Q/KV head counts are unsupported |
| Reference test | `segmented_attention_all_candidates_match_reference` |

`AttentionNumerics::StagedBf16` preserves ordered pair products/round-to-odd
updates, BF16 QK/scaling/probability boundaries and the four-lane SLEEF softmax
sum. Its tiled configuration reuses 128 query rows at a time, requiring
`segments * heads * 128 * max_segment_tokens * 4` native workspace bytes.
It supports total tokens up to4096, maximum segment length128..4096 and head
dimension1..256. The policy rejects this configuration before allocation when
the resource limit is too small; the zero-workspace configuration remains a
valid implementation of the same numerics. Scratch belongs to the prepared
execution, including capture retention, and is freed when that execution drops.
The resource/Graph regression test is
`gpu_staged_tiled_exact_dispatch_graph_and_workspace_release`.

## Routed MoE Building Blocks

`fused_routed_moe` accepts matching BF16 or FP16 input/output tensors and
keeps NVFP4 W4A4 expert bytes/scales. FP16 requires its matching FC2 AOT
header/archive and supports only SM110 E256/top8/H2048/I512, T1..32768.
It quantizes FP16 directly, rounds each weighted route to FP16 and performs
the ordered eight-route FP32 sum before FP16 output. The workspace sizing
is profile-independent. A warm real execution must precede capture.
FP16 deployment acceptance is separate from the existing BF16 evidence.

`PreparedRoutedMoe` binds fixed input/output, routing and expert tensors and
owns its private workspace. Construction preloads native profile modules
without reading route IDs or executing model data. `enqueue(ctx)` requires
the original device/stream and records the complete storage owner for Graph
retention. Construction is forbidden during capture/hot session traversal.
The public constant-reference test also compares direct and prepared replay
after dropping the prepared handle and all input/weight tensor bindings.

`PreparedRoutedMoe::new_source_activation` selects profile-rounded FC1
linear/SiLU/product boundaries and canonical group16 activation QDQ, with
matching BF16/FP16 input/output. Input and intermediate quantization preserve
nearest-even midpoint decisions using FP32 RN division. FC2/combine keep the
provider's existing arithmetic. This explicit path requires its separate real
SM110 AOT artifacts; `source_activation_available()` reports compiled presence.
Missing coverage returns unsupported without substituting fused-F32 FC1.

`PreparedRoutedMoe::new_source_profile` additionally rounds the unweighted
FC2 output to the input dtype, rounds each route product, and rounds each
partial sum in ascending expert-ID order. It uses the same source-activation
AOT coverage and workspace size. Metadata reuses input-quantization storage
after FC1 consumes it on the same stream; enqueue adds no allocation or JIT.
BF16/FP16 public tests at T1/129 distinguish expert order, per-step rounding
and the deployment dtype exactly. Nonconstant composed references and first
Graph capture/lifetime checks pass on Thor-1 with native CUDA13.0. The new
profile's CUDA13.2 direct-store branch has not yet been validated. These are
operator correctness results, not complete-model quality or speed acceptance.


Routed-MoE execution keeps router selection and expert data movement on the
CUDA stream. `routed_moe_route_topk` maps `[tokens, experts]` BF16/F16/F32
logits to token-major I32 IDs and F32 weights with deterministic lower-ID tie
breaks and selected-weight renormalization. `routed_moe_add_shared` computes
`routed + sigmoid(shared_gate) * shared` in BF16.

`routed_moe_route_topk_source_order` is a separate normalized 256-expert,
top-8 entry. It uses FP32 32-lane/eight-item softmax reduction and the
8-lane XOR selected-probability sum before division. Output weights remain
FP32; callers retain control of profile casts. Equal logits select the lower
expert ID first. This specifies the API tie policy rather than promising
PyTorch's arbitrary equal-value `topk` slot order. It accepts BF16/F16/F32
logits and rejects other geometries or `renormalize=false`. It allocates no
scratch and supports capture. The existing routing entries retain their
original expert-order reduction.


`edge_bf16_decode_moe(ctx, EdgeBf16DecodeMoeArgs)` is the fixed one-token
BF16 routed-expert building block used by Qwen3.5 MTP on Thor. It accepts
`input=[1,H]`, IDs/weights `[1,K]`, BF16 FC1 `[E,2I,H]` in 64-row
`[up,gate]` interleaving, and BF16 FC2 `[E,H,I]`; it returns the weighted
routed contribution `[1,H]`. The semantic is grouped BF16 GEMM with FP32
accumulation, BF16 FC1 materialization, SwiGLU, BF16 FC2 materialization, and
F32-weighted BF16 output reduction. The caller owns a preallocated workspace
and adds the shared expert separately. The SM110 TensorRT-Edge-LLM provider is
prepared when the workspace is queried; enqueue performs no allocation,
selection, module loading, device query, or synchronization. Unsupported
builds expose the same ABI through an explicit unsupported stub.

## Testing Responsibilities

The catalog test ensures only that semantics are neither missing nor duplicated; it cannot validate the written contracts. A new L3 semantic must also add a semantic test to `src/ops/tests/l3_behavior.rs` and an independent-reference all-candidate numerical test to `src/ops/tests/precision/precision.rs`.

Tests must run through `crates/apxinf-cuda-new/test-new.sh`; a normal `cargo test` from the repository root does not automatically test this crate.

The translated fixed-shape implementations are not separate model APIs.
D256 attention and the 624/2200 vision schedule are candidates in the existing
Attention registries. BF16 SwiGLU is the GEMM semantic above. First-prefill GDN
is `ops::gdn_first_prefill`; it owns both the fixed SM110 launch and the generic
decomposition, so candidate misses never escape to model code.
<!-- l3-operator:Conv3d -->
### Conv3d

`PreparedConv3d::new(ctx, Conv3dArgs)` binds a BF16 cross-correlation with FP32
accumulation and BF16 output rounding. Contiguous input, optional preceding
history and output use THWC; immutable weights use `[KT*KH*KW*Cin,Cout]`.
`Unfold3dGeometry` supplies kernel, stride and independent before/after zero
padding. Bias is a separate operation after convolution output rounding.
Output may not overlap input, history or weight. Weights must remain unchanged
through the execution/graph lifetime; input and history contents may change.

`PreparedConv3d::with_policy` adds optional online tuning and exact recipe
persistence through `Conv3dPolicy`; `new` defaults to no tuning with fallback
allowed. The baseline uses optional system cuDNN 9 direct convolution when
alignment and resources fit, then tiled Unfold3d plus deterministic GEMM.
Tuning compares this baseline with explicit backend engine configurations,
currently qualified for sm110/cuDNN 9.20. Invalid recipes are misses; a miss
with tuning and fallback disabled is an error. `cache_dir=None` uses the
context cache; an empty directory disables disk persistence. Preparation
benchmarks only isolated output and never changes caller-visible results.
`workspace_limit` bounds packed weights, transformed input, columns and provider
workspace. No provider name or selection enters the model API. The diagnostic
`summary()` identifies the implementation and selected algorithm/tile size.
Preparation loads symbols, creates descriptors, packs immutable weights and
allocates scratch before capture. Enqueue is asynchronous and allocation-free;
captured graphs retain the execution and storage. No recipes are persisted.
Aligned channel counts divisible by eight use128-bit input/history transfers
with checked32-bit indices; other materialization layouts keep the scalar path.

<!-- l3-operator:Unfold3d -->
### Unfold3d

`PreparedUnfold3d::new` binds a nonempty BF16 THWC volume, optional preceding
THWC history, asymmetric zero padding, positive three-axis kernel/stride and a
contiguous tile of flattened output rows. Columns are ordered kernel T/H/W/C.
This preserves causal history without a host readback or a full im2col allocation;
the caller tiles rows and composes ordinary GEMM. Output must not alias either
source. `enqueue` performs exact BF16 copies with zero padding, allocates no
memory and can be captured after preparation. Captured graphs retain the prepared execution and its
input/output storage even after caller handles are dropped. Deterministic dispatch
uses vectorized bit copies for supported aligned geometries with proven 32-bit
index bounds, and retains a 64-bit scalar path for all other valid inputs.
This adds no device workspace or persistent recipe and does not strengthen the
public BF16 alignment requirement. Supported dtype is BF16 only.
Target-device numerical/capture acceptance is required before a model claims it.

<!-- l3-operator:ChannelL2Norm -->
### ChannelL2Norm

`channel_l2_norm` uses the unified `NormArgs` contract with
`NormKind::ChannelL2` (plain weighted normalization, BF16 only, without
quantization or fused residuals). It accepts contiguous BF16 `[rows, channels]` and learned BF16
`[channels]` weights. It computes the L2 norm in FP32, rounds the norm to BF16,
clamps it by epsilon (normal positive FP32), divides and rounds to BF16, multiplies
by `sqrt(channels)` and rounds again, then multiplies by the learned weight.
The output is BF16 with the input shape. Epsilon is a lower bound on the norm,
not an additive variance epsilon. This distinct numerical semantic preserves
channel normalization used by causal video autoencoders. The fixed kernel has
no selection, workspace or allocation; it supports eager and captured launches.
The fused SiLU variant uses a packed four-lane subgroup for 96/192 channels and
at least 1024 rows when all three bindings are 16-byte aligned. Its tail guard
supports arbitrary row counts. Other alignments use the original warp path;
plain channel-L2 is unchanged. The packed path retains FP32 reduction order,
each staged BF16 rounding and exact in-place operation.

<!-- l3-operator:Multiply -->
### Multiply

`PointwiseSemantic::Multiply` multiplies same-shaped contiguous `[rows, cols]`
input and secondary tensors, with a single round to the output dtype. F16, BF16
and F32 are supported; all three tensors must have the same dtype. No bias,
activation or quantization scale is accepted. Exact in-place operation is
supported. The existing EulerUpdate semantic also accepts F32 for a full-precision
state boundary; F32 also requires identical shapes and rejects partial aliasing.
Its formula and existing F16/BF16 behavior are unchanged.

BF16 pointwise Multiply and EulerUpdate use eight-element vector loads/stores
for at least 1024 elements, counts divisible by eight and 16-byte aligned input,
secondary and output bindings. Other supported alignments, tail counts and
dtypes retain the scalar path. The scalar FP32 arithmetic and output rounding
are preserved, including exact input/output aliasing; partial overlap remains
rejected. `pointwise_vectors.rs` covers aligned/unaligned bindings, tails, the
real DiT activation shape and in-place Graph replay against a CPU reference.


<!-- l3-operator:RgbToPatchesStaged -->
### RgbToPatchesStaged

`GatherSemantic::RgbToPatchesStaged` uses the existing RGB patch geometry and
layouts, with a distinct normalization recipe: cast the byte to output F16 or
BF16, divide by 127.5 and round to that dtype, subtract 1 and round again.
The existing `RgbToPatches` single-round recipe is unchanged. The fixed kernel
has no workspace or selection; input bytes and output buffers remain device
resident during capture. Exhaustive byte rounding is checked in
`tests/mixed_precision_ops.rs`.

<!-- l3-operator:F64Recurrence -->
### F64Recurrence

`F64RecurrenceState` owns opaque FP64 state and previous-input storage tied to
one device stream. `prepare_reset` converts matching FP32 input to FP64 state,
zeros history and publishes FP32 output. `prepare_update` computes
`a*state + d*(b*input + c*previous_input)` with separate FP64 rounds, stores the
FP64 state/current input, and publishes rounded FP32 output. Coefficients must
be finite. Inputs and output have identical nonempty shapes; exact in-place
output is supported, partial aliasing is rejected. Call reset at every independent
sequence boundary. Prepared executions and captured graphs retain all storage.
This single fixed implementation has no recipe/tuning; enqueue allocates nothing.
`tests/mixed_precision_ops.rs` checks retained FP64 precision and graph ownership.

<!-- l3-operator:IndexedColumnMean -->
### IndexedColumnMean

`PreparedIndexedMean::new` accepts an FP32 input tensor, FP32 output and a static
row-major host index matrix `[rows, output.numel()]`. It validates and uploads
indices once, then computes each output column's indexed arithmetic mean on GPU.
Every index must be in bounds; output cannot overlap input. Rows are bounded by
2^24 so the FP32 divisor remains exact. The deterministic baseline accumulates
in FP32 with a 128-thread tree; its summation order is part of this implementation,
not a promise of bitwise identity with arbitrary framework reductions. Graphs
retain the input, index map, output and execution; enqueue has no allocation,
host transfer or tuning. Noncontiguous selection and graph lifetime are tested
in `tests/mixed_precision_ops.rs`.

## Precomputed RMSNorm + rotary embedding

`ops::rope::rms_norm_apply_precomputed(ctx, input, weight, table, epsilon, output)`
is the only public precomputed-rotation entry point. It fuses per-head RMSNorm
with half-split rotation over caller-provided FP32 cosine/sine coefficients.
Input and output are matching contiguous BF16 `[tokens, heads, head_dim]`;
weight is BF16 `[head_dim]`; table is FP32 `[tokens, 2, head_dim/2]`, cosine
first and sine second, broadcast over heads. Head dimension is positive, even
and at most 2048. The normalized value rounds to BF16 before each FP32 product,
each product and then the sum round separately, and the result converts to BF16
once. Coefficients are used as supplied, without device trigonometry or FMA
contraction. Exact input/output aliasing is allowed; partial overlap and
weight/table output overlap are rejected. The launcher selects a packed
eight-element path for aligned 128-wide rows and an explicit staged
Norm-then-rotation baseline otherwise; neither tunes, persists a recipe, nor
allocates during enqueue. The caller retains its tensors for graph lifetime.
Reference and in-place Graph coverage lives in `tests/rms_precomputed_rope.rs`.
Existing position-based, packed-QKV and vision rotation-table contracts remain
unchanged.

The bare rotation step is deliberately **not** exported: it is an internal
composition of this operator, and a second public entry point would let callers
compose the rounding order by hand. Tests that need the unfused form build it
from public `norm` plus a CPU reference.

### Grouped adaptive LayerNorm

`norm` accepts `Affine::GroupedAdaptive { style, shift_first }` with explicit
`NormNumerics::StagedBf16`. Input/output are contiguous BF16 `[rows, cols]`;
style is `[groups, parts, cols]`, with positive groups dividing rows and parts
2 or 3. Consecutive `rows/groups` rows share conditioning; the third part is
ignored. `shift_first` selects `[shift, scale]` versus `[scale, shift]`.
The result is `bf16(bf16(bf16(layer_norm(x)) * bf16(1 + scale)) + shift)`.
The existing 256-thread LayerNorm reduction order is retained. Quantization,
RMSNorm and fused residual modes are rejected for this layout/numerics pair.
Exact input/output aliasing is supported; partial input/output overlap and
output/style overlap are rejected. Existing vector-adaptive calls retain their
layout and arithmetic. The Norm ABI version is 9 and includes group geometry
and layout; older specs are rejected. `tests/grouped_adaptive_norm.rs` covers
independent CPU math, exact staged comparison, non-vector-aligned bindings,
shape/numerics/alias rejection, and captured replay with input updates.

For grouped adaptive LayerNorm, the 2048-column implementation retains each
thread's eight input values in registers, preserving the 256-thread reduction
order and staged BF16 rounding. Other column widths use the generic path.

`residual_add` additionally accepts `ResidualGate::GroupedStyle { style, numerics }`.
The BF16 style is `[groups, 3, cols]`; groups evenly divide activation rows,
and the third part is the gate. `NormNumerics::StagedBf16` explicitly requires
`bf16(residual + bf16(input * gate))`. Bias, other numerical modes, non-BF16
and malformed grouping are rejected. Input or residual may exactly alias output;
partial overlap and output/style overlap are rejected. The aligned vector path
loads eight BF16 values per transaction; arbitrary column widths and BF16-aligned
addresses use the scalar fallback. Existing packed-vector and unit-offset gates
retain their contracts. The same Norm ABI grouping fields represent this layout.
`tests/grouped_gated_residual.rs` covers both paths, all binding alignment classes,
CPU exact references, aliasing, rejection and captured binding-content updates.


<!-- l3-operator:RmsNormPrecomputedRoPE -->
### RMSNorm with precomputed RoPE

`rms_norm_apply_precomputed(ctx, input, weight, table, epsilon, output)` applies
per-head weighted RMSNorm, rounds that result to BF16, then applies half-split
rotary embedding with separately rounded FP32 products and sums before the
final BF16 conversion. Input/output are matching contiguous BF16
`[tokens, heads, dim]`; weight is BF16 `[dim]`; table is FP32
`[tokens, 2, dim/2]` with cosine followed by sine, broadcast over heads.
Dimensions are positive, dim is even and at most 2048, tokens*heads fits signed
32 bits, and epsilon is positive and finite. Exact input/output aliasing is
allowed; partial input/output overlap and any output overlap with weight/table
are rejected. Inputs, weights and coefficients may change between replays.

The native adapter selects a single-kernel 128-dimensional implementation,
preserving the existing RMSNorm reduction tree and BF16 stage boundary. With
at least 1024 rows and 16-byte-aligned input, weight and output, it packs eight
adjacent logical lanes per thread, retaining the same reduction order and
handling partial blocks with subgroup masks. Smaller or unaligned 128-dimensional
bindings use the scalar implementation. Other
head dimensions compose the existing Norm and RoPE adapters with the output
as intermediate storage. Both paths allocate no device memory or resources,
work during capture, and retain all bound buffers in the captured graph. The
fixed compound operation has its own ABI version 1; existing RoPE ABI v6 is
unchanged. There is no persisted selection or tuning. Tests in
`tests/rms_precomputed_rope.rs` compare against the unfused operators exactly
and independently check CPU math, aliases, rejection, binding updates and graph
replay after the caller drops its source tensors.

<!-- l3-operator:gemm_gelu_exact -->
### BF16 staged exact GELU GEMM

`gemm_gelu_exact(ctx, GemmArgs)` computes `bf16(GELU_erf(bf16(A @ B)))`
with FP32 accumulation and FP32 GELU evaluation. BF16 A `[M,K]`, KN weights
`[K,N]`, and BF16 output `[M,N]`; no bias, quantization or nonunit scales.
Existing GEMM device, storage, overflow and non-overlap validation applies.
The BF16 projection boundary is mandatory and differs from approximate
`tanh` GELU and an activation applied directly to an unrounded accumulator.
cuBLAS plus exact activation is the baseline. Thor SM110 has six prepared
CUTLASS epilogue configurations for 1764×8192×2048; other valid shapes and
insufficiently aligned bindings use the baseline. Prepared executions retain
bindings, including mutable weights, across capture; enqueue allocates nothing.

### Grouped gated residual followed by adaptive LayerNorm

`fused_add_norm` combines `NormKind::Layer`, `ResidualGate::GroupedStyle` and
`Affine::GroupedAdaptive` with `NormNumerics::StagedBf16` on both stages.
Gate style is `[groups, 3, cols]`; independent normalization style is
`[groups, 2 or 3, cols]`, with the same group count. Both styles remain mutable
bindings. The hidden result rounds the gate product to BF16, then rounds the
residual addition to BF16. Normalization and adaptive affine preserve the
existing staged BF16 rounding boundaries and reduction order.

Both native outputs are required and must be disjoint. Each may exactly alias
an activation input; partial activation overlap or any overlap with either
style is rejected. Bias, quantization and non-BF16 inputs are unsupported.
The 16-byte-aligned 2048-column path assigns one warp to each row and four
rows to a CTA, including a guarded tail. It retains the rounded BF16 hidden
values between passes and preserves the original 256 logical lanes' reduction
tree using warp shuffles. Gate and affine arithmetic use separate rounded BF16 pair multiply/add instructions; normalization and reductions remain FP32. The 4-byte-aligned path still packs pairs across
128 physical threads. Other shapes or
2-byte alignment use the existing residual and normalization kernels with
caller-owned hidden storage. Group geometry, epsilon and affine part order
remain runtime parameters. This extends the ABI9 contract without changing
its layout. `tests/grouped_fused_norm.rs` covers the independent closed-form
reference, staged-chain equivalence, in-place hidden, contract rejection,
mutable styles, capture/replay and retained storage.

### BF16 wide-head attention on SM110

Dense separate-QKV attention has a non-fallback cuBLAS candidate for BF16
input/output, batches 1–4, one query/KV head, dimension 384, noncausal flexible
numerics, and query/key lengths from 1 through 4096. It requires 16-byte
binding alignment. Configuration 0 uses serial FP32 softmax; configuration 1
uses a parallel FP32 reduction. QK GEMM accumulates into FP32, V is widened
exactly to FP32 on every call, and probability-times-V uses pedantic FP32 GEMM
before the final BF16 cast. Probabilities are never rounded to BF16 or TF32.
Reduction order can differ from the scalar fallback.

Preparation owns the cuBLAS handle, 4 MiB vendor workspace, FP32 probabilities,
and FP32 V/output buffers. Enqueue only launches prepared operations. Exact
attention recipe keys now include the runtime cuBLAS version as well as the
operator build fingerprint. Unsupported shapes/alignment/policy retain the
existing fallback. The Thor Cosmos batch-one/batch-four VAE paths select
configuration 1. Official model fixtures, all-candidate tests, cache/resource
checks, graph replay with mutable inputs, and retained-storage tests pass.
The full backend suite reports 201 passed, 0 failed, 20 ignored.

<!-- l3-operator:ChannelL2NormSilu -->
### ChannelL2NormSilu

`channel_l2_norm_silu` composes staged BF16 channel-L2 normalization and
SiLU through the Norm family (additive operation 3, unchanged Spec layout).
The normalized result rounds to BF16 before SiLU, retaining the separate
operator rounding boundary. It accepts the same `ChannelL2NormArgs`, including
exact input/output aliasing, and supports only unquantized weighted BF16
channel-L2. Large 96/192/384-channel rows use the fused warp kernel; other
shapes use the generic fused kernel. Both preserve the existing reduction tree.
No preparation allocation, tuning, or graph replay allocation is introduced.
Thor Cosmos full-model qualification passes with bitwise unchanged VAE and
full-joint outputs. Real AutoPolicy pooled median is 445.39 ms; the full
backend suite reports 202 passed, 0 failed, 20 ignored.

<!-- l3-operator:FusedAddChannelL2NormSilu -->
### FusedAddChannelL2NormSilu

`fused_add_channel_l2_norm_silu(FusedAddChannelL2NormArgs)` materializes both
`hidden = bf16(bf16(input + bias) + residual)` and its staged channel-L2
normalization followed by SiLU. An absent bias or residual omits that addition;
all existing BF16 normalization boundaries are retained. Matrices are contiguous
BF16 `[rows, cols]`; weight and optional bias are `[cols]`, and epsilon is finite
and positive. The two outputs must be disjoint. Either may exactly alias input
or residual; partial activation overlap and output overlap with weight/bias are
rejected by both the safe API and native adapter.

The stateless Norm backend fuses aligned 96/192-channel rows when `rows >= 1024`.
Other legal sizes and alignments use the staged pointwise update followed by the
existing channel normalization kernel. No scratch allocation or persistent
state is required. CUDA Graph callers retain all bound storage through replay.
The Norm Spec version is 10; its layout and the GEMM recipe contract are unchanged.

<!-- l3-operator:GdnSigmoidNorm -->
### GdnSigmoidNorm

`ops::gdn_sigmoid_norm(ctx, GdnGatedNormArgs)` computes RMSNorm followed by
`sigmoid(gate)`. Input, gamma, gate and output share BF16 or F16 dtype. Input
is `[heads, cols]` or `[tokens, heads, cols]`; gamma is `[cols]`. The norm
uses FP32 statistics, rounds its result to the input dtype, multiplies gamma
and rounds again, then multiplies the FP32 sigmoid and casts to output dtype.
Gamma is used directly, without adding one. A strided gate accepts flattened
rank-2 input with an explicit head count and column offset into each source
row. Output cannot overlap any read-only operand; quantized output is rejected.
All storage is caller-owned. The single fixed implementation submits on the
bound stream, without allocation, tuning, synchronization or JIT; the model
captures it in its prepared phase. Independent Torch precision and eager/Graph interface tests cover this fixed
semantic; complete Qwen4 model acceptance remains separate.

## Grouped Mixer Arithmetic

All fixed operations use caller-owned, disjoint output storage, contiguous
inputs and one common BF16/F16 dtype. They perform no device allocation, tuning,
JIT or synchronization. GEMM projections are separate existing semantics. `T`
below means an explicit cast to the common storage dtype; group counts are
1–32. Independent Torch fixtures and eager/Graph interface tests cover these
operations; their existence does not certify a complete model path.

<!-- l3-operator:BlockIndexerPrepare -->
### BlockIndexerPrepare

`block_indexer_prepare(BlockIndexerPrepareArgs)` prepares a fixed four-query-head,
one-key-head indexer with dimension128, compression ratio4 and partial neox
RoPE64. Projection is BF16/F16 `[tokens,640]`; q/k raw gamma is `[128]` and
each head uses the same gamma. The FP32 table `[capacity,64]` has cos32/sin32.
Query is `[tokens,4,128]`, raw cache `[capacity,128]`, compressed cache
`[ceil(capacity/4),128]`. Device I32 position `[1]` is not advanced by this op.

Raw keys append byte-for-byte. Only completed groups touched by the phase are
compressed. Mean accumulation is FP32 then T-rounded; normalization uses FP32
statistics and `(1+gamma)` followed by T rounding. Cos/sin, each RoPE product
and the sum round to T independently. Thus norm/RoPE fusion preserves staged
profile semantics rather than using only one final cast.

Invalid positions zero query, preserve both caches and OR bit1 into sticky
I32 flags. The caller clears flags once per public request, checks at completion,
and owns state commit/rollback. All mutable arrays are pairwise disjoint and
disjoint from read-only operands. Enqueue is fixed, allocation/tuning/JIT/host
transfer/synchronization free. Token count1–32768 and capacity up to1048576 are
admitted. Target-GPU precision, transaction and complete model acceptance are
pending for this new semantic.

<!-- l3-operator:GroupedRmsNorm -->
### GroupedRmsNorm

`grouped_mixer(ctx, GroupedMixerArgs::RmsNorm)` takes `[tokens, groups, cols]`
and zero-centered gamma `[groups, cols]`. Each group computes FP32 RMS statistics
with finite positive epsilon, then FP32 `normalized * (1 + gamma)` and one final
`T` cast. Every group uses its own gamma, repeated across tokens.

<!-- l3-operator:GroupedRmsNormOrdered -->
### GroupedRmsNormOrdered

`GroupedMixerArgs::RmsNormOrdered` has the same zero-centered gamma and
FP32 statistics/cast semantics as `RmsNorm`, restricted to 2048 columns.
Each independent row uses four FP32 accumulators per lane and a fixed
128-lane tree. `RmsNormOrderedWithLanes` explicitly selects a 32-, 64-,
128-, 256-, or 512-lane tree with the same accumulation order. The kernel never uses token
count or group count to change the declared tree.
F16/BF16, distinct group gamma, finite positive epsilon, read-only inputs,
non-overlapping preallocated output, and capture safety follow the shared
contract. This explicit selection does not change `RmsNorm` behavior.

<!-- l3-operator:GroupScaledSilu -->
### GroupScaledSilu

`GroupedMixerArgs::ScaledSilu` takes rank-2 input and an explicit group count.
It produces `T(silu(T(input / groups)))`, with a cast after division.

<!-- l3-operator:SigmoidGroupMean -->
### SigmoidGroupMean

`GroupedMixerArgs::Read` takes normalized values and logits of equal rank-3
shape and returns `[tokens, cols]`. It computes
`T(mean_groups(T(T(sigmoid(logits)) * normalized)))`; accumulation is FP32
and the product is rounded before summation.

<!-- l3-operator:GroupInjectionWeights -->
### GroupInjectionWeights

`GroupedMixerArgs::InjectionWeights` maps `[tokens, groups]` to
`T(2 * T(sigmoid(T(input / groups))))` of the same shape.

<!-- l3-operator:GroupResidualWrite -->
### GroupResidualWrite

`GroupedMixerArgs::Write` takes residual `[tokens, groups, cols]`, block output
`[tokens, cols]` and gates `[tokens, groups]`. Output is
`T(residual + T(block[:,None,:] * gates[:,:,None]))`. The multiplication round
boundary is retained before addition. Overlapping output, including in-place
residual update, is rejected.

<!-- l3-operator:SignedSqrtDotGate -->
### SignedSqrtDotGate

`GroupedMixerArgs::SignedSqrtDotGate` takes key/query `[tokens, groups, cols]`
and a shared value `[tokens, cols]`, producing `[tokens, groups, cols]`.
It rounds elementwise key/query products to T, sums in FP32 and rounds the sum
to T, divides by `sqrt(cols)` and rounds to T, then computes the signed square
root after a T-rounded clamp to a minimum magnitude of 1e-6. The root and its sigmoid round to T,
followed by the T-rounded broadcast product with value. Zero dot gives gate
0.5. Input/output overlap is rejected. Independent Torch precision and changed-input
Graph tests pass on Thor SM110. Generated original-PLE captures also cover
2048-column groups and short/nonzero-history phases. Full model acceptance is separate.

<!-- l3-operator:DilatedCausalConv4 -->
### DilatedCausalConv4

`dilated_causal_conv4(DilatedCausalConv4Args)` consumes BF16/F16 input
`[tokens, channels]`, nine chronological history rows `[9, channels]`, and
four-tap cross-correlation weights `[channels, 4]`. It uses dilation three,
FP32 accumulation without bias, a dtype cast before SiLU, then an output cast.
History is read-only: state commit and rollback remain the caller's ownership.
All storage shares dtype/device and output must be disjoint from all operands.
One fixed kernel enqueues without allocation, tuning, JIT or synchronization.
Independent Torch precision and changed-history Graph tests pass on Thor SM110;
original-PLE captures cover nonzero history, 8192 channels and chunk boundaries.
Complete model state ownership, rollback and performance acceptance remain separate.

<!-- l3-operator:NgramHash -->
### NgramHash

`PreparedNgramHash::new(ctx, NgramHashConfig)` validates immutable host INT64
multipliers, contiguous head vocabulary ranges and table bounds, then uploads
metadata outside capture. It supports n-grams of orders 2–8 with 1–16 heads per
order; token vocabulary and global table rows fit signed I32. Each multiplier
is positive and small enough that multiplying any valid token cannot overflow
signed INT64. No floating conversion is used.

`ngram_hash(ctx, NgramHashArgs)` reads I32 `[tokens]` and prior raw token history
`[ngram_size - 1]`, initially filled with EOS. For each order/head it XORs exact
INT64 token×multiplier products, takes the positive head-vocabulary remainder
and adds the head offset. Positions before the current EOS segment use EOS
padding; an EOS token itself retains its preceding segment's history.

Outputs are I32 global rows `[tokens, heads]`, proposed raw history after each
token `[tokens, ngram_size - 1]`, and `[1]` error flags. The operator never commits
history. The model selects the accepted proposal on GPU, preserving rejection
rollback. Output/input or output/output overlap is rejected. The caller initializes error flags once at the public request boundary;
enqueue accumulates bits so a later valid chunk cannot erase an error.
Out-of-vocabulary tokens/history set bit 0 and are replaced
by EOS to prevent unsafe indexing. A nonzero flag invalidates the request and
must be checked at its public completion boundary. Enqueue has no allocation,
host transfer, tuning or synchronization. Independent integer-reference and transactional Graph tests cover the Qwen4
configuration; complete model acceptance remains separate.

<!-- l3-operator:Fp8EmbeddingLookup -->
### Fp8EmbeddingLookup

`fp8_embedding_gather(ctx, Fp8EmbeddingGatherArgs)` reads a resident E4M3 table
`[table_rows, cols]` and I32 indices `[rows]`, returning BF16/F16 `[rows, cols]`.
Only selected rows are decoded. The original finite positive scalar scale is
multiplied in FP32 before the output cast; table bytes are unchanged and no full
dequantized copy is created. Negative or out-of-range indices produce zeros,
matching plain embedding lookup. Outputs may not overlap table or indices.
Caller-owned storage and one fixed implementation allow direct stream capture
without allocation, host transfer, tuning or JIT. Independent finite-E4M3 and Graph tests cover the lookup; model metadata must
validate its global scale at loading time.

<!-- l3-operator:BlockIndexerSelect -->
### BlockIndexerSelect

`block_indexer_select(BlockIndexerSelectArgs)` scores a bounded query tile
`[rows,4,128]` against complete compressed keys `[ceil(capacity/4),128]`.
Both inputs have BF16/F16 dtype. At most128 queries and1048576 token capacity
are admitted. An explicit row offset and device I32 prefix position establish
each query's causal complete-block count. Future/uninitialized keys are never
read. Caller-owned FP32 scores `[rows,ceil(capacity/4)]` contain four FP32
dot products, per-head ReLU, ascending head sum and1/sqrt(128) scaling;
invisible blocks are exactly negative infinity.

Highest512 block selection uses a radix threshold with lower block IDs winning
cutoff ties. Selected physical token IDs are emitted ascending, followed by the
current incomplete group's tail and right padding(-1) to2051. This preserves
the original selection mask while removing holes before valid tail tokens.
Invalid dynamic positions produce all-invalid indices, negative-infinity
scores and sticky flag bit1. Nonfinite visible scores invalidate that row and
set bit2. Clear flags at the request boundary, not between tiles.

Outputs, score scratch and flags are pairwise disjoint and disjoint from
read-only inputs. Position is not advanced; state acceptance belongs to the
caller. Both kernels enqueue without allocation, JIT, tuning, host traffic or
synchronization. Native GPU precision/capture and complete model acceptance
are separate gates; the presence of this interface alone proves neither.

<!-- l3-operator:PagedGatedQkvPrepare -->
### PagedGatedQkvPrepare

`paged_gated_qkv_prepare(PagedGatedQkvArgs)` prepares Q16/KV2/D256 with a
per-head interleaved `[Q256,gate256]` projection. BF16/F16 Q and K use raw
zero-centered RMS weights, FP32 statistics and a profile-rounded norm result.
Partial neox RoPE64 separately rounds cos/sin, each product and the sum.
Gate and V are copied byte-for-byte; they never receive normalization/RoPE.

FP32 cos32/sin32 is `[capacity,64]`; device I32 prefix position is not advanced.
The pool is `[2*physical_pages,128,2,pool_width]`, with width>=256 divisible
by8. I32 pages `[2,ceil(capacity/128)]` map K to the first physical plane and
V to the second, whose page IDs already include their physical-plane offset.
Only appended columns0..256 are written; all other rows/columns remain intact.
Invalid positions zero Q/gate, preserve the pool and set sticky bit1. An
invalid K/V page pair writes neither plane for that token and sets bit3.

All mutable arrays are disjoint from one another and from read-only inputs.
Caller-owned storage remains live through enqueues/Graph replay; request state
commit, prefix reuse and rollback belong to the caller. The fixed two-kernel
enqueue performs no allocation, tuning, JIT, host transfer or synchronization.
Native projection/Graph and complete sparse attention/model gates remain
separate from the presence of this preparation interface.

<!-- l3-operator:PagedSparseAttention -->
### PagedSparseAttention

`PreparedPagedSparseAttention::new(PagedSparseAttentionArgs)` prepares fixed
BF16/F16 Q/O `[rows,16,256]`, a paged K/V pool
`[flat_pages,128,2,pool_width]` and I32 page table
`[2,ceil(capacity/128)]`. Rows1–128, pool width256–4096 (multiple8), capacity
up to1048576 and positive finite softmax scale are admitted structurally.
Packed I32 indices `[rows,2051]` name ascending logical token positions;
selected independent K/V page IDs are validated before gathering. Position
is the prefix before the original append; `row_offset` identifies a query tile.

Preparation allocates private bounded scratch and loads one native CuTe DSL
module outside capture. `enqueue()` performs GPU metadata validation and sparse
GQA, without allocating, compiling, tuning, reading back or publishing position.
Invalid dynamic phases set sticky bit1 and return zeros; malformed index rows or
selected page pairs set bit3 and invalidate that row. Query, KV, page map,
position and source indices remain read-only. Output and flags must not overlap
any other operand. Graphs retain the execution, buffers, stream and AOT module
until their own destruction; device work is drained before module destruction.

`PreparedPagedSparseAttention::new_staged` uses separate score, softmax and
value stages on the same checked sparse indices. The dot and scaled score
round to the input dtype, as does the softmax probability before the FP32
value accumulation. Its prepared scratch holds two arrays of shape
`[rows,16,2051]`. The default constructor still selects the AOT exports.

`new_source_order` prepares a complete1..128-row source-oriented profile,
capacity<=33792 and row_offset0. It retains bounded sparse QK/probability
scratch, handles head-alignment classes, and keeps scalar GEMV-style FP32
accumulation separate from aligned tensor accumulation. Physical sparse PV
k-groups preserve source residue-first order. `new_source_order_verifier`
admits1..8 rows and applies each row's scalar context width, including the
softmax schedule. Both use GPU position; no hot allocation or CPU readback.
Acceptance is specific to the pinned runtime and model gates; preparation
alone does not certify numerical or task quality. Legacy constructors retain
their implementation selections.

The AOT provider uses fixed paged-prefill/decode exports for the compiled SM110
Thor target. A build missing matching generated headers/static archive returns
explicit unsupported. Native AOT load, reference precision and Graph/lifetime
acceptance are pending; source integration alone is not an accepted model path.

<!-- l3-operator:GdnStagedPrepare -->
### GdnStagedPrepare

`gdn_staged_prepare(GdnStagedPrepareArgs)` accepts source-profile BF16/F16
QKV `[tokens,8192]`, convolution weight `[8192,4]`, read-only chronological
history `[4,8192]`, A/B `[tokens,32]` and A_log/dt_bias `[32]`.
For K16/V32/D128 it rounds convolution to the profile before SiLU and rounds
SiLU again, then L2-normalizes Q/K in FP32 with epsilon1e-6. Outputs Q/K are
FP32 `[tokens,16,128]`, V is profile `[tokens,32,128]`, gate log/beta are FP32
`[tokens,32]`. Beta explicitly passes through the source-profile sigmoid cast.
The proposed history `[4,8192]` is returned separately; no history or position
is published implicitly. All outputs must be disjoint from reads/each other.

This contract differs from the existing convolution/gate helpers, which omit
these low-precision boundaries or update history in place. Tokens1–32768 are
structurally admitted. The fixed two-launch operation has no allocation,
tuning, synchronization or dtype detour in enqueue. Independent CPU captures
and native precision/Graph/state validation are pending; this is not accepted
full-model or performance evidence.

`gdn_staged_prepare_source_order` preserves those profile boundaries while
matching the source vectorized FP32 Q/K reduction. The existing preparation
entry keeps its original arithmetic. Both entries retain operand storage
under Graph capture.

`gdn_recurrent_scan_separate(GdnRecurrentScanArgs)` retains FP32 Q/K/state
and BF16/F16 V/output, using source-order FP32 state/readout reductions.
Committed state is read-only. With `checkpoints=None`, it admits 1..=32768
rows and proposes only the final state; with checkpoints, it admits 1..=8,
writes the first T-1 prefixes and leaves the final checkpoint slot untouched.
Destinations must be disjoint from reads and each other. Captured graphs
retain all operand storage. It requires no initial-state copy or per-token
launch and does not change the original step/verifier entries.

Source-order evidence on Thor-1: two actual BF16 layer captures matched
the pinned original recurrent source in Q/K, profile core and final FP32
state. BF16/F16 boundaries 3/4/5/127/128/129/2051/2052 passed nonzero-state,
uneven-chunk and next-decode comparisons; FP16 convolution used independent
CPU/FP32 because the pinned cuDNN lacked its short-length FP16 engine.
Seven public API tests cover original/source-order verification, FP32 Q/K
preparation, alias rejection, exact prefix states and retained-input Graph
replay. These are operator correctness results; Qwen4 model integration,
frozen whole-model accuracy and formal performance remain unaccepted.

`gdn_recurrent_step` additionally admits normalized FP32 Q/K with profile
BF16/F16 V/output and FP32 state for the fixed K16/V32/D128 geometry. This
extension keeps FP32 Q/K through state update/readout, applies query scaling
in FP32, and rejects state/output aliasing with reads. Its original BF16 Q/K
path is preserved. New-profile device acceptance is pending.

`gdn_recurrent_verify_separate(GdnRecurrentVerifyArgs)` extends the readonly-source
verifier to contiguous normalized FP32 Q/K, BF16/F16 V/output and fixed
K16/V32/D128. It admits 1..=8 rows, writes the first T-1 FP32 checkpoints
and a separate final state, and leaves the last checkpoint untouched. All
destinations are disjoint from all operands; source/state/checkpoints require
16-byte alignment. Capture retains every input and destination allocation.
It shares the canonical step arithmetic; no accepted state or position is
published. Whole-model MTP acceptance remains a separate gate.

<!-- l3-operator:DenseRoutedMoe -->
### DenseRoutedMoe

`PreparedDenseRoutedMoe::new(ctx, PreparedDenseRoutedMoeArgs)` binds canonical
BF16/F16 `[tokens,2048]` inputs, matching stacked gate/up `[256,1024,2048]`
and down `[256,2048,512]`, token-major I32 IDs and profile-rounded F32 weights
`[tokens,8]`, matching output and a sticky I32 `[1]` error flag. Gate/up rows
are contiguous gate-then-up; there is no repacked copy or extra quantization.
The initial fixed candidate admits1..=128 rows on a single SM110 GPU.

FC1 and FC2 use FP32 accumulation and profile outputs. SiLU, its product,
each per-route weighted output and each expert-ID-ascending partial sum round
to the declared profile, matching the original sequential expert scatter.
GPU dispatch is stable expert/token/slot order. Invalid IDs, duplicate IDs
within a token, nonfinite or negative weights OR1 into the caller's flag and
produce zero output; the caller clears/checks flags before publishing state.
Every writable operand must be disjoint from other operands. Preparation
loads genuine AOT modules and allocates fixed workspace outside capture;
Graph retains all bindings, workspace and shared native modules. Enqueue
has no allocation, tuning, host readback or lazy module initialization.
Missing artifacts/hardware coverage returns unsupported. The existing BF16
single-row compatibility entry retains its original semantics. Full checkpoint,
MTP, task quality and performance acceptance remain separate gates.


<!-- l3-operator:GdnChunkScan -->
### GdnChunkScan

`PreparedGdnChunkScan` fixes the source FP32 chunk64 mathematical operation
boundaries for GDN: scaled Q/K products, inclusive gate prefixes, unit-triangular
solves, causal intra-chunk products and state updates. This numerical contract
can differ from the sequential recurrence through FP32 rounding.

Inputs: contiguous FP32 Q/K `[tokens,16,128]`, gate-log/beta `[tokens,32]`, and
immutable committed state `[32,128,128]` in value/key order. V and output are
BF16 or FP16 `[tokens,32,128]`. The separate proposed state is FP32. All bindings
require 16-byte alignment; writable ranges must not overlap any other operand.
The initially qualified domain is SM110 and `1..=129` tokens. Larger chunks,
accepted-state publication, rollback and model quality are not certified here.

Preparation owns fixed bindings and bounded private device workspace (including
4 MiB vendor scratch), warms vendor shapes using only private zeros, and loads
kernels outside capture. The default limit is 64 MiB, adjustable explicitly.
Hot enqueue does not allocate, compile, tune or synchronize. Graph retention
keeps resources and bindings alive; one execution requires serial use.
Invalid shape/dtype/alignment/alias/budget and preparation during capture are
rejected. The source is immutable. This is a correctness path, with no model
performance or acceptance claim.

Source scalar-PV profile refinement: the pinned SM110/20-SM cuBLAS13.3.0.5
reference uses alignment-dependent FP16 gemv2N/GEMVX arithmetic. The source
profile follows32 contiguous ceil(K/32) spans,16-key FP32 pieces, then serial
span reduction for gemv2N; ordinary/wide GEMVX use16/32 physical-key lanes
and a descending FP32 tree. Position and width-dependent selection stay on
the GPU, including scalar verifier rows. Only selected V slots are read.
The alignment boundaries are frozen reference-profile data, independently
observed across455 source shapes; they are not an online autotune or speed
claim. Original/staged/source-prefill provider modes remain available.


### Prepared ordinary source-grouped NVFP4 execution

`PreparedSourceGroupedMoeGraph` binds the existing routed W4A4 semantic for
SM110, contiguous BF16/F16 `[T,2048]`, `T=1..128`,256experts,top8 and
intermediate512. It retains every operand, stickyI32[1] flags, the caller's
`SourceExactMoeWorkspace` and owning stream. Preparation admits exact grouped
SGEMM shapes1..T and builds reusable GPU routing/control resources outside
capture. Enqueue is asynchronous, has no host routing readback, and appends
GPU WHILE/SWITCH nodes to an active caller capture; replay uses fixed resources.
Each expert traverses slot then token. NVFP4 activation/weight QDQ, SwiGLU,
deployment rounding and expert-ID combination preserve the ordinary eager
source recipe. Invalid/duplicate IDs or invalid route probabilities set a
sticky flag and suppress output publication. Clear flags at request boundaries.
This is separate from scalar-equivalent T2/T4 verification. No tuning or recipe
selection is introduced. Thor1 pinned13.3 real-layer qualification441 passes72 BF16/F16 cases,
including retained operand/workspace/weight/context owners and allocation churn.
Whole-model Graph qualification remains pending.


`PreparedSourceExactMoeGraph` is the separately qualified scalar form: T1 and
T2/T4 verification use one-row FP32 GEMM reductions. It admits only1/2/4 rows.
Both forms are explicit preparations of the existing W4A4 source semantic;
checkpoint bytes and activation/weight QDQ remain unchanged. The model caller
chooses ordinary grouped or scalar-equivalent verification semantics. Neither
form introduces a new provider-selection or tuning policy.
