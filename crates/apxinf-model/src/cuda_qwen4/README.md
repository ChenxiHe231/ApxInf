# Qwen4 CUDA port (in development)

Target: `RadixArk/Qwen4-35B-A3B-NVFP4`, revision
`b5e5f103d0413640b83981af5b9cb932fd0e6d53`.

The family has a registered text loader, full-checkpoint generation and BF16
and FP16 deployment variants. Earlier Thor-1 builds exercised 32K input
with 1K generated tokens, prefix reuse, Graph and eager execution, and greedy
MTP state parity. The source-exact profiles currently run eagerly and pass
the complete frozen teacher numerical gate in both deployment precisions.
Task quality, long-state/MTP, CUDA Graph and performance acceptance remain open.

The source-order QSA correction committed in `7144233a` has passed renewed
8,320-position numerical qualification in both profiles. Current public-entry,
short state/MTP, append and eager-resource results are identified separately
below; earlier executable proofs retain their original scope. Complete task
quality, long-state, whole-model Graph and Graph/MTP resource acceptance remain
open.

## Run a text smoke test

Build `apxinf` with CUDA on an SM110 board. Use an absolute path to the complete
pinned snapshot and an absolute recipe directory for this precision and board's
CUDA toolkit. The app needs Python 3.10 or later with `tiktoken`. Set
`APXINF_PYTHON` when using an interpreter other than `python3`.

```sh
cargo build --release --features cuda-no-nvtx --bin apxinf
APXINF_REQUIRE_RECIPES=1 target/release/apxinf generate \
  --model /path/to/pinned-snapshot --device cuda:0 \
  --model-variant bf16-exact --tuning-dir /path/to/bf16-recipes \
  --greedy --max-tokens 8 --no-eos-stop --keep-special-tokens \
  --chat-options '{"enable_thinking":false}' \
  --prompt '请用一句话解释什么是机器学习。'
```

Use `fp16-exact` for the independently qualified FP16 numerical profile.
The `-mtp1` and `-mtp3` suffixes select the corresponding greedy draft depth,
using recipes for that profile and strategy. The unsuffixed `bf16`/`fp16`
paths remain development variants pending their own numerical qualification.

On Thor-1, revision `6546befb` passed the public command with the full snapshot
using strict recipes. All six BF16/FP16 scalar and MTP variants consumed the
same 29 chat tokens and returned identical decoded text over eight generated
tokens.

The corrected source also passes all six public CLI variants on executable
`a7ef1098`: each consumes the same 29 input tokens and emits 17 output tokens.
Scalar, MTP1 and MTP3 text agrees within each precision profile; BF16 and FP16
are separately qualified and need not generate the same text. This is public
smoke coverage, not full task quality or whole-model Graph acceptance.

### Source-exact eager expert execution

#### Source-order QSA correction under qualification

Exact target phases now prepare source-oriented QSA for complete query spans of
1 through 128 rows. Target verifier phases use each row's scalar context width;
draft attention retains its existing selection. GPU position selects the score,
softmax and sparse value arithmetic without a hot allocation or CPU readback.
The scalar PV arithmetic profile is tied to SM110 with 20 SMs and the pinned
cuBLAS 13.3.0.5 reference. Other runtimes need their own numerical qualification.
Checkpoint weights, W4A4 activation/weight QDQ and FP8 PLE are unchanged.

The supplementary actual-generation control uses a 1,062-token tool prompt plus
37 common forced continuation tokens, comparing all 248,320 vocabulary logits
at each of 38 positions. Both profiles use the same corrected native executable
`dfa04f07` and reuse their existing precision-matched original captures:

| Profile | Mean KL | P99 KL | Top-1 at reference margin >= 0.1 |
| --- | ---: | ---: | ---: |
| BF16 | 0 | 0 | 38 / 38 |
| FP16 | 0.0000128483 | 0.000487780 | 37 / 37 |

Both pass the unchanged supplementary numerical budgets. These 38 positions
supplement the frozen 8,320-position population; they do not replace it. The
renewed full population also passes on corrected plain teacher executable
`4e5da0b5`: every full-vocabulary row matches its archived original capture
byte for byte. No original model was rerun for this qualification.

| Profile | Verified positions | Mean KL | P99 KL | Eligible Top-1 |
| --- | ---: | ---: | ---: | ---: |
| BF16 corrected | 8320 / 8320 | 0 | 0 | 8038 / 8038 |
| FP16 corrected | 8320 / 8320 | 0 | 0 | 7999 / 7999 |

The corrected source manifest is
`77c226e8d10ceb2fe71ecf8e054603c1fc3a59c30a9550bda3097b6c0768392d`.
This is numerical qualification. The corrected public CLI smoke is described
above; complete quality, MTP, Graph and resource gates retain their own scopes.

Three paired greedy tool cases additionally give BF16 original/native scores
2/3 and 2/3, with complete token sequences equal. FP16 scores are 1/3 and 2/3;
two of its three complete sequences agree. All protocol/schema checks pass.
The BF16 free-generation run uses the preceding `412/413` correction; the new
PV refinement leaves its short BF16 arithmetic unchanged, but it was not a new
run of the `423` binary. FP16 uses the corrected `423` build.
These are diagnostic subsets, not acceptance of the full 100-case tool set or
the four complete quality groups.

The corrected full-quality entry point has also generated and scored its first
five frozen cases in each precision: one GSM8K, one HumanEval, one retrieval and
two tool cases. Both native profiles score 5/5; the matched original BF16 scores
5/5 and original FP16 scores 4/5. The unchanged partial scorer checks all three
comparisons, including native FP16 against native BF16. The corrected BF16
tools/000 emits the same complete 82-token sequence as its original reference.
This is five cases per population, not full 1,683-case quality acceptance.

The independent single-selected-V oracle, guards, readonly bindings, sticky
flags and retained-context Graph checks pass 220 cases and 83 rejection checks
in the typed operator checker. The maintained test
`apxinf-cuda-new/tests/paged_sparse_source_order.rs` preserves that contract;
the same maintained source has executed successfully as one exact-filtered
Cargo test in the frozen Thor-1 runtime (220 cases,83 rejection checks; no
ignored or filtered test was mistaken for execution). Operator Graph checks do
not certify whole-model Graph or request resource convergence.

On SM110 with the matching cuBLAS 13.3.0.5 runtime, the maintained target can be run with:

```bash
NVIDIA_TF32_OVERRIDE=0 APXINF_CUDA_ARCH=sm_110 cargo test --release \
  -p apxinf-cuda-new --test paged_sparse_source_order -- --ignored \
  --exact source_order_qsa_graph_retains_bindings_and_context --test-threads=1
```

The corrected generation source also completes100 eager requests per profile,
with8 generated tokens per request and25 prefix hits per profile. Both profiles
have zero process swap and a constant anonymous RSS over the final40 requests.
These are eager lifecycle checks;100-request MTP/Graph qualification remains
open. The resource executable is `5fd25904` and no performance result is claimed.

The corrected source passes short 29-input/17-output scalar-versus-MTP1/3
checks in both profiles on executable `e9e1be37`, including effective target
state, continuation, a 16-token prefix hit, early EOS and draft cold/warm state.
Actual rejected target rows exercise rollback. A separate executable
`dca79dc5` passes both profiles' 8K-prefix plus 4K-append cases with 17 outputs:
prepared-prefix and cold setup agree, and scalar/MTP1/3 tokens, effective target
state and full-vocabulary continuation agree. These are bounded eager state
checks. The same executable also passes independent Decode from a prepared 32K
context in both profiles, with 17 outputs and exact scalar/MTP1/3 target state
and continuation. Actual depth1/3 rejected target rows are 3/8 for BF16 and 0/7
for FP16. The frozen checker has revalidated all four result/plan/binary
identities without GPU reruns. These checks do not qualify all long contexts,
long cross-request public cache reuse, Graph/MTP resource convergence or the
deferred 1,024-output matrix.

Private evidence: `qsa-precision267/qsa-pv423/`, `fp16-model424/run2/`,
`bf16-model427/run1/`, `source-fp16-tools428/run1/`, `qsa-api425/run3/`, and
`teacher-source429/run1/`, `qsa-contract436/run1/`, and
`resource-source434/run1/`, under the task's existing `devlocal` evidence root.
Current public smoke and state evidence are in `public-sampling443/run1/public/`,
`state-mtp431/run1/` and `long-state433/run1/` under that same root.

#### Existing expert execution and prior qualifications

The text variants `bf16-exact` and `fp16-exact` select compact FP32 CUDA GEMMs
for the two NVFP4 QDQ expert projections. The gate/up order, per-expert input
and weight scales, deployment rounding points and expert-ID accumulation order
match the source model. The projections use the existing packed checkpoint
weights and a single reusable workspace shared by the model's serial phases.
These variants execute the target eagerly and are intended for numerical
validation before CUDA Graph and performance qualification.

The eager source-exact MTP variants append `-mtp1` or `-mtp3` to
`bf16-exact` and `fp16-exact`. The corresponding source-exact scalar
profile supplies the reference for token, EOS and cache rollback parity.

Exact prefill keeps each span up to 128 tokens in one phase and splits at a
caller-permitted prefix boundary when present. One eager phase slot is
prepared or replaced on demand for row counts outside the fixed phase set.
Strict recipe mode requires valid recipes for the requested widths.

The plain teacher executable `66338c8c` passed the independent frozen
numerical audit on Thor-1 with cuBLAS 13.3. Each profile covers all 8,320
prediction positions from the frozen 2K, 8K, 16K, 32K and tool-format
inputs. Every compared full-vocabulary logit row is bitwise identical to
the pinned original NVFP4 QDQ reference.

| Profile | Verified positions | Mean KL | P99 KL | Top-1 at reference margin >= 0.1 |
| --- | ---: | ---: | ---: | ---: |
| BF16 exact | 8320 / 8320 | 0 | 0 | 8038 / 8038 |
| FP16 exact | 8320 / 8320 | 0 | 0 | 7999 / 7999 |

Generated task quality, current state/MTP and model-level CUDA Graph
qualification remain open.

Source-exact two/four-row target verification preserves single-token expert
GEMM reductions while sharing the grouped NVFP4 QDQ and unpacked expert
weights. On Thor-1 with cuBLAS 13.3, four BF16 paired-prefix cases cover twelve
rows and match every model boundary and full-vocabulary logit row bitwise.
The frozen 29-token prompt / 17-token generation probe passes in BF16 and
FP16 at MTP depths 1 and 3, including committed target state, continuation
logits, sixteen-token prefix reuse, five-token EOS and exercised rollback.
The retained scalar control remains unchanged. This qualifies the short eager
MTP cases only; long-context MTP, CUDA Graph, complete task quality and
performance still require qualification.

The noninstrumented public executable `d05189d8` also passes all six exact
scalar/MTP variants with the same native 29-token chat input and 17 generated
tokens. Decoded text is identical within each precision profile. These CLI
runs allow preparation/tuning and do not constitute performance measurements.

With the initial CUDA rotary candidate, both profiles matched the original QDQ reference
bitwise on the frozen 2K, 8K and tool cases. BF16 also matched all 2,048
positions at the end of the frozen 16K case. The CUDA text rotary table
matches the original CUDA coefficients at all 33,792 positions in FP32,
BF16, and FP16.

| Profile | Verified prediction positions | Mean next-token KL | P99 KL | Top-1 at reference margin ≥ 0.1 |
| --- | ---: | ---: | ---: | ---: |
| BF16 exact with CUDA rotary table | 6,272 / 8,320 | 0 | 0 | 100% |
| FP16 exact with CUDA rotary table | 4,224 / 8,320 | 0 | 0 | 100% |

The earlier BF16 QSA score correction made all 128 output rows from position
4224 through 4351 bitwise equal to the original reference. With the CUDA
rotary table, the separate BF16 traced span from 4480 through 4607 also matches
bitwise.
On Thor-1 with cuBLAS 13.3, the same repaired FP16 executable matched all
2,048 scored positions in each of the frozen 16K and 32K cases bitwise.
Mean and P99 KL were zero in both cases. Top-1 agreed at all 1,958 eligible
16K positions and all 1,975 eligible 32K positions, using the reference
margin of at least 0.1. The PLE dot sum now accumulates in the source FP32
order before rounding to FP16. This also restored all logits in the
previously divergent 128-token span.

The source-ordered PLE gate is also selected by the BF16 exact profile.
On Thor-1, the repaired BF16 frozen-prefix witness matches the original
full-vocabulary logits at all 128 positions from 29312 through 29439,
after processing 29440 input tokens. All 43 traced boundaries and the
selected GDN/PLE states before and after that chunk match bitwise.
The previously differing layer-16 expert output also matches.

The repaired plain teacher executable `66338c8c` passed the frozen 32K
comparison for both profiles on Thor-1 with cuBLAS 13.3. Every scored
full-vocabulary logit row is bitwise identical to the pinned original QDQ
reference. All 256 forward steps also passed finite-state checks.

| Profile | Scored positions | Mean KL | P99 KL | Top-1 at reference margin >= 0.1 |
| --- | ---: | ---: | ---: | ---: |
| BF16 exact | 2048 | 0 | 0 | 1977 / 1977 |
| FP16 exact | 2048 | 0 | 0 | 1975 / 1975 |

Source-exact public MTP runtime qualification and task-quality tests remain open.
The host compatibility update restores the
CPU rotary-table API with its previous coefficients and retains the same
CUDA table operator.
The isolated routed expert comparison distinguishes cuBLAS 13.0 and 13.3
on the same input, so the 2K result applies to the measured runtime.

## Initial diagnostic history

Revision `4a22dea8` has executed short full-checkpoint BF16 public generation
and a same-ID original-reference comparison. Substantial logit differences
remain; complete model numerical, task-quality, MTP and performance acceptance
is still pending. The diagnostic endpoint below is for locating that difference.

The BF16 same-ID diagnostic uses29 original chat-template input IDs, the full
248320-entry vocabulary and unchanged NVFP4 activation QDQ in the original
reference. Historical activation-only results are:

| Native traversal | Mean next-token KL (nat) | Final-position KL | Final-position top1 |
| --- | ---: | ---: | --- |
| Graph, default prepared chunks |0.689322 |0.897145 |332; reference119016 |
| Eager, identical prepared resources |0.689322 |0.897145 |332; reference119016 |
| Graph, one-token chunks |0.473260 |0.060402 |119016; reference119016 |

Default Graph/eager logits are bit-exact, and original full-head/single-row-head
final logits are bit-exact. This rules out those two execution choices as the
observed difference, but does not establish its root cause. All effective
states inspected in this short diagnostic are finite. These29 positions do
not replace the frozen8320-position teacher-forcing gate; the substantial
discrepancy remains unresolved. Raw captures and identities are retained in
`devlocal/qwen4-nvfp4/native-logit-diagnostic1/results1/`. No formal speed result
or complete-checkpoint MTP/FP16 quality result follows from this diagnostic.

Read-only layer capture now passes on the same29 BF16 input IDs. All43 native
boundaries are finite; the four diagnostic rejection controls preserve the
committed position, and the final native logits remain bit-exact with the
earlier ordinary Graph traversal. Original hook capture likewise preserves its
earlier logits. Embedding and four-stream replication match bitwise; divergence
is already present after decoder0 (relative L2 0.0129144), growing to0.456170
after the final mixer. Captures:
`devlocal/qwen4-nvfp4/native-layer-trace1/results4/`.

The next capture compares25 actual decoder0 intermediates. The isolated native
layer reproduces the ordinary full-target layer output bitwise; original hooks
also preserve the earlier layer and logits. Input, attention HC normalization,
down projection, activation, up projection and mixed input match bitwise. The
first difference is the four-column HC injection projection (relative L2
0.00319429); after the attention residual it is0.00858288. A CPU reconstruction
reproduces both residual writes exactly. Replacing native injection gates with
source gates reduces that residual error to0.000291513, identifying the dominant
branch at this boundary. Neither projection consistently matches the independent
FP64 oracle after BF16 rounding.
Captures: `devlocal/qwen4-nvfp4/native-layer0-detail1/results1/`; CPU analysis:
`devlocal/qwen4-nvfp4/native-layer0-detail1/analysis/injection-analysis1.json`.

The actual injection projection now has a controlled explanation. Original
Torch BF16 linear at29 rows reproduces the captured source bitwise. Running
that same linear as16+8+4+1 rows instead reproduces the captured native result
bitwise. Disabling BF16 reduced-precision reduction makes all three tested
traversals (29,16+8+4+1, individual rows) agree with the rounded FP64 oracle for
these116 outputs. Direct cuBLAS confirms the same behavior; all48 tested
projection variants are bit-exact across host cuBLAS130000 and reference
cuBLAS130300. Thus this first difference follows reduction shape/numerics,
without evidence of a wrong native HC formula or a library-version difference
in this projection. The original full29 reference is retained; the same-chunk
model run is an additional diagnostic, not a replacement of any frozen gate.
Evidence: `devlocal/qwen4-nvfp4/hc-injection-gemm1/`. No model acceptance or
speedup follows from these operator checks.

The original model has now also executed the same16+8+4+1 chunks as the
retained native capture. Before collecting these new outputs, the recovered
Torch2.11/CUDA13.2 reference environment reproduced all43 old full29 boundaries,
all25 old decoder0 intermediates and the complete old full29 logits bitwise.
All effective states inspected in both new reference traversals are finite.
The original full29 capture and frozen acceptance thresholds remain unchanged.

With matching chunks, every attention-HC intermediate in decoder0 is bit-exact.
Attention output relative L2 is0.00004086, the following residual is0.00003543,
and the MLP-HC mixed input is0.00032681. The29 rows select identical expert
sets and identical weights when paired by expert ID, including rows whose
route-slot order differs. Routed expert output relative L2 is0.00575094;
decoder0 output is0.00348206. This motivated the FC2, route-product and
expert-ordered accumulation correction described below.

The same-chunk comparison still has mean next-token KL0.469484, P99 KL2.865517,
and top1 agreement22/28 at reference margin>=0.1. The final native top1 remains
332 while the source chooses119016. These29 positions fail the numerical
thresholds and do not replace the8320-position gate. This comparison uses a
different reference traversal with unchanged native logits; it is diagnostic
evidence, not a native accuracy or performance improvement. Captures and route
pairing checks: `devlocal/qwen4-nvfp4/hc-injection-gemm1/chunks5/`.

The target now selects complete source-profile expert rounding: unweighted FC2
output, route product and every expert-ID-ordered partial sum round to the
deployment dtype. Six composed BF16/FP16 references at T1/4/129, four fresh
LAZY first Graph captures, changed-input/read-only/canary and owner-drop replay
checks pass on Thor-1 native CUDA13.0. Worst composed relative L2 is0.0000810910
BF16 and0.0000317133 FP16. Eight public operator tests preserve the default
path and distinguish the new profile's expert ordering and rounding exactly.
The CUDA13.2 direct-store branch of this new profile is still unvalidated.

A paired actual29-token model diagnostic uses the same CUDA13.0 build,
original collector dependencies and112 frozen valid recipes. Switching only
the model's MoE constructor reproduces the historical baseline logits bitwise.
The corrected path gives:

| Traversal | Activation-only mean KL | Complete-profile mean KL | Complete-profile P99 KL |
| --- | ---: | ---: | ---: |
| Default chunks, Graph/eager |0.689322 |0.432668 |2.494191 |
| One-token chunks, Graph |0.473260 |0.479358 |3.039009 |

Graph/eager outputs remain bit-exact. The final default-chunk top1 changes from
332 to119016, matching the reference, but the one-token mean KL slightly
regresses. All three short traversals have finite effective states. These
results still fail the frozen numerical gates and do not certify8320 positions,
task quality, full-checkpoint FP16, MTP or performance. Captures:
`devlocal/qwen4-nvfp4/moe-source-combine1/model3/` and `model4/`.

The corrected model's43-boundary capture preserves that ordinary complete
head bitwise and keeps all inspected effective states finite. With matching
source chunks, decoder0 relative L2 falls from0.00348206 to0.00207827;
decoder1 is0.00718165 and final mixed hidden is0.459846. Remaining differences
still grow through the model. Evidence: `moe-source-combine1/layer-trace6/`.

The unchanged original source itself differs between full29 and16/8/4/1:
mean KL0.472621, P99 KL2.642402, margin>=0.1 top1 agreement20/27. This is a
reference self-consistency diagnostic, not native acceptance or permission to
relax any gate. A separate source-only BF16 full-precision-reduction control
retains both new heads. Its initial harness assertion compared a BF16 raw hash
with an expanded-FP32 oracle hash and failed. CPU revalidation of the unchanged
captures expands BF16 to FP32 and confirms all116 first-HC injection values
bit-exact to the retained rounded FP64 oracle in both traversals; no GPU rerun
or numerical-threshold change was needed.
Its source full29-versus-chunk mean KL is still0.414078 (P99 2.980942), so
disabling reduced-precision reduction alone does not resolve model drift.
Old source captures and all frozen thresholds remain unchanged. Evidence:
`devlocal/qwen4-nvfp4/hc-injection-gemm1/no-reduce1/`.

## Representation and ownership

Routed experts retain NVFP4 W4A4 group16, including activation QDQ. PLE retains
FP8 bytes and its scalar scale. Remaining checkpoint weights, including stacked
MTP experts, come from BF16. The `bf16` and `fp16` deployment variants select
nonquantized computation and matching target/draft KV; recurrence stays FP32.
The FP16 path must never convert its activations through BF16. False
`norm_topk_prob` is rejected: the official omitted default is true.

`config`/`weights` describe the strict checkpoint contract. `loader` validates
all nonvisual headers before copying payloads and consumes each tensor once.
`device_weights` performs explicit deployment conversion. `nvfp4_weights`
stages one expert at a time into four resident layer arrays: gate/up64-row
interleaving and E4M3 scale swizzling change byte locations only. Gate/up global
scales must match bitwise. No additional HC/shared/head/MTP quantization occurs.
`model_weights` assembles the complete target/draft tree and verifies final
consumption. PLE shards are uploaded numerically into one resident table and
released one at a time. Short full-checkpoint loading/generation has executed;
that smoke result does not establish model numerical or task-quality acceptance.

`hyper_connection` composes four group-local zero-centered norms, down/up
projections, scaled SiLU, read gates and residual injection. The final mixer is
a read without injection; there is no additional final RMSNorm. Its input is
the8192-wide four-stream bus, also retained for future MTP feedback.

`ple_lookup` loads authoritative checkpoint I64 hash multipliers/vocabularies/
offsets; these must not be regenerated from a default seed. Empty lexical
history contains two EOS IDs. Hashing returns proposed histories and sticky
request flags. `ple_math` composes two projections, group-local norms, staged
signed-square-root gating and dilation3 convolution over nine normalized
history rows. State publication belongs to the model, outside the operator.
`PleHistoryProposal` prepares the full FIFO and, for1..8-row verification,
every partial history before traversal. Proposal copies leave the accepted
history unchanged; zero acceptance performs no copy.

`qsa_indexer` projects640 values per token and preserves source-profile norm/
partial-RoPE rounding. It owns raw chronological keys and complete four-token
compressed groups. Selection uses at most128 queries of scratch, FP32 four-head
scores, stable top512 block membership and ascending physical token IDs plus
the causal tail, padded to2051. `attention` owns Q/gate interleaved per head,
independent K/V page planes, sparse tiles and profile-rounded sigmoid/output
projection. Position publication remains outside both modules.

`gdn` composes five source-profile projections, staged convolution/gates,
FP32-normalized Q/K, a canonical FP32 recurrence and sigmoid output norm. Its
history and recurrent proposals leave accepted state unchanged until commit.
The current per-row canonical scan is a correctness path; fast prefill remains
necessary for performance acceptance.

`moe` composes router/shared-expert projections, source-profile-rounded routing
probabilities and full-profile native W4A4 experts, including expert-ID-ordered
rounded partial sums. Shared SiLU/product/sigmoid/addition keep
the original rounding boundaries. Backend `PreparedRoutedMoe` owns expert
workspace, preload and Graph retention. `decoder` implements the full order:
optional PLE addition, attention HC read/contribution/write, then MLP HC
read/MoE/write. No other family is imported; raw CUDA/FFI stays in the backend.

## Target execution source

`model` binds all40 layers, shared lexical lookup, embedding replication, final
HC read and full logits. `llm` implements `LlmTrait`, while `load` registers
`qwen4_moe` with `model_variant=bf16|fp16` (`auto` selects BF16). Explicit
`bf16-mtp1|bf16-mtp3|fp16-mtp1|fp16-mtp3` variants prepare the draft and
target verifier before requests. Their complete-checkpoint acceptance is still
pending. Random selection and explicit `speculative_decoding=false` use the
ordinary scalar schedule. Current sparse
artifacts require SM110; unsupported hardware is rejected before weight upload.
KV capacity is bounded to33792 for the initial32768+1024 task.

The runner prepares fixed row counts1/2/4/8/16/32/64/128 that fit its capacity.
Profiles share provider scratch on one serial stream. The one-row profile
captures separate cold and cached-scalar traversals over the same bindings.
Cold and multirow GDN use the source chunk transform. Cached scalar and
verifier GDN use the source recurrent scan. HC and PLE specify their
normalization reduction width at preparation, with the scalar reduction tree
for each verifier row. The draft embedding uses the source reduction width
for one 2048-column group. HC verifier injections use the same aligned one-row
GEMM as cached scalar decode. QSA selects the staged sparse implementation
with explicit score and probability rounding. Graphs are captured during
preparation and requests never create profiles or tune.
`set_graph_enabled(false)` uses the same prepared resources eagerly, and
`set_prefill_chunk_limit` selects an existing profile for state/parity checks.
`forward` returns every `[tokens,vocab]` row. Generation `prefill` consumes the
whole prompt and returns its final row. Numerical/runtime acceptance of these
compositions is still pending.

At completion the runner checks sticky device flags, commits every GDN/PLE
proposal and lexical history, then publishes position. Execution failure
invalidates the request until reset. `LayerPhase`/`ModelPhase::new_verifier`
also prepare bounded GDN, PLE and lexical-history prefix publication; the runner
must publish exactly the accepted KV length. This source is pending complete
target verification and full-model rollback acceptance. Bounded input-prefix
save/restore is now connected in the request source, but whole-model prefix
acceptance is still pending. QSA-only logical truncation/append has separately
passed110 original-reference cases; it does not certify the whole target.

`rotary` materializes fixed text coefficients once at load time, preserving32
original F32 inverse-frequency bits and identical text positions on all axes.
CPU comparison against unchanged Transformers5.27.1 at11 lengths through33792
has max-absolute error5.9604645e-8. This is constant-generation evidence only.

## Evidence and remaining gates

Private reproducible captures and receipts are in `devlocal/qwen4-nvfp4/`.
They bind immutable source snapshots; newer work does not inherit their results.

| Component | Accepted evidence on Thor-1 | Remaining scope |
| --- | --- | --- |
| HC/PLE | Both profiles; original math, composed projections, Graph and history checks | Real checkpoint/model |
| Index preparation/selection | Original preparation through32K; public selection/preparation checks | Full checkpoint/model |
| Main paged Q/K/V |12 native cases and2 public checks | Full checkpoint/model |
| Sparse QSA |10 native fixtures;6 complete attention-layer references, both profiles; peer-destruction/reload and public Graph retention | Full checkpoint/model |
| GDN |18 preparation+12 recurrence cases;4 complete-layer references with append, Graph and commit | Fast prefill, partial commit, model |
| FP16 W4A4 |6 exact FP4/SF cases detect54 BF16-detour differences; constant and nonconstant composed MoE T1/4/129, Graph/readonly/canary | Full checkpoint/model |
| Direct F32/F16 casts |190470 exact IEEE values through real C ABI, Graph/readonly/canary | Current combined public product/model |

An additional supported sequential probe found a sparse lifetime error: after
preparing A and B of the same export, destroying B made A fail with launch400.
Generated wrappers use export-global kernel handles. The source now shares a
preloaded library until the last execution/Graph owner disappears, using a weak
cache to allow later unload/reload.32 host checks and subsequent native
peer-destruction/reload and public Graph-retention checks pass. These component
checks do not certify the full model or erase the recorded pre-fix failure.

The checkpoint's native chat encoder tokenizes protocol and user-data segments
separately. Its own README warns that `tokenizer-compat` Jinja can produce
different IDs, including literal `<think>` inside user text. The public CLI now
uses the native protocol, and the short BF16 diagnostic verifies its original
input IDs. Complete model/task-quality and tool-protocol acceptance remain
required; compatibility rendering must not replace the original reference.

Completion requires public CLI smoke coverage on the retained revision and
full gates for chunk/append/prefix state, MTP rollback and greedy parity, both
precision profiles' teacher-forcing and task quality, strict recipe reuse,
100-request resource bounds and same-board Edge performance.
Vision/video, DFlash, SSD PLE, low-precision QSA KV, concurrency and longer
context remain outside the initial deployment task. No model speedup is claimed.

Accepted component scope on Thor-1: source-profile QSA/GQA and GDN in BF16
and FP16. Six complete QSA fixtures cover T=1/4/129; four GDN fixtures cover
T=1/4, nonzero state, full commit and one-token continuation. Eager/Graph,
changed input and read-only checks pass. Native sparse attention also passes
ten fixtures through32K and peer-destruction/reload; the public regression
retains Graph resources after preparation/binding owners are dropped.
GDN uses FP32 Q/K and recurrent state, profile-rounded beta and sigmoid output
gating. The canonical scan proposes history/state separately from commitment.
Component GEMM fallback was explicitly allowed for correctness, without timing.
Full checkpoint inference, fast GDN prefill, partial-state verification, MTP,
public generation and model quality/performance remain unaccepted.

`mtp_input` binds the draft input prefix:2048-wide embedding RMS/projection,
8192-wide whole-bus feedback RMS, shared2048-wide hidden projection and unit
embedding injection into all four streams. All views/buffers are prepared
before forward. Six generated unchanged Edge-source references pass on Thor-1
in BF16/FP16 at T=1/4/129, including source-only/draft-only/both feedback,
eager/Graph, changed zero/restore and read-only checks. Worst relative L2 is
0.000175439 BF16 and0.000056386 FP16. Cold GEMM fallback was allowed only for
component correctness. This prefix does not implement a draft decoder,
proposal/position alignment, MTP acceptance or cache rollback.

`draft` composes that prefix, its independent HC/QSA/dense-MoE layer, final
HC mixer and shared head. `DraftState` owns independent KV/indexer storage and
sticky flags; `DraftPhase` binds stable token, position and feedback buffers.
It returns unnormalized F32 scores for linear greedy selection. Six original
Edge whole-draft references with original eager attention and dense MoE pass
on Thor-3 in BF16/FP16: T1/4 all head rows and T128 last head row, including
Graph, changed feedback, readonly inputs and zero flags. Generated weights
certify that composition only, not the complete checkpoint or MTP schedule.

`draft_runtime` prepares fixed row banks and transports hidden on GPU. The
request schedule teacher-forces target h[i] with token[i+1], retains the final
prompt pair until the root token is sampled, and uses prior draft hidden only
for proposal continuation. Target verification publishes exactly one input row
per emitted successor, ending at rejection, EOS or output budget. Proposal-only
draft rows are logically excluded and replaced with true accepted target
hidden before the next proposal. A separate neutral sampler selects drafts;
unreached verifier rows never advance the target sampler. The token-control
ledger and complete Rust metadata checks pass, but full-model greedy equality,
rollback, prefix reuse, quality and performance remain required.

Target `moe` explicitly selects full source-profile expert rounding. Its
router/shared composition and W4A4 execution pass six independent original
references in BF16/FP16 at T1/4/129, Graph/changed-input/read-only included.
Input FP4 codes and block scales are exact on the real129-token operator inputs.
This corrects observed fused-FC1/QDQ threshold errors without changing the
frozen gates. No complete checkpoint/model, task quality or speed is certified.

Short GDN verification binds `GdnBuffers::new_verifier` and publishes only
`GdnState::commit_prefix(k)`: zero accepts preserve state; partial accepts
select the FP32 recurrence checkpoint and four raw projection-history rows;
full accepts use the final proposal. Views and copy bindings are prepared
before traversal. Thor-1 passes four complete original-layer cases and fourteen
prefix/next-token checks in BF16 and BF16-source-to-F16 deployment, plus Graph
input changes and read-only/weight checks. Numerical thresholds are unchanged.
A broader arbitrary-F16-weight stress case exceeds its state bound by1.17359x
in both the prior scalar path and verifier. That failure is preserved and is
not claimed fixed; the pinned loader accepts BF16 source weights only. These
component results do not certify checkpoint/model quality, MTP or performance.

Prepared PLE FIFO proposals pass18 full-history and52 prefix/next-token checks
on Thor-3 SM110/CUDA13.2 in BF16 and FP16. Every byte matches independent CPU
concatenation/slicing, including Graph replay, changed inputs, canonical/source
read-only checks and zero acceptance. Full commits cover1/3/4/5/8/9/127/128/129
rows; verifier prefixes cover1..8. This certifies `PleHistoryProposal` only;
complete decoder/target verification, MTP rollback and performance remain
unaccepted. Private reproduction: `accepted-ple-history1/acceptance.json`.

The backend's canonical unquantized `PreparedDenseRoutedMoe` primitive is now
accepted independently for both profiles. Native original references cover
T1/4/128, with additional hot-expert M127/128 canary and public API cases.
Public Graph retention survives dropping preparation/input/weight owners.
It keeps canonical gate-then-up stacks and source-profile SiLU/product/combine
rounding. This does not certify the composed family MoE, complete draft or MTP.

`MoeBuffers::new_dense` now composes the router, canonical BF16/F16 draft
experts and shared expert without altering target W4A4 execution. Six complete
original dense-MoE references at T1/4/128 pass in both deployment profiles on
Thor-3/CUDA13.2, including exact routing IDs and Graph/changed-input/read-only
checks. Six existing original target W4A4 cases at T1/4/129 also pass after the
refactor, including mixed QSA/MoE AOT ownership and expert-byte preservation.
This is MoE composition evidence; full model quality/performance remain pending.


`state_checkpoint` prepares62 canonical/save pairs for target lexical context,
30 GDN projection histories and FP32 recurrences, and the PLE FIFO. The
request source keeps QSA storage in place and restores only an identical caller-
permitted prefix whose earlier rows were never overwritten. Cached last logits
and target hidden supply exact-prefix prompts and the held-back MTP pair. A
changed prefix, scalar/draft mode, early-position write or execution error
invalidates the key. The single-entry cache is prepared by
`LlmTrait::set_context_reuse(true)` at a clean request boundary.

Device helper tests cover both profiles with all62 copy pairs, clear/restore,
changed snapshot contents and100 real GDN Graph continuations with bit-exact
resumed state/output. Eight original-reference draft cases restore5/127 teacher
rows after reset and complete8/128 rows in eager/Graph. Three CPU tests check
identity/permission/lineage, bounded storage and every shifted teacher pair
through32768 tokens. These are component proofs; they do not certify complete
model prefix reuse, request-level MTP,100 whole requests, quality or speed.
Private evidence: `accepted-prefix-state1/acceptance.json`.

### Explicit state diagnostics

`Qwen4::diagnostic_forward` explicitly runs the ordinary full-logit forward for
a fresh scalar input of1..128 tokens with the default128 chunk limit, then
returns views of already completed embedding, decoder and final-mixer buffers.
Each selected phase bank runs once. The caller must copy diagnostic data before
resetting or forwarding again. Normal inference has no diagnostic hooks, extra
device allocations or transfers. This endpoint is for locating numerical
differences and does not replace the frozen teacher or quality acceptance.

`LayerPhase::diagnostic_tensors` additionally exposes25 existing decoder views:
input/output, both HC branches, attention contribution/residual, and MoE routing,
expert/shared contributions. It performs no computation or publication. Copy
completed views before replay/reset; reading unexecuted prepared storage is not
supported. Its actual BF16 decoder0 capture is anchored to the ordinary full
target above; it does not certify other layers or profiles.

`Qwen4::diagnostic_forward_layer(ids, layer)` uses that same fresh scalar,
default-chunk,1..128-token contract and admits layer indices0..39. It returns
available completed per-layer PLE/HC/attention/MoE views; normal forward remains
unchanged. Existing43-boundary and25-view APIs keep their schemas. Layer1 exposes
48 views including its integer PLE lookup indices, eight PLE math boundaries,
embedding/bus and twelve GDN intermediates. Preserve integer dtype when copying
indices: the actual29-token case includes159197041, which cannot be represented
exactly in FP32.

The actual native/source layer1 captures preserve each prior complete head,
layer input and layer output bitwise; five rejected requests leave position
unchanged. All464 lookup indices, FP8 embeddings, PLE projections, gated values,
convolution, contribution and output bus match bitwise. PLE query normalization
differs at one BF16 value, but the difference disappears at its gate. Attention
HC is exact. GDN QKV/Z/A/B, V, decay and beta are exact; normalized FP32 Q/K have
relative L2 around4.3e-8, core differs at12 BF16 values, gated core at11 and
the final projection at10. Only four post-attention residual values differ;
MLP-HC and W4A4 then amplify the difference to the recorded layer output.
These are additional-reference diagnostics, not quality acceptance or speedup.
Evidence: `devlocal/qwen4-nvfp4/layer1-detail1/results1/`.

`GdnBuffers::diagnostic_tensors` exposes12 completed phase views without
changing the forward path: QKV/Z/A/B projections, normalized FP32 Q/K,
V, decay/beta, recurrent core, gated core and final projection. Its BF16
actual-input16/8/4/1 capture reproduces the prior complete native output bitwise.
The isolated original source likewise reproduces its complete-source output
bitwise after explicitly matching the frozen reference's TF32 False/False
policy. The NVIDIA Torch image defaults both flags to True; the first isolated
source run omitted them and failed its output anchor. That failure is retained.
The already-passing native capture was reused, without rebuilding or rerunning.

On these actual inputs, QKV/Z/A/B, V, decay and beta are bit-exact. Normalized
FP32 Q/K relative L2 is about4.57e-8. Only20 of118784 BF16 core values differ,
followed by18 gated values and158 of59392 final projection values. An independent
CPU/FP64 recurrence using the captured source Q/K is closer to the native value
at17 of those20 core differences; using native Q/K gives18 of20. This additional
mathematical diagnosis does not replace either BF16 reference or any threshold,
and does not establish whole-model accuracy. Evidence:
`devlocal/qwen4-nvfp4/gdn-actual-detail1/results2/`.

An additional control selects the same pinned source's original recurrent
function instead of its chunk function. All nine pre-core tensors and nine
weight hashes remain exact. Native versus this recurrent core differs at six
values (max absolute1.49e-8), gated output at five values, and the complete
GDN projection output is bit-exact. Thus the previously observed158 output
differences follow the source execution's floating-point path; they do not
establish a native GDN algebra error. This control is retained alongside the
original chunk reference, not adopted as acceptance evidence.

Four complete29-token source controls retain both BF16 reduction policies and
full29 versus16/8/4/1 traversal, always selecting the pinned recurrent function.
All effective states are finite. With the original reduced-BF16 policy and
matching chunks, native decoder0 is bit-exact; the first remaining boundary is
decoder1 (the PLE layer), relative L2 0.000643789. Decoder2 reaches0.00878587
and final mixed hidden0.446605. Mean KL to unchanged native logits is0.354923;
this is a comparison with a different source execution, not a native accuracy
improvement. Source self-chunk mean KL remains0.398598 with reduced-BF16 and
0.534338 without it. No policy is selected for acceptance from these controls;
all original captures and thresholds remain unchanged. Evidence:
`gdn-actual-detail1/results3/` and `gdn-actual-detail1/model4/`.

`state_audit::StateAudit` uses existing safe device views and explicit host reads
outside request/performance timing. It checks finite BF16/FP16/FP32 state, the two
native lexical IDs and zero error flags. For QSA it reads only the valid key/value
prefix, raw index rows and complete four-token compressed groups. Unwritten pool
pages and incomplete group storage are excluded. This adds no inference kernel,
model arithmetic or default request work.

The in-development `Qwen4::audit_effective_state()` connects target GDN/PLE/QSA,
independent draft state/ready feedback, and initialized valid-prefix snapshots.
It rejects invalidated requests. Unpublished prefix buffers and uninitialized
feedback are excluded. Each tensor record includes a SHA-256 digest of the
already-read effective bytes in its storage dtype. These digests support exact
state comparisons without another device transfer or any request-path work;
unwritten cache capacity remains excluded. Passing this diagnostic does not
prove numerical parity, MTP rollback, lifetime, task quality or performance;
full-checkpoint acceptance
of the complete runtime remains pending.


#### Prepared routed-expert Graph operations

The backend provides two explicit operations without changing the public eager
model defaults. `PreparedSourceExactMoeGraph` uses scalar-equivalent T1/T2/T4
reductions. `PreparedSourceGroupedMoeGraph` retains ordinary grouped expert row
counts for1..128 rows. Both preserve checkpoint W4A4 QDQ and use FP32 expert
products; neither is a performance-qualified FP4 Tensor Core path.

On Thor-1 with pinned cuBLAS13.3, the grouped operation passes72 real layer0
cases across BF16/F16 and12 sizes, with ordinary grouped eager output parity,
operand/workspace/weight/context owner drops and allocation churn. This is an
operator qualification, not whole-model Prefill/MTP/Graph acceptance.

The maintained test is `tests/qwen4_source_grouped_graph.rs`. With an exclusive
GPU lease and the matching pinned runtime, set `APXINF_QWEN4_CHECKPOINT` to the
NVFP4 snapshot and run:

```bash
NVIDIA_TF32_OVERRIDE=0 APXINF_CUDA_ARCH=sm_110 cargo test --release \
  -p apxinf-model --features cuda --test qwen4_source_grouped_graph -- --ignored \
  --exact source_grouped_real_experts_graph_retains_owners_and_context --test-threads=1
```

The maintained model-crate target also executed successfully on Thor-1: one
exact-filtered test, zero ignored tests, all72 real-expert cases and replay after
dropping the original CUDA context and allocating through a new context. The
test source SHA256 is `04b65718abf2c6e1815e6203aafc66f4a0526764b0749ac461885edd7c02edb2`;
the executable SHA256 is `2fb1cb16f2c2f8b0de00e827d870479e4f1f4d128de7f08e801ea55d16f9994b`.
Private evidence is under `qsa-precision267/grouped-delivery447/run1/`; the earlier
standalone qualification remains under `qsa-precision267/grouped-api441/run1/`.
Neither run certifies whole-model Graph, MTP, task quality or performance.
