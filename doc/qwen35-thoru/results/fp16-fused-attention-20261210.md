# Thor-U FP16 fused attention and batched verification — 2026-12-10

The opt-in FP16 text configuration now uses half suffix FMHA, a half-cache
specialization of the original fused MR attention core, and real batched MTP
verification. The requested 16384-token initial KV + 4096-token append +
1024-token output passes scalar/MTP exact token equality in every formal run.
Weights/scales remain the same FP8/NVFP4 checkpoint. Dense activations, target
and draft KV, and convolution state remain FP16; recurrence remains FP32.

## Implemented dispatch and dtype boundaries

| Stage | Input → output | Implementation |
| --- | --- | --- |
| Large target prefill | FP16 Q `[1,M,16,256]`, K/V `[1,L,2,256]` → FP16 `[1,M,16,256]` | Half specialization of the existing suffix-causal TMA/2-CTA FMHA; no BF16 temporary KV |
| Target decode/verify | FP16 Q/gate `[R,16,256]`, KV `[capacity,2,256]` → FP16 `[R,16,256]`, `1≤R≤4` | Shared MR core: GQA sharing, 32-key tiles, register prefetch, half MMA, FP32 partial statistics/output, split reduction and fused gate |
| Draft attention | FP16 Q `[1,16,256]` and persistent FP16 KV → FP16 same Q shape | Same fused MR core; device-visible valid-length/causal-position metadata supports prepared Graph replay |
| Small FP8 projection | E4M3 A `[R,K]`, W `[N,K]`, FP32 scale → FP16 `[R,N]`, `2≤R≤4` | One warp per output channel; rows share weight loads and retain the scalar GEMV's FP32 pair/reduction order |
| MTP target traversal | Four rows per layer, including GDN checkpoints and routed MoE | Prepared batched phases; no whole-model scalar row replay for text. Image verification retains the previous rowwise contract |

The FP16 fused attention is a typed specialization of the dynamic-FP8 core;
it does **not** put FP8 KV into the FP16 configuration. FP16 loads replace FP8
loads/expansion/scaling. The BF16/FP8 IO policy retains the original arithmetic
and dispatch. FP16 uses one 256-key split and one QK partition order across
scalar and 2–4-row calls, including the 8K boundary. The attention result rounds
to FP16 before the fused sigmoid gate, and the gated result rounds to FP16.

Simply enabling batch verification was insufficient. At long context, scalar
FP8 GEMV versus M4 Tensor Core projection rounding differences were amplified
by quantization and MoE routing; the first output mismatch occurred at token
index 3. The new small-row projection preserves scalar arithmetic while doing
the rows together. After correction, the selected four teacher-forced rows
match all 40 layer hidden states, final normalization and LM-head inputs
exactly. LM-head logits retain small accumulation differences (relative L2
about 3e-5); exact greedy token equality is independently checked for all
1024 outputs. No precision/parity threshold was relaxed.

## Formal timing

Thor-U: SM101, 14 SMs, CUDA/driver 12.8, cuBLASLt 120804, GPU 1530 MHz;
CPU minimum clocks pinned to their configured maxima. Same checkpoint and
deterministic token input, fixed MTP depth 3, explicit frozen recipe banks,
Graph/prepared phases enabled, no autotuning or profiler during timing.
Each row uses 2 warmups and 5 measured iterations. Prefix setup is excluded;
prefill includes first-token argmax, decode covers the remaining 1023 intervals.
TPOT is median decode milliseconds divided by 1023.

| Configuration | Prefill median / p95 (ms) | Decode median (ms) | TPOT (ms) | Decode token/s |
| --- | ---: | ---: | ---: | ---: |
| BF16 activations + dynamic-FP8 KV, scalar (same native build) | 664.979 / 666.730 | 15462.959 | 15.115 | 66.158 |
| Earlier FP16 scalar, generic attention | 926.876 / 931.450 | 26632.856 | 26.034 | 38.411 |
| Earlier FP16 MTP3, rowwise verification | 936.752 / 937.172 | 44686.434 | 43.682 | 22.893 |
| New FP16 scalar | 669.557 / 671.803 | 15997.472 | 15.638 | 63.948 |
| New FP16 MTP3, batched verification | 677.366 / 679.321 | 11431.065 | 11.174 | 89.493 |

Relative to the earlier FP16 configuration, scalar prefill latency falls
27.76% and TPOT falls 39.93%; MTP prefill latency falls 27.69% and TPOT falls
74.42%. New MTP throughput is 39.95% higher than new FP16 scalar and 35.27% higher
than the affected-case BF16/dynamic-FP8 scalar rerun. FP16 scalar remains
3.46% slower in TPOT than that reference. The reference rerun is needed
because extraction of the shared native core changes its compiled artifact;
this is one affected case, not a new baseline matrix. These are
configuration comparisons: attention arithmetic can change free-running tokens
and MoE routing. They are not an isolated causal estimate for one kernel or
dtype conversion. See the frozen [earlier comparison](fp16-storage-20261210.md).

All new formal iterations have digest `13994932f092040a`, with zero warmup or
measurement divergence. Each MTP run has 332 rounds, 996 proposed tokens,
692 accepted proposal tokens, 1328 target-verified rows, 1023 committed target
rows and 305 rolled-back rows. Acceptance by depth is `[284,246,162]`.

## Numerical comparison with the selected scalar reference

The BF16/dynamic-FP8 scalar target writes all 248320 vocabulary logits for
1024 steps. FP16 is teacher-forced the same tokens; reference IDs exactly equal
the baseline formal run. All logits are finite and both recipe banks remain
unchanged. The reference is the existing quantized target, not an FP32 oracle.

| Rows | Relative L2 | Cosine | MAE | Max absolute | Mean KL(reference→FP16) | Top-1 agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Appended prefill, 1 | 0.094833 | 0.995711 | 0.138187 | 0.812500 | 0.0144492 | 0/1 |
| Decode, 1023 | 0.249562 | 0.968693 | 0.336181 | 10.945313 | 0.00278705 | 1020/1023 |
| All, 1024 | 0.249464 | 0.968718 | 0.335988 | 10.945313 | 0.00279844 | 1020/1024 (99.6094%) |

Mean reference-token NLL delta is +0.00230240 over all rows. The first-token
argmax differs, so free-running tokens and expert-routing workloads differ
between the precision configurations. These metrics quantify numerical
variation; no benchmark/task-quality improvement is claimed. FP16's own
scalar/MTP 1024-token equality is a separate protocol gate.

## Validation and scope

- Independent CPU-reference attention checks cover nonzero asymmetric Q/K/V,
  1–4 rows, key lengths 1/127/128/129/255/256/257/8192/8193/20480/21507,
  suffix-prefill tails, early causal positions and changing runtime metadata.
  Checks include eager and repeated Graph replay, input read-only behavior,
  output redzones and invalid/alias rejection.
- The 2–4-row FP8 projection passes scalar bitwise equality, independent
  selected-column CPU checks, Graph replay and read-only checks at non-square
  checkpoint dimensions, including `[N,K]=[8192,2048]` and `[2048,4096]`.
- Target/draft state protocol passes 18 depth/partial-accept cases, including
  snapshots, rollback and full-materialization boundaries, after the projection
  correction. This checks state-copy protocol, not an independent GDN math oracle.
- Seven existing BF16/dynamic-FP8 attention tests pass with unchanged tolerances.
  The selected formal BF16/dynamic-FP8 **scalar** reference remains separate
  from its previously failing MTP mode; that MTP mode is not requalified here.
- `APXINF_QWEN35_CUDA_GRAPHS=1` captures the normal decode, draft and batched
  verifier phases. `APXINF_QWEN35_VERIFY_GRAPHS=0` is the qualified setting.
  The latter flag enables an optional bring-up self-check, not Graph execution;
  setting it to 1 currently fails its hardcoded BF16 input upload in FP16 mode.
  It is outside the accepted configuration.

Separate untraced 2-warmup/3-measurement operator screening, with prepared
baseline executions and unchanged recipe hashes, measured these Graph wall
intervals (launch supply and synchronization included, not pure kernel time):

| Fixed input | Earlier operator (ms) | New operator (ms) | Ratio |
| --- | ---: | ---: | ---: |
| FP16 prefill Q=16384, K=16384 | 68.640 | 22.728 | 3.02× |
| FP16 appended prefill Q=4096, K=20480 | 38.619 | 12.634 | 3.06× |
| FP16 draft, capacity=21507, valid=20481 | 12.125 | 0.203 | 59.62× |

## Paired NSYS and representative NCU

`paired-profile-1795928344` records the entire 4096-token appended prefill and
31 subsequent decode intervals after the same 16K initial KV, for old and new
FP16 MTP configurations. One warmup is excluded using `cudaProfilerStart/Stop`;
Graph nodes are traced. This targeted diagnostic is separate from the full
1024-token formal measurement above. The old/new greedy trajectories differ,
so their MTP round counts are 11/14. Kernel-time sums are not critical-path
shares, model latency, or a full-stage hardware-utilization percentage.

| Trace / kernel group | Instances | Sum of kernel time (ms) |
| --- | ---: | ---: |
| Old target FA2, appended prefill plus rowwise verification | 450 | 901.949 |
| Old draft score / serial softmax / values | 38 each | 448.211 combined |
| New half suffix FMHA, appended prefill | 10 | 126.517 |
| New target fused MR, four rows | 140 | 31.284 |
| New draft fused MR, one row | 46 | 7.628 |
| New fused-attention split reduction/gate, target plus draft | 186 | 2.125 |
| New scalar-order FP8 projection, four rows | 1820 | 150.670 |

The old verifier makes 40 full-attention calls per round (four scalar rows ×
ten attention layers); the new verifier makes ten batched calls per round.
The trace independently confirms half suffix-FMHA dispatch and both target
and draft fused-MR dispatch. The fixed-input operator screen above isolates
the attention improvement without relying on these differing output trajectories.

`ncu-root-1795929293` profiles read-only operator fixtures on the final binary,
with the same dimensions, fixed 1530 MHz, cache flushing enabled and ten replay
passes per selected launch. Tests complete successfully under instrumentation;
recipe hashes do not change. Four-row attention covers six grid sizes including
20K, and four-row projection covers four non-square geometries. Selected
representative rows are below; the [machine-readable receipt](fp16-fused-attention-20261210.json)
retains every sampled instance and the original metric names.

| Kernel / shape and dtype | NCU duration (ms) | SM throughput proxy (%) | Tensor active / elapsed (%) | L2 throughput (%) | DRAM throughput |
| --- | ---: | ---: | ---: | ---: | --- |
| Suffix FMHA, FP16 Q=4096 / K=20480 | 12.594 | 72.23 | 56.53 | 31.71 | unavailable |
| MR core, FP16 Q=1 / valid=20481 / capacity=21507 | 0.175 | 28.12 | 13.14 | 40.87 | unavailable |
| Split reduction/gate, FP32 partials → FP16 Q=1 | 0.028 | 2.83 | 0 | 8.34 | unavailable |
| MR core, FP16 Q=4 / valid=20480 | 0.229 | 40.69 | 20.05 | 31.24 | unavailable |
| Projection, E4M3 A `[4,2048]` / W `[8192,2048]` → FP16 | 0.143 | 82.43 | 0 | 19.99 | unavailable |

SM throughput is `sm__throughput.avg.pct_of_peak_sustained_elapsed`; it is not
an achieved-FLOPs/peak-FLOPs ratio. Tensor activity is a separate pipe-cycle
metric, not the same utilization measure. The canonical small projection uses
SIMT arithmetic and therefore has zero Tensor Core activity despite substantial
SM activity. Large prefill still uses the original low-bit Tensor Core GEMMs.
L2 throughput measures the cache domain. This installation does not export the
requested `dram__throughput`/DRAM-byte metrics: unavailable is not zero, and L2
must not be relabeled as DRAM bandwidth utilization. Replay durations here are
diagnostic values, not additional formal performance samples.

Initial unprivileged NCU invocations returned an insufficient-privilege warning
without launching the test; those contain no accepted counters. The accepted
capture elevates only NCU while the ordinary user controller retains the shared
board lease. Its process inventory includes privileged descendants, so the
resource guard continues to reject unrelated GPU owners. An earlier ancestry
tracking failure is retained as excluded diagnostic evidence.

The model-family boundary checks pass. The CUDA architecture checker has one
remaining pre-existing base violation: `native/adapters/preprocess/planning_bf16.cu:93`
defines a kernel in an adapter. The same line exists in `8872da74`; this change
does not add an allowlist exception or alter that unrelated kernel.

## Reproduction and artifact identity

Implementation base: `8872da74d2bac0429d16951bf167896ff01dba3b`.
Tested implementation tree (before documentation and import-order formatting):
`a8cf5530ffe6e02acc3a3b0ff02a131a5d5bbf62`.
Final build receipt: `build-api-1795928123/binaries.json`.
Context benchmark SHA256:
`9ce6e05eaea1ec7f14d59a78b67661e983db6bc89fd127bc9a58a8d12df5a801`.
Precision comparator SHA256:
`cc345f127cd0dd5d80311950dcdd302ba60cf9ffc18d819fec737c0443b66316`.
The final build changes only the public Rust helper name to the dtype-neutral
`qwen35_decode_attention`; `native-archives.json` proves byte-identical native
archive SHA256 `b0b54010c9f9e7dbd58c5341453ea37913fdd68de25824d8eca8284275381f2e`.
The numerical comparator receipt predates this API-only rename and uses
`build-1795926791` / comparator SHA256
`a54a039fbc7c63ddb96de85aafe799ecc19f65cbfa9f910d14bb72646117eec3`.

On Thor-U, run root is
`/opt/data/users/ChenxiHe231/work/qwen36-fp16-fused-attention/run-20261210`;
the checkpoint is reused at `/opt/data/models/Qwen3.6-35B-A3B-NVFP4`.
The unchanged earlier run is under `work/qwen36-fp16-trt-ab/run-20261210`.
The candidate bank starts from the earlier untraced qualified bank; no recipe
is retuned during formal measurement. `recipes.json` records before/after hashes.

```sh
export APXINF_QWEN35_CUDA_GRAPHS=1
export APXINF_QWEN35_VERIFY_GRAPHS=0
export APXINF_QWEN35_MTP_FIXED_DEPTH=3
export APXINF_REQUIRE_RECIPES=1
# Use the shared board lease and resource controller for hardware work.
qwen35_context_bench /opt/data/models/Qwen3.6-35B-A3B-NVFP4 \
  --qwen35-activation-storage fp16 --qwen35-kv-cache fp16 \
  --qwen35-draft-kv-cache fp16 --qwen35-moe-activation nvfp4 \
  --tuning-dir /absolute/path/to/recipes-candidate \
  --prefix-tokens 16384 --input-tokens 4096 --max-new 1024 \
  --kv-capacity 21507 --mode both --warmups 2 --repeats 5 \
  --tokens-output /absolute/path/to/tokens.json
```

Raw local receipts are in this checkout's `devlocal/fp16-fused-attention/results/`.
Accepted final-artifact model timing: `formal-1795928334`
(the prior API-name build also passed as `formal-1795927536`); independent zero-warmup parity gate:
`long-parity-gate-1024-1795927418`; post-correction state protocol:
`protocol-strict-1795927351`; projection check: `projection-check-1795927049`;
initial attention reference/Graph checks and screening: `operators-1795924228`;
affected scalar baseline: `baseline-1795927590`; full-vocabulary precision:
`quality-1795928025`.
Run IDs use the board clock, which lags the client; durations use monotonic
clocks. Raw evidence retention is through 2027-01-09.

Closeout scanned 592 processes' cwd/exe/fd/maps with no occupied cache paths or
permission omissions before unmounting the task-private compilation tmpfs.
GPU policy, CPU minimum clocks and the 7380-page pool are restored; no compute
owners remain. Retained new-run footprint is 304 MiB, with 20.566 GB available
on data and 8.828 GB on root. No staging or files over 1 GB remain. Weights and
earlier frozen evidence were neither copied nor removed; the board did not
reboot during this continuation.
