# Qwen3.6-35B-A3B-NVFP4 on Thor-U


Latest fully fresh Thor-U 5.0/6.0 comparison: [11-case counterordered benchmark](AIOS6_FRESH_ABBA_THORU_20261211.md).

Controlled Thor-U A/B and corrected historical provenance: [AIOS6 regression diagnosis](AIOS6_CONTROLLED_AB_THORU_20261211.md).

Historical AIOS snapshot and conditional roofline references: [ApxInf6.0 on Thor-U](AIOS_APXINF6_THORU_20261210.md).

Current-main integration and validation limits: [Final branch rebase](REBASE_MAIN.md).
This guide covers the `Qwen3.6-35B-A3B-NVFP4` checkpoint installed on Thor-U.
Its Hugging Face architecture metadata remains `qwen3_5_moe`, so the internal
Rust module and registry name continue to use `qwen35`; that name must not be
interpreted as support for the older `txn545/Qwen3.5-35B-A3B-NVFP4` checkpoint.
The guide includes fast builds,
the fixed 4,096-token benchmark, precision comparisons, text generation and
the OpenAI-compatible server.

> **Historical observations; current acceptance uses the model-microbench gates.**
>
> Historical cache-warm 4,096-token “FP8 prefill” runs under the 1206 MHz
> cap recorded 1.02–1.06 s TTFT (3,874–4,008 input tokens/s). These are historical
> shape-specific observations with their own revision/configuration, not the
> current 15-case matrix or evidence that every previous host failure had one
> clock-related cause. Keep clock-policy observations separate from the OOM
> incident in [MODEL_MICROBENCH_RECOVERY.md](MODEL_MICROBENCH_RECOVERY.md).
> Reapply and read back the baseline clock policy after every reboot.
>
> Earlier scalar repeat divergence prompted investigation of attention split
> selection. Attention autotuning has not been established as its sole cause;
> current precision checks also retain unresolved repeatability evidence.
> See [MODEL_MICROBENCH_PRECISION.md](MODEL_MICROBENCH_PRECISION.md) and
> [MODEL_MICROBENCH_USAGE.md](MODEL_MICROBENCH_USAGE.md) for current acceptance.

## 1. Connect and prepare the environment

Connect to Thor-U directly and enter this branch's checkout:

```bash
ssh thor-u
cd /opt/data/dev/apxinf-qwen35-thoru-perf
```

### Required build/inference memory split

Thor-U uses system RAM for both host processes and CUDA allocations, while the
CUDA runtime draws from the reserved HugeTLB pool. Never compile CUDA code with
the inference-sized pool still reserved: parallel `cicc` processes can exhaust
the remaining ordinary memory and trigger the system OOM killer.

Use the guarded build phase described in
[MODEL_MICROBENCH_USAGE.md](MODEL_MICROBENCH_USAGE.md). It holds the shared GPU
lock, refuses to shrink an in-use pool, retains **2048 HugeTLB pages (4 GiB)**,
requires at least 24 GiB of ordinary available memory, and limits both Cargo
and the native CUDA worker pool to two jobs. **Do not set the pool to zero**:
on this DriveOS installation the CUDA context failed with zero pages and
initialized with 2048 pages in a controlled check.

Finish all native builds before allocating the inference pool. An optional
`--inference-pages 20480` on the last successful guarded build requests 40 GiB,
checks the actual allocation, and retains at least 8 GiB of ordinary available
memory. A failed or partial request rolls back to the small build pool; it does
not start inference. Recheck the GPU clock policy after every reboot.

The [recovery record](MODEL_MICROBENCH_RECOVERY.md) distinguishes the observed
OOM incident from earlier clock-related failures and documents recovery and
prevention. Do not stop another user's processes to reclaim memory.

Set the remaining build and checkpoint paths once per shell:

```bash
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
export CARGO_TARGET_DIR=/opt/data/dev/apxinf-qwen35-mtp-serving/target
export QWEN35_CHECKPOINT=/opt/data/models/Qwen3.6-35B-A3B-NVFP4
```

The branch caches native CUDA objects by command line and dependency
fingerprint, and the `qwen35-cuda` feature avoids compiling the unrelated
legacy CUDA runtime. Incremental builds therefore reuse unchanged CUDA objects;
a cold build uses at most two native workers. Do not raise either job limit on
Thor-U even when more CPU cores are idle.

The checkpoint directory name is not used for dispatch. Its `config.json`
must identify `qwen3_5_moe` / `qwen3_5_moe_text` and use ModelOpt
`MIXED_PRECISION`: static FP8 main-model attention/GDN projections, NVFP4
MoE and `lm_head`, and BF16 MTP tensors. The old all-NVFP4/BF16-mixer
`txn545/Qwen3.5-35B-A3B-NVFP4` layout is incompatible.

## 2. Build

Use the guarded release build for the current model matrix. It builds both
benchmark examples and records the actual ELF identities:

```bash
python3 scripts/build_qwen35_thor_benchmarks.py --plan --target-dir "$CARGO_TARGET_DIR"
python3 scripts/build_qwen35_thor_benchmarks.py --execute --target-dir "$CARGO_TARGET_DIR"
```

The guard targets these two examples. CLI/server/check snippets later in this
guide are reference argv outside that target set; queue any such compilation
separately in the same owned, locked small-pool phase with the same memory and
two-worker limits. Complete all builds before reserving the inference pool.

Always use `qwen35-cuda` for this model. The broader `cuda` feature enables all
CUDA model families and intentionally links the legacy `apxinf-cuda` runtime;
it is not required by Qwen3.6. A completely empty target directory must still
compile `apxinf-cuda-new` once. Later builds reuse native objects across Cargo
examples, checks and tests, so do not run `cargo clean` during normal iteration.

Confirm that the Qwen-only dependency graph does not contain the legacy crate:

```bash
cargo tree -p apxinf-model --features qwen35-cuda \
  --edges normal,build | grep apxinf-cuda
```

The output should contain `apxinf-cuda-new` only.

## 3. Standard benchmark: 4096 prompt + 256 output

> **Run the benchmark from the repository root.** The attention/GEMM tuning
> recipe cache directory is built as a *relative* path
> (`adapters/runtime.cpp:41` returns `configs/tuning/nvidia/<family>-sm<cc>/...`),
> so it resolves against the process working directory. Launching from
> elsewhere silently starts with a cold recipe cache, which changes both the
> first-iteration timings and which kernels get selected.

The benchmark generates a deterministic prompt of exactly 4,096 token IDs,
loads the model once, performs two warmups, then records five iterations. EOS
stopping is disabled, so every successful iteration emits exactly 256 tokens.

Development binary:

```bash
"$CARGO_TARGET_DIR/debug/examples/qwen35_mtp_bench" \
  "$QWEN35_CHECKPOINT" \
  --device 0 \
  --max-new 256 \
  --warmups 2 \
  --repeats 5 \
  --mode both \
  --qwen35-moe-activation nvfp4 \
  --qwen35-kv-cache bf16 \
  | tee qwen35-4096x256-nvfp4-bf16.jsonl
```

For the release binary, replace `debug` with `release` in the executable path.

`--mode both` runs the scalar target decoder and the MTP path in the same
process, then requires exact token equality between them. Use `--mode scalar`
or `--mode mtp` when measuring only one path.

The logical sequence starts at 4,096 positions and reaches approximately
4,351/4,352 positions while generating 256 tokens. The implementation admits
a capacity of 4,355 positions because MTP needs three temporary lookahead
slots; those slots are not additional emitted tokens.

Each output line is JSON. Summary records include median/P95 TTFT, prefill
tokens/s, generation tokens/s and MTP acceptance counters. Iteration records
also include an FNV-1a token digest for repeatability checks.

### Tune once before measuring or serving

Recipe misses must not trigger tuning inside the first business request. Use
the HTTP server itself for one explicit **sampling-only** warmup pass, so the
warmup exercises the same path as AIOS. Always supply an absolute recipe
directory; this also makes a copied binary independent of its working directory:

```bash
export APXINF_TUNING_DIR=/opt/data/apxinf/qwen35-recipes
mkdir -p "$APXINF_TUNING_DIR"

APXINF_QWEN35_CUDA_GRAPHS=1 \
APXINF_QWEN35_GRAPH_GDN=full \
"$CARGO_TARGET_DIR/release/apxinf" serve \
  --model "$QWEN35_CHECKPOINT" \
  --model-name qwen3_5_moe \
  --served-model-name qwen3.6-35b-a3b \
  --device cuda:0 --dtype bf16 \
  --qwen35-moe-activation nvfp4 --qwen35-kv-cache bf16 \
  --host 127.0.0.1 --port 8000 \
  --max-input-tokens 20000 --max-output-tokens 4096 \
  --enable-context-reuse \
  --autotune \
  --tuning-dir "$APXINF_TUNING_DIR"
```

After the server is healthy, send one representative AIOS request with its real
roughly 13K system/tool prefix and at least two output tokens. The request must
explicitly use `temperature=1.0`, `top_k=20`, and `top_p=0.95`. Stop this warmup
server, then start the production server **without** `--autotune`, using the
same `--tuning-dir`. Valid exact-key recipes are restored without benchmarking.
Unseen NVFP4 GEMM shapes use the one-CTA CUTLASS baseline; unit-scale FP8 GEMM
uses a zero-workspace CUTLASS baseline instead of expanding weights to BF16.
Eligible exact-view
KV-cache attention uses fixed-config FA2; neither requires online tuning.
Fallback executions are not written as tuned winners. Warm up representative
AIOS prompt/binding shapes with `--autotune` before measuring optimized latency,
and report whether a measured request used a recipe or a baseline.

Prepared cuBLAS GEMMs share a handle per preparation thread/device/stream while
retaining independent graph workspaces. Thor's library handle itself reserves
about 64 MiB; creating one per GEMM can exhaust the device pool while preparing
the MTP verifier, even though the reported operator workspaces are small.
Serving admission includes input, output budget and three MTP lookahead slots:
for a Harness input cap of 32,768, use `--max-input-tokens 32768` and explicitly
set the output budget (for example `--max-output-tokens 1024`). Reapply the GPU
clock cap above after reboot and reserve a sufficient HugeTLB pool before load.

## 4. Supported runtime precision choices

BF16 target KV remains the current precision baseline. Explicit FP8 KV is
implemented: the builtin loader and context benchmark read `hf_quant_config.json`;
`config.rs::parse_trt_fp8_kv_cache_scales` requires `MIXED_PRECISION` / `FP8`
manifest flags and returns unit K/V dequantization defaults `(1.0, 1.0)`.
Missing/invalid manifests or an FP8 runtime without scales fail validation.
These are deployment defaults from source, not serialized per-layer checkpoint
calibration or verified TRT engine-export parameters. Storage/attention and
long-Agent quality must pass their separate gates before FP8 results are accepted.

| Arguments | MoE execution | KV-cache storage |
| --- | --- | --- |
| `nvfp4` + `bf16` | W4A4, runtime NVFP4 activations | BF16 |
| `bf16` + `bf16` | W4A16, BF16 activations | BF16 |
| `nvfp4` + `fp8` | W4A4, runtime NVFP4 activations | FP8, unit defaults; acceptance pending |
| `bf16` + `fp8` | W4A16, BF16 activations | FP8, unit defaults; acceptance pending |

The MTP draft has a separate KV cache. `--qwen35-draft-kv-cache` selects `fp8`
(the unchanged default) or `bf16`; the latter currently requires target BF16
KV and text-only requests. Its BF16 path uses a live-prefix FA2 correctness
reference and has no accepted performance or GPQA result yet. Record target and
draft KV dtypes independently when reporting precision or Decode throughput.

Do not compare runs with different `--mode`, warmup count, repeat count, power
mode or thermal state.

## 5. Text generation

Build the Qwen-only CLI:

```bash
cargo build --features qwen35-cuda
```

Run sampling generation with the model's recommended parameters:

```bash
"$CARGO_TARGET_DIR/debug/apxinf" generate \
  --model "$QWEN35_CHECKPOINT" \
  --model-name qwen3_5_moe \
  --device cuda:0 \
  --dtype bf16 \
  --qwen35-moe-activation nvfp4 \
  --qwen35-kv-cache bf16 \
  --sample \
  --temperature 1.0 \
  --top-k 20 \
  --top-p 0.95 \
  --seed 123 \
  --max-tokens 256 \
  --prompt "Explain the main trade-off between latency and numerical precision."
```

Use only a supported row from the table above.

### Length-limited tool calls and short follow-ups

When generation reaches `max_tokens` inside a Qwen tool call, HTTP and SSE
responses return `finish_reason="length"` and the unfinished protocol as text.
Incomplete arguments are never published as an executable tool call. Completed
calls preceding an unfinished call are retained, including calls already sent
over SSE. Normal completed calls keep `finish_reason="tool_calls"`; malformed
responses that did not reach the length limit still return a protocol error.

For long text prompts, the MTP cache normally retains a checkpoint before a
64-token volatile tail. If a restored prefix leaves at most 64 new tokens,
the runtime appends that suffix directly instead of rewinding or creating a
redundant checkpoint. The supplied suffix remains non-empty and is evaluated
exactly once. This is a serving correctness fix, with no model speedup claim.

### Image input

The visual-output gate passes on Jetson Thor against the frozen Hugging Face
CPU BF16 eager reference (finite, cosine >= 0.999, relative L2 <= 0.02).
Red, natural photo, OCR, two non-square images and packed photo+OCR outputs
match the reference element for element; packing preserves each image's output.
The ordered visual GEMM now uses conflict-free shared tiles, register reuse and
native flush-to-zero arithmetic while retaining the same pairwise reduction.
On Thor-3, the measured warm model TTFT falls by 59–61% for the tested single-
and two-image dynamic-FP8 requests; see [image performance acceptance](IMAGE_INPUT_PERFORMANCE.md)
for the exact scope, precision checks and reproduction procedure. The same note
also records the subsequent attention scheduling change against `9f7aecd2`
and its reverse-order confirmation.

The Qwen3.5/3.6 MoE runtime accepts up to 16 ordered static images per request. It loads the
checkpoint's BF16 `model.visual.*` weights on the first image, replaces image
placeholder embeddings, and uses three-axis mRoPE in prefill and continuation.
Neutral greedy image requests enter the native MTP schedule, including target
Graph decode and verification phases. Shifted MTP teacher forcing consumes the
image-replaced embeddings and multimodal positions. Image MTP verifies target
rows using the selected one-row GPU decoder, retaining each configured KV
precision and Graph phases. This preserves scalar arithmetic; the batched text
verifier is numerically different on long multi-image answers. Rowwise image
verification is a correctness path, with no claimed MTP speedup; the existing
adaptive scheduler may finish with scalar decode. Dynamic FP8 scalar decode
retains its native fast kernels. Sampling uses target-only generation. With `--enable-context-reuse`, image requests
validate processed-pixel/grid identity and reuse compatible text/image prompt
state and bounded visual results; see [image context reuse](IMAGE_CONTEXT_REUSE.md).
Image resizing, shared pixel budgets and precision policies remain unchanged. Segmented visual attention prevents cross-image attention.
Up to four visual traversals are retained by their ordered grid profile;
this does not establish image latency or whole-tower CUDA Graph acceptance.

HTTP processing keeps one lazy CPU processor child per engine. Processor startup
is paid on the first image request; subsequent requests reuse it without keeping
image history. Invalid images return a request error. A failed child is reaped
and recreated on the next image request. The child has a 90-second startup and
per-request watchdog; `APXINF_PYTHON` selects the preprocessing environment.

CLI input uses the existing Hugging Face processor helper:

```bash
APXINF_PYTHON=/path/to/python "$CARGO_TARGET_DIR/release/apxinf" generate \
  --model "$QWEN35_CHECKPOINT" --model-name qwen3_5_moe --device cuda:0 \
  --image /path/to/first.png --image /path/to/second.png \
  --prompt "Describe these images in order." --max-tokens 64
```

The processor interpreter must have PyTorch, Transformers with Qwen3.5/Qwen3VL
processor support, Pillow and NumPy. The server uses the same interpreter selected
by `APXINF_PYTHON`. OpenAI chat requests accept ordered user content parts:

```json
{
  "model": "qwen3.6-35b-a3b",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
    {"type": "text", "text": "First image. Compare with the next image."},
    {"type": "image_url", "image_url": {"url": "https://example.com/second.png"}}
  ]}],
  "temperature": 0,
  "max_tokens": 64
}
```

`image_url.url` accepts a Base64 image data URL or a public HTTPS URL. The HTTP
adapter limits the encoded download to 8 MiB, source resolution to 16 megapixels,
and processor resolution to 4096 patches across all images (approximately
1 megapixel for this checkpoint). Images preserve content-part/message order.
Animated images, video, more than 16 images, local/private URLs, incompatible
visual configs and mismatched
placeholder/grid counts are rejected. Deployment `HTTPS_PROXY` settings support
an HTTP proxy without credentials; both direct and proxy connections pin the
validated public destination address and retain the original TLS hostname.
Streamed and non-streamed completions use
the same image prefill. Use nonzero temperature with `top_k`, `top_p` and `seed`
for non-MTP sampling. Image recipes must be prepared separately from text recipes
before a strict no-autotune deployment. Model generation metrics exclude Python
image preprocessing; measure HTTP elapsed time for end-to-end image latency.

## 6. OpenAI-compatible server

On the Thor CUDA 12 SM101 build, choose `--qwen35-kv-cache fp8_dynamic`
with NVFP4 Edge experts for the fixed long-context Decode configuration. The
model enables CUDA Graphs with full GDN capture and uses three drafts per MTP
round for eligible greedy requests. The LM head calls unified GEMM with BF16
hidden rows and checkpoint-native NVFP4 weights. At weight upload the CUDA
backend prepares an opaque compressed code/scale representation under an
explicit 512 MiB budget. Full-vocabulary and aligned prefix GEMMs share its
286064640 bytes (272.8125 MiB); GEMM internally selects the original Stage All,
WMMA or tiled SIMT implementation. Canonical checkpoint CUDA tensors remain
available for the mutable hot tile and tail, whose GEMMs keep live bindings.
The device F32 global scale remains live for every projection. Activations
stay BF16 and no full BF16 weight matrix is materialized. This restores the
compressed storage already retained by optimized Final before the canonical-only
GEMM integration; it adds one compressed copy relative to that integration.

Draft execution sessions distinguish draft depth and full-vocabulary/shortlist
head mode. A head allocation rebind retires those prepared profiles before the
next draft. The real-checkpoint shortlist/state contract checks mode recovery
and rebinding with strict recipes in a fresh process. GEMM Spec 10 remains;
prepared physical layout 6 and new native build identities require regenerated
GEMM recipes on the target device. Launch workspace remains zero; persistent
prepared weights have a separate explicit storage budget.

The preceding canonical-only integration regressed Decode throughput by
4.28–6.05% against optimized Final in the three-case
[2026-12-09 model A/B](LM_HEAD_GEMM_MODEL_AB_20261209.md). The restored internal
Stage All/WMMA path passes a separate
[three-case SM110 complete-model acceptance](LM_HEAD_GEMM_RESTORED_AB_20261209.md):
scalar Decode changes by -0.18% within measurement noise; the two MTP cases
improve by 1.37% and 1.16%. Each arm uses 2 warmups and 10 scored requests, with
identical outputs and MTP work. These numbers compare against optimized Final,
not #268's separate SIMT operator baseline. SM101 head/Graph/lifetime and native FP8 contracts, plus a fresh11-case
AIOS benchmark matrix, are recorded in the
[2026-12-10 Thor-U snapshot](AIOS_APXINF6_THORU_20261210.md). This establishes
that integration scope; it is not a paired SM101 performance A/B against
the pre-restoration implementation.
Real-checkpoint head tests at M=1/2/3/4 match the legacy path with max_abs=0 and
exact eager/Graph replay. Synthetic tests cover arbitrary row decomposition,
weight/scale permutations, storage-budget rejection, shared slices, live global
scales and Graphs outliving prepared handles; the new GEMM path reports zero
memcheck errors. The strict shortlist/state/rebind gate passes in a fresh
process. Edge NVFP4 MoE uses ordered reduction.
The same qualified profile enables MTP KV-only materialization, suffix-only KV
synchronization and draft split-KV attention (SM101/110) without environment
configuration. Legacy values cannot disable those qualified defaults; other
profiles retain their previous environment behavior. FP8 materialization execution
sessions retain their separate opt-in policy. This is a default-contract correction,
not an additional speedup over the historical flags-enabled baseline.
The real-request A/B below records the existing MTP state settings used equally
by both versions. Select `--enable-context-reuse` to retain request prefixes and pass
the recipe directory for the chosen KV mode.

With FP16 activation storage and FP16 target/draft KV, a fully accepted MTP
bonus row also defaults to K/V-only materialization. Its FC/K/V projections,
normalization, RoPE and cache publication are retained; the discarded query,
attention, output projection, MoE and final hidden scratch are skipped.
Set `APXINF_QWEN35_MTP_KV_ONLY_MATERIALIZE=0` before model construction to
select full materialization for this FP16 configuration. Explicit `1` selects
the existing K/V-only path. See the [Thor-U FP16 comparison](results/fp16-bonus-kv-only-20261215.md).

This FP16 K/V-only path also lazily retains its three FC/K/V GEMM executions
in the private MTP scratch, with one 4 MiB workspace. Set
`APXINF_QWEN35_MTP_MATERIALIZE_SESSION=0` to use eager preparation instead.
FP8 retains its existing explicit `1` policy; full FP16 materialization and
BF16 do not enter this new default. The kernels, cache writes and publication
boundary are unchanged. See the [execution reuse comparison](results/fp16-bonus-session-20261215.md).

With `APXINF_QWEN35_CUDA_GRAPHS=1`, FP16 activation storage and FP16 draft KV
also use a reusable post-attention Graph for Edge MTP MoE. It contains the
output projection, MoE, final norm, head and argmax; positions, cache writes
and attention remain live outside it. Set
`APXINF_QWEN35_FP16_DRAFT_POST_GRAPH=0` to use the original prepared chain.
Full and shortlist heads own separate Graph entries. See the
[Thor-U model and profiling evidence](results/fp16-draft-post-graph-20261215.md).

The checkpoint-native W4A16 MTP draft head automatically uses the vocabulary
views `[0, 131072)` and `[247808, 248320)` for text requests while the prompt and committed tokens
remain in that set. An excluded token selects the full draft head for that
context; snapshots preserve eligibility and reset starts a new decision. The
target verifier always uses the full vocabulary. This selection adds no
environment switch. See the [Final real-request A/B and validated scope](APXINF4_MTP_DRAFT_SHORTLIST.md)
for numerical, Graph, lifetime and performance evidence.

Dynamic-FP8 attention prepares read-only position views for 1–4 text rows.
Image position uploads use separate writable storage; image requests retain the full draft head. Verifier
state copies use directional CUDA Graphs that follow physical state-bank swaps;
the existing recurrent source binding is retained. See the
[incremental transport A/B](APXINF4_MTP_VERIFY_TRANSPORT.md), measured against
the shortlist commit rather than the original Final.

- [Final 默认 MTP 优化：完整长上下文逐提交验收](APXINF4_MTP_LONG_CONTEXT.md)：最新 Final429c649b，两个独立提交，15-case、2 warmup＋10 repeat、逐轮证据及资源恢复。

Build and start the server without enabling the legacy CUDA runtime:

```bash
cargo build --release --features qwen35-cuda,server

export APXINF_TUNING_DIR=/opt/data/apxinf/qwen35-recipes

APXINF_QWEN35_CUDA_GRAPHS=1 \
APXINF_QWEN35_GRAPH_GDN=full \
"$CARGO_TARGET_DIR/release/apxinf" serve \
  --model "$QWEN35_CHECKPOINT" \
  --model-name qwen3_5_moe \
  --served-model-name qwen3.6-35b-a3b \
  --device cuda:0 \
  --dtype bf16 \
  --qwen35-moe-activation nvfp4 \
  --qwen35-kv-cache bf16 \
  --host 0.0.0.0 \
  --port 8000 \
  --max-input-tokens 20000 \
  --max-output-tokens 4096 \
  --tuning-dir "$APXINF_TUNING_DIR" \
  --enable-context-reuse
```

Test it from another shell:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.6-35b-a3b",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 64,
    "temperature": 1.0,
    "top_k": 20,
    "top_p": 0.95,
    "seed": 123
  }'
```

The sampling path keeps up to four distinct system/tool prefix snapshots in
most-recently-used order. Requests whose tool bindings render different
prefixes therefore do not overwrite one another immediately; a fifth distinct
prefix evicts the least recently used snapshot. `usage.prompt_tokens_details`
reports the restored prefix as `cached_tokens`.

## 7. Fast validation

After restoring HugeTLB, validate load, prefill and sampled decode through the
same OpenAI-compatible endpoint used by AIOS. Use at least two output tokens;
one output token is insufficient to measure post-TTFT decode:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.6-35b-a3b",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 2,
    "temperature": 1.0,
    "top_k": 20,
    "top_p": 0.95,
    "seed": 123
  }'
```

```bash
cargo check -p apxinf-model \
  --features qwen35-cuda \
  --example qwen35_mtp_bench

cargo test -p apxinf-model \
  --no-default-features \
  qwen35moe --lib
```

The focused model test currently runs 23 tests. Compiler warnings from other
model families do not indicate a Qwen3.6 test failure; use the final test
summary and process exit code as the result.

## Bounded NCU optimization investigations

The [2026-12-09 Qwen3.6 investigation log](NCU_OPTIMIZATION_LOG_20261209.md)
records the frozen 16K + 4K + 1K scope, rejected directions, reasons not to retry,
and the distinction between operator signals and accepted end-to-end gains.
Consult its closed-direction registry before starting a new candidate.


## Experimental FP16 storage

The SM101/CUDA 12.8 text path now includes FP16 suffix FMHA, fused FP16-KV
attention for target/draft, and batched FP16 MTP verification. The requested
16K prefix + 4K append + 1024-output scalar/MTP gate passes with identical token
IDs. The existing BF16/dynamic-FP8 scalar path remains the selected reference;
its MTP mode is excluded following the earlier parity failure.
See [fused attention and batch verification](results/fp16-fused-attention-20261210.md)
for formal timing, precision and exact validation scope.
The subsequent [register-reuse projection optimization](results/fp16-projection-register-reuse-20261214.md)
reduces the same 16K+4K+1K request's measured prefill-plus-decode latency 8.93%
and TPOT 9.47%, retaining exact output tokens and MTP work. This is affected-case
SM101 validation; it establishes no Prefill speedup or full-matrix acceptance.
The [K4096 projection extension](results/fp16-projection-k4096-20261214.md)
adds another 2.85% request-stage latency reduction; against the original formal
reference, the cumulative reduction is 11.53% (TPOT 12.23%).
The [virtual-tree RMSNorm](results/fp16-virtual-rmsnorm-20261214.md) then reduces
Prefill 3.11% and paired request stages 0.38% relative to that extension;
cumulative request-stage reduction is 11.87% (TPOT 12.43%).
The [FP16 verifier residual/norm fusion](results/fp16-verify-residual-norm-20261214.md)
then reduces Decode 1.03% and paired request stages 0.96% relative to that
result; cumulative reductions are 12.71% and 13.33% respectively.
The [paired GDN input projections](results/fp16-gdn-paired-projection-20261214.md)
then reduce Decode 0.59% and paired stages 0.57%, retaining exact outputs and
MTP work; cumulative reductions become 13.21% and 13.84% respectively.
The [persistent verifier Q/K/V grid](results/fp16-verifier-qkv-grid-20261214.md)
adds 0.61% Decode and 0.57% paired-stage reductions; cumulative reductions
are 13.71% and 14.36%. Its native/NCU/state/NSYS evidence is complete. The
[FP16 lm_head packed dequantization](results/fp16-lm-head-packed-dequant-20261214.md)
then reduces Decode 1.16% and paired-stage latency 1.11% against a fresh C11
baseline, with identical tokens/MTP work and frozen selected configurations. The
[initial generic-attention prototype](results/fp16-storage-20261210.md) remains
historical evidence. Keep this precision path opt-in; these checks do not
qualify task quality.

`--qwen35-activation-storage fp16 --qwen35-kv-cache fp16
--qwen35-draft-kv-cache fp16 --qwen35-moe-activation nvfp4` selects the SM101
text-only path. The default remains BF16 dense activation storage. This option
aligns storage precision with TensorRT Edge-LLM; it does not reproduce a TRT
engine's exact kernels or promise bitwise parity.

| Component | Existing dynamic-FP8 configuration | FP16 specialization |
| --- | --- | --- |
| Dense activations/logits | BF16 | FP16 |
| Target/draft KV | dynamic E4M3 / E4M3 | FP16 / FP16 |
| GDN convolution state/checkpoints | FP32 | FP16 |
| GDN recurrent state/checkpoints | FP32 | FP32 |
| Nonquantized checkpoint operands | BF16 | Converted to FP16 once at load |
| GDN A_log | BF16 | Widened to FP32 once at load |
| FP8 / NVFP4 weights, scales | Checkpoint representations | Same payloads and scales |
| Low-bit GEMM operands | E4M3 / E2M1 | E4M3 / E2M1; FP16 output boundaries |

The GDN Cake prefill already has FP16 Q/K/V/readout. Decode/verify, gated
normalization, convolution history, all transactional banks, MTP grouped GEMM,
and the packed W4A16 head have matching half storage. Large text prefill
reads FP16 KV directly through the half suffix-FMHA specialization. For 1–4
query rows, target decode/verify and draft use the shared fused MR attention
core with FP16 cache loads, GQA sharing, register prefetch, half Tensor Core
QK/PV and FP32 split-softmax accumulation. The gate preserves an FP16 output
rounding boundary. No FP8 KV or BF16 temporary cache is introduced into this
FP16 configuration. FP8/NVFP4 checkpoint payloads and scales are unchanged.

Text MTP retains the depth-three proposal schedule and verifies four rows per
layer together, including checkpoint/partial-accept rollback. To preserve the
scalar target's arithmetic, the 2–4-row FP8 projections share weight loads but
retain the scalar FP32 accumulation/reduction order. Large prefill keeps its
Tensor Core GEMMs. Image verification remains rowwise. This aligns the storage
contract with TRT Edge-LLM; it does not reproduce its engine/kernel schedule.
`APXINF_QWEN35_CUDA_GRAPHS=1` enables the prepared decode, draft and verifier
phases. The separate `APXINF_QWEN35_VERIFY_GRAPHS` flag runs a bring-up diagnostic;
it is not the switch that enables batched verification and remains zero in the
qualified configuration.

Prepare recipes in a separate process and use explicit, independent tuning
directories for each precision. The context benchmark accepts
`--prefix-tokens 16384 --input-tokens 4096 --max-new 1024 --warmups 2 --repeats 5`
and `--tokens-output /absolute/path.json`. First token latency is `prefill_ms`;
decode measures the remaining 1023 intervals. Freeze default MTP depth 3 via
`APXINF_QWEN35_MTP_FIXED_DEPTH=3`, keep the prepared/Graph paths enabled, and
report acceptance/work alongside latency. Do not interpret profiler timings or
an autotune process as performance samples.

`qwen35_precision_compare` writes the existing target's full-vocabulary logits
and greedy trajectory, then compares FP16 logits while teacher-forcing those
same tokens. It reports prefill and decode relative L2, cosine, absolute error,
KL, top-1 agreement, and reference-token NLL differences. The current path is a
difference reference, not an FP32 or task-quality oracle. Store its temporary
logits on task-owned RAM storage under one persistent controller and preserve
only the metrics and input/output identities as evidence.

Acceptance requires the low-bit/half-boundary Graph operator test, FP16 GDN
checkpoint restore test, finite full-model outputs, scalar/MTP protocol checks,
and a paired measurement on the same board. Until the corresponding hardware
receipt exists, compiling or selecting this option is not acceptance evidence.
