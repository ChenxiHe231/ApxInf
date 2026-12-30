# TensorRT-Edge-LLM NVFP4 MoE provider

This directory integrates NVIDIA's Apache-2.0 CuTeDSL NVFP4 MoE kernels for
the Qwen3.5-35B-A3B geometry on Jetson Thor (SM110 hardware):

- FC1: grouped NVFP4 GEMM, fused SwiGLU and FP4 requantization;
- FC2: grouped NVFP4 GEMM, router scaling and token scatter/reduction;
- BF16 input and BF16 token-major output;
- fused decode layout/quantization setup and a general prefill setup.

The optional FP16 profile requires the matching
`generated/nvfp4_moe_sm110_fc2_n128_fp16.h` and
`aot/aarch64-sm110-cuda12/libapxinf_edge_nvfp4_moe_fp16_sm110_cuda12.a`.
It reads FP16 directly into group-16 NVFP4 activation quantization, reuses
the unchanged FC1 W4A4 artifact, writes FP16 routed contributions through
the upstream FP16 FC2 export and reduces them in ordered FP32 before one
FP16 rounding. Its initial support domain is E256/top8/H2048/I512 and
1..32768 tokens on SM110. It does not convert activations through BF16.
The real path must run before Graph capture; cold FP16 capture is rejected.
Generated constant native/public checks now pass for both profiles at T1/129,
including prepared Graph retention after dropping input/weight bindings.
Complete nonconstant MoE references also pass T1/4/129 through the separate
source-activation path below. These are component gates; real checkpoint/model
quality and performance remain unaccepted.

The initial FP16 FC2 candidate was generated from the same upstream commit
listed below, using CuTeDSL4.8.0/cu12. Its extension archive SHA256 is
`2f6fbd9176945bebe553659d12ae90ff3976e6a17097573e67e8582f1633f0d2`;
the generated header SHA256 is
`1a853d068d4aa4988ea7f17f8291d69720c8294c2da0aaf8e8c601c9a10d6c03`.
`generate_fp16_aot.sh` rebuilds this candidate from an existing pinned checkout
and environment, without regenerating FC1. On a shared Thor, use the normal
BoardLease/disk guard and a separate output directory. A successful export
does not certify runtime compatibility, numerical accuracy or model quality.

Upstream source: `NVIDIA/TensorRT-Edge-LLM`, commit
`1231d6415ce38d0b2f20b3308ac24e58ec4100a8`. The raw-pointer adapter in
`runner.cu` is derived from:

- `cpp/kernels/moe/nvfp4_cutedsl/cuteDslNvfp4MoeSm110Runner.cpp`;
- `cpp/kernels/moe/fp4SupportKernels/buildLayout.cu`;
- `cpp/kernels/moe/fp4SupportKernels/fp4Quantize.cu`.

The project root `LICENSE` is Apache-2.0. Adapted source files retain NVIDIA's
copyright and SPDX notice.

## Decode metadata prefix

The integer warp-prefix setup kernel is the default production path for BF16
input, 256 experts, H2048, I512, top8 and exactly 1 or 4 tokens on this Thor
provider. Other shapes retain the original compatibility path. There is no
runtime switch or environment override. The original setup kernel,
`quantize_row`, checkpoint scales/layout, FC1/FC2 AOT and persistent caps are
unchanged. The new kernel shares the original quantization function; it only
replaces the serial expert-offset/tile scan with integer ballot/popcount/prefix.
Within-expert atomic scatter keeps its existing unordered physical-row contract.

The product L3 comparison passed72 exact numerical records. On Thor2,
two public short-input cases (62/63 tokens,max-output512,warmup10,three repeats)
showed positive same-ELF off/on results in both pair directions: pooled model
end-to-end throughput +2.89% Vanilla and +1.22% MTP, with exact original-V4 output
parity. These are affected-case results, not a complete80-question result or a
claim of exceeding the published TensorRT value.

A paired Nsight trace verified5080 original/prefix setup calls in127 decode steps,
unchanged other kernel and runtime-launch counts, and diagnostic setup median
11.296us to3.200us. Profile timing is not the benchmark score. Numerical and model
runs used frozen worker SHA25673ce4ff0ac25c51467f384b07eb69b43111a015dd237491a6b63cc8ea5c3275f
with baseline forward8dd5ecfa and runner610aa0a4; this was a recorded dirty-source
build, not a clean rebuild of this commit. Full80 validation and a clean revision
build remain pending. Experiment commands, recipes, receipts and raw paths are
recorded under the local feature directory devlocal/trt-plus20/.

## AOT artifact

`aot/aarch64-sm110-cuda12/libapxinf_edge_nvfp4_moe_sm110_cuda12.a` is
generated on thor-u from the upstream commit with `nvidia-cutlass-dsl==4.7.0`
and the CUDA-12 backend. It contains pure SM110 FC1 SwiGLU and BF16 FC2
modules from one invocation; the previously mixed FC1/FC2 artifact is
intentionally rejected.

CUDA 12.8 reports this Thor as compute capability 10.1. CuTeDSL 4.7 defines
`sm_101a = sm_110a` and its CUDA-12 backend records `-arch sm_101a` in both
objects. This is NVIDIA's pre-CUDA-13 Thor compatibility encoding, not a mix
of two architectures. A physical `sm_110` cubin requires CUDA 13 and a driver
that reports Thor as 11.0; this DRIVE OS image provides neither.

Run `generate_sm110_aot.sh` on thor-u. The script fixes `CUTE_DSL_ARCH=sm_110a`
and constrains every compiler child to one low-priority CPU core. Copy the two
generated headers into `generated/`, the archive into
`aot/aarch64-sm110-cuda12/`, and record its SHA-256 here before committing.

SHA-256:
`7486d16d00dcb155647fb569b8c7eab0eba60df47103666369264f156648176e`.

The archive also contains CuTeDSL's matching CUDA-12 dialect runtime shim, so
consumers only need the normal CUDA runtime/driver libraries at link time and
do not depend on the generation virtual environment.

The provider is enabled for a single `aarch64` Thor target: `sm_101` on
CUDA 12 or its renamed `sm_110` on CUDA 13. The same compatibility archive
has passed independent numerical checks and full-model smoke generation on
Thor-3 / CUDA 13.2, including CUDA Graph. Its bytes and SHA-256 are unchanged.
All unrelated targets compile a stable unsupported stub. See
[CUDA 13 validation](../../../../../doc/qwen35-thoru/CUDA13_ACCEPTANCE.md).

## Thor validation

Validated on thor-u with the real `Qwen3.5-35B-A3B-NVFP4` checkpoint. Native
compilation used one low-priority CPU core throughout.

- Synthetic constant-reference parity passed at 1 and 1024 tokens. Ten-run
  timings were 70.58 us and 922.44 us per call, respectively.
- Real layer-0 MoE at 1024 tokens passed finite/non-zero output checks and ran
  in 3.102 ms per iteration (330,079 input tokens/s, ten iterations).
- The complete 40-layer model passed a 1024-token prefill plus MTP/scalar token
  parity check without a device reset. Scalar TTFT was 266.9 ms (about 3,837
  input tokens/s) in the debug test build.
- The current MTP prompt path performs draft teacher forcing one row at a time:
  its 1024-token TTFT was 3.051 s. This is a runtime scheduling optimization
  target, not an FC1/FC2 AOT limitation.

## Weight layout

The provider consumes checkpoint NVFP4 bytes without dequantizing them, but
requires a one-time load-time repack:

- FC1 rows are interleaved in 64-row chunks: `up[0:64], gate[0:64], ...`;
- scale bytes are swizzled from `[M, K/16]` to
  `[ceil(M/128), ceil((K/16)/4), 32, 4, 4]`;
- FC2 weights remain row-major and FC2 scales use the same swizzle;
- FC1 gate/up share one alpha. If their ModelOpt `weight_scale_2` differs,
  the smaller projection's E4M3 scale bytes must be rescaled before packing.

The original correctness-first routed-MoE operator remains available as a
fallback; callers opt into this provider by using `edge_nvfp4_moe`.

## Independent shared-expert capture

`apxinf_moe_edge_nvfp4_concurrent` has the ordinary routed-MoE numerical,
binding, validation and workspace contracts. It creates no stream or peer work;
the caller explicitly supplies an independent captured peer. On CUDA 13.2+
SM110 with 20 SMs, BF16 M4/H2048/I512/E256/top8 uses an 18-CTA persistent
budget, leaving two SMs for the shared-expert branch. Other geometries and the
ordinary serial entry point retain the full persistent grid. FC1/FC2 AOT bytes,
quantization, routing and ordered reduction are unchanged.

The model selects this entry only inside its existing routed/shared capture
fork. Eager/preparation use the serial entry point. The existing real-checkpoint
same-session FFN guard test compares serial output with captured output at
M1/M4 and exercises serial M2/M3 boundaries. The bounded investigation and
acceptance status are recorded in
[the NCU optimization log](../../../../../doc/qwen35-thoru/NCU_OPTIMIZATION_LOG_20261209.md).


## Source-profile activation path

`PreparedRoutedMoe::new_source_activation` selects separate BF16/FP16 FC1
exports. It rounds projected gate/up values, SiLU and their product to the
input dtype before group16 NVFP4 activation QDQ. Input and intermediate QDQ
use FP32 round-to-nearest division, finite E4M3 block scales, and nearest-even
E2M1 conversion. An approximate reciprocal can move an exact midpoint across
a quantization threshold; this path preserves the declared QDQ semantics.
FC2/router scaling and ordered FP32 combination remain the existing provider
arithmetic. The default `new`/`fused_routed_moe` entry points remain unchanged.

This path requires SM110, E256/top8/H2048/I512, T1..32768, real source-activation
headers and archive, and the separate FP16 FC2 artifact. Preparation preloads
fixed modules; enqueue never compiles or loads a new module during capture.
Missing artifacts are explicit unsupported, with no fallback to fused-F32 FC1.

`codegen/source_rounded_fc1.py` derives candidates from the exact upstream FC1
source SHA256 `dcaea8675ff5d7b17189f3a0aa05a42a1b5b219bbb137862e44fd9d06f0042d8`.
It preserves NVIDIA source notices and changes only the SwiGLU and activation
QDQ bodies, adding an explicit RN division helper. `generate_source_activation_aot.sh`
exports both profiles using an existing pinned checkout/environment and a new
output directory. On a shared Thor, invoke generation through BoardLease/disk
guards; candidate generation is separate from installation and validation.

The accepted CuTeDSL4.8.0/cu12 archive SHA256 is
`4545bb2823ac7f2e6c5a871fc845d00132d56c8674f8f7d6561b1d907d11dd67`.
Six independent original-router/shared/expert-combine references with explicit
NVFP4 weight+activation QDQ pass on Thor-1, BF16/FP16 T1/4/129, including Graph,
changed input and read-only storage. Worst output relative L2 is0.00341401
BF16 and0.000440069 FP16. Two real129-token input fixtures compare4,227,072
FP4 codes and264,192 block scales exactly. The unchanged default BF16/FP16
prepared/Graph public tests pass at T1/129; QSA4.8 and MoE4.7/4.8 exports also
coexist in one process. Cold component GEMM fallback was allowed for numerical
validation only. These results do not establish a complete-model quality or
performance result.

## Source-profile FC2 and combination

`PreparedRoutedMoe::new_source_profile` / `apxinf_moe_edge_nvfp4_source_profile`
extend the explicit activation path with the source expert-loop boundaries:
FC2 emits an unweighted BF16/FP16 result, each route product rounds to that
profile, and every partial sum rounds in ascending expert-ID order. The default
and activation-only entry points retain their existing arithmetic.

`source_combine.cuh` builds sorted slot indices and unit FC2 weights in dead
input-FP4 workspace after FC1 has consumed it on the serial stream. The existing
H2048 domain has enough space; no workspace-size, allocation or persistent-state
change is required. Preparation and Graph storage ownership remain unchanged.

Thor-1 native CUDA13.0 validation includes twelve reducer cases (BF16/FP16,
T1/4/16/127/128/129), six composed original references (T1/4/129), four fresh
LAZY first-capture cases (T1/129), changed inputs, read-only/canary and replay
after dropping prepared owners. Worst composed relative L2 is0.0000810910
BF16 and0.0000317133 FP16. Eight maintained public tests cover the default and
new profiles at T1/129. The new strict golden uses unsorted expert IDs and
unequal binary-exact weights: BF16 gives16.625 and FP16 gives16.515625;
slot-order accumulation or one final rounding would give16.5 in both profiles.
The CUDA13.2 direct-store branch of this new profile remains unvalidated.

Same-build full-model29-token diagnostics improve default-chunk mean KL from
0.689322 to0.432668, but one-token chunks regress from0.473260 to0.479358.
Both still fail the frozen model gates. Evidence is retained under
`devlocal/qwen4-nvfp4/moe-source-combine1/` (component2/3, public-tests5,
model3/4). This is a correctness change; no performance benefit is claimed.
