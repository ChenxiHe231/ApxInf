# Canonical dense routed experts

A fixed SM110 provider for BF16/F16 E256/top8/H2048/I512 and1..128 rows.
`PreparedDenseRoutedMoe` owns the fixed workspace and native execution, and
captured Graphs retain every operand and shared export module. Existing
`small_routed_moe` numerical/ABI behavior is unchanged.

The canonical checkpoint stacks are `[E,2I,H]` (gate rows then up rows) and
`[E,H,I]`. No interleaving copy, dequantization or new quantization is needed.
GPU metadata is stable expert/token/slot order. Linear outputs, SiLU, product,
weighted route contributions and every expert-ID-ascending partial sum retain
the declared profile's rounding. Invalid IDs, duplicate IDs or invalid route
weights set the caller's sticky error flag and produce zero final output.
The caller checks that flag before publishing model state.

The grouped GEMM source is NVIDIA TensorRT-Edge-LLM (Apache-2.0), revision
`e8a6f4b8a5f220d283e436429878396778da2239`:

- `kernelSrcs/f16_moe_cutedsl/export_common.py`;
- `kernelSrcs/f16_moe_cutedsl/export_grouped_gemm.py`;
- `kernelSrcs/f16_moe_cutedsl/grouped_gemm_blackwell.py`;
- `kernelSrcs/cutedsl_utils/` (AOT placeholders/runtime helpers).

FP16 uses the unchanged source. BF16 changes explicit Float16 operand type
checks/export declarations to BFloat16; accumulation remains FP32. Generate
with `generate_sm110_aot.sh` under the board lease, using an existing
CuTeDSL4.8.0 CUDA12 environment and a new task output directory. The script
requires the exact source revision and includes the matching static dialect
runtime in the archive. Do not reuse a header with a different export object.

Checked-in archive SHA256:
`9c7dd78462d43d2d1ad15291c92288f7df265371f77b986471e43aace46d7a86`.
BF16 header SHA256:
`a8d5f889315ed2e0c2d44a116b95d4371b1fd4bf865de9f172254119eceb71b1`.
FP16 header SHA256:
`3ba0a20aa47b4d01d1aeefdfe54864a7baffcc3f52dc7c4b95e0ff5e6a120f23`.

Private original-expert numerical/Graph checks on Thor-1 cover both profiles
at T1/4/128 with generated BF16 source weights and explicit FP16 conversion.
They cover stable dispatch, changed inputs, read-only weights, peer destruction,
unload/reload, canaries and rejected bindings. Thor-3/CUDA13.2 also passes two
public profile/Graph-retention tests, three semantic tests, the catalog gate,
four original hot-expert M127/128 native canary cases and four public hot cases.
The public sparse fixture orders uploads after its asynchronous zero fills on
the same stream. Complete family MoE/draft checks remain separate; these
operator results do not certify model quality or performance.
