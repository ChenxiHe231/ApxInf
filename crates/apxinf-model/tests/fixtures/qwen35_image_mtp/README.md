# Image MTP scalar-order regression

`single212.json` losslessly stores the synthetic 212-token, one-image input that
exposed the shared-expert gate rounding difference at logical position 398,
layer 8. Before the fix, greedy MTP first diverged at output index 752. Palette
entries are raw F32 bits; per-patch run lengths reconstruct the original
`[256,1536]` processed pixels exactly. The test verifies their SHA-256. There
is no visual-quality ground truth and no downloaded image dependency.

The public `AutoModel` test compares all 1,024 generated tokens against its
selected scalar path, with natural EOS enabled, then checks full-prefix reuse.
It requires an exclusive board lease and the full Qwen3.6-35B-A3B-NVFP4 model.
Set `APXINF_QWEN35_CHECKPOINT` and `APXINF_QWEN35_IMAGE_RECIPES` to existing
checkpoint and recipe directories. On a Thor board, run each command under
the shared board lease; allow at least 60 GiB available memory.

```sh
cargo test --release -p apxinf-model --features qwen35-cuda \
  --test qwen35_image_mtp_scalar_order prepare_image_mtp_single212_recipes \
  --exact --ignored --nocapture --test-threads=1
cargo test --release -p apxinf-model --features qwen35-cuda \
  --test qwen35_image_mtp_scalar_order image_mtp_single212_matches_scalar_and_reuse \
  --exact --ignored --nocapture --test-threads=1
```

Preparation is separate and makes no quality or performance claim. The strict
test forbids tuning and missing-recipe fallback. Its MTP outputs must equal
its same-build scalar output; cross-toolkit artifacts are not substituted as
the reference. The formal benchmark's frozen outputs remain separate.
