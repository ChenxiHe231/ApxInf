#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
: "${EDGE_LLM_ROOT:?Set an existing TensorRT-Edge-LLM checkout}"
: "${CUTE_DSL_VENV:?Set an existing CuTeDSL4.8.0 CUDA12 environment}"
: "${AOT_OUTPUT_DIR:?Set a new scratch directory for candidate artifacts}"
expected=1231d6415ce38d0b2f20b3308ac24e58ec4100a8
test "$(git -C "$EDGE_LLM_ROOT" rev-parse HEAD)" = "$expected"
test -z "$(git -C "$EDGE_LLM_ROOT" status --porcelain --untracked-files=no)"
test ! -e "$AOT_OUTPUT_DIR"
python_bin="$CUTE_DSL_VENV/bin/python"
"$python_bin" -c 'import importlib.metadata as m; assert m.version("nvidia-cutlass-dsl")=="4.8.0"'
script_dir="$(cd "$(dirname "$0")" && pwd)"
export CUTE_DSL_ARCH=sm_110a CUDA_MODULE_LOADING=LAZY
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MAX_JOBS=1 NVCC_THREADS=1
mkdir -p "$AOT_OUTPUT_DIR"
"$python_bin" -m pip freeze > "$AOT_OUTPUT_DIR/environment.txt"
for profile in bf16 fp16; do
 "$python_bin" "$script_dir/codegen/source_rounded_fc1.py" --upstream "$EDGE_LLM_ROOT" \
  --output "$AOT_OUTPUT_DIR/$profile-source" --profile "$profile"
 export PYTHONPATH="$AOT_OUTPUT_DIR/$profile-source/kernelSrcs"
 name="nvfp4_moe_sm110_fc1_swiglu_n128_source_$profile"
 taskset -c 0 nice -n 15 ionice -c 3 "$python_bin" \
  "$AOT_OUTPUT_DIR/$profile-source/kernelSrcs/nvfp4_moe_cutedsl/export_fc1_kernel.py" \
  --activation swiglu --mma_tiler_n 128 \
  --dummy-tokens 128 --dummy-experts 256 --dummy-top-k 8 \
  --dummy-hidden-size 2048 --dummy-intermediate-size 512 \
  --output_dir "$AOT_OUTPUT_DIR/$profile" --file_name "$name" --function_prefix "$name" --export_only \
  > "$AOT_OUTPUT_DIR/$profile-build.log" 2>&1
done
# The existing provider archive supplies the shared CUDA dialect shim.
archive="$AOT_OUTPUT_DIR/libapxinf_edge_nvfp4_moe_source_rounded_sm110_cuda12.a"
ar rcs "$archive" "$AOT_OUTPUT_DIR/bf16/"*.o "$AOT_OUTPUT_DIR/fp16/"*.o
sha256sum "$archive" "$AOT_OUTPUT_DIR/"{bf16,fp16}/*.h > "$AOT_OUTPUT_DIR/artifacts.sha256"
printf '%s\n' "$expected" > "$AOT_OUTPUT_DIR/upstream-revision.txt"
