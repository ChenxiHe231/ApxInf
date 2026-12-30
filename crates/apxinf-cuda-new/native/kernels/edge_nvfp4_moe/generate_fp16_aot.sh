#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
: "${EDGE_LLM_ROOT:?Set an existing TensorRT-Edge-LLM checkout}"
: "${CUTE_DSL_VENV:?Set an existing CuTeDSL4.8.0 CUDA12 environment}"
: "${AOT_OUTPUT_DIR:?Set a task scratch directory for candidate artifacts}"
expected=1231d6415ce38d0b2f20b3308ac24e58ec4100a8
test "$(git -C "$EDGE_LLM_ROOT" rev-parse HEAD)" = "$expected"
test -z "$(git -C "$EDGE_LLM_ROOT" status --porcelain --untracked-files=no)"
python_bin="$CUTE_DSL_VENV/bin/python"
"$python_bin" -c 'import importlib.metadata as m; assert m.version("nvidia-cutlass-dsl")=="4.8.0"'
export CUTE_DSL_ARCH=sm_110a CUDA_MODULE_LOADING=LAZY
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MAX_JOBS=1 NVCC_THREADS=1
export PYTHONPATH="$EDGE_LLM_ROOT/kernelSrcs${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$AOT_OUTPUT_DIR"
"$python_bin" -m pip freeze > "$AOT_OUTPUT_DIR/environment.txt"
taskset -c 0 nice -n 15 ionice -c 3 "$python_bin" \
  "$EDGE_LLM_ROOT/kernelSrcs/nvfp4_moe_cutedsl/export_fc2_kernel.py" \
  --mma_tiler_n 128 --output_dtype fp16 \
  --dummy-tokens 128 --dummy-experts 256 --dummy-top-k 8 \
  --dummy-hidden-size 2048 --dummy-intermediate-size 512 \
  --output_dir "$AOT_OUTPUT_DIR/fc2" --file_name nvfp4_moe_sm110_fc2_n128_fp16 \
  --function_prefix nvfp4_moe_sm110_fc2_n128_fp16 --export_only \
  > "$AOT_OUTPUT_DIR/build.log" 2>&1
# This extension links with the existing FC1/BF16 provider archive, which owns
# the common CUDA dialect shim. Native linking/load/parity must be revalidated.
archive="$AOT_OUTPUT_DIR/libapxinf_edge_nvfp4_moe_fp16_sm110_cuda12.a"
ar rcs "$archive" "$AOT_OUTPUT_DIR/fc2/nvfp4_moe_sm110_fc2_n128_fp16.o"
sha256sum "$archive" "$AOT_OUTPUT_DIR/fc2/"*.h > "$AOT_OUTPUT_DIR/artifacts.sha256"
printf '%s\n' "$expected" > "$AOT_OUTPUT_DIR/upstream-revision.txt"
printf 'Candidate archive: %s\n' "$archive"
