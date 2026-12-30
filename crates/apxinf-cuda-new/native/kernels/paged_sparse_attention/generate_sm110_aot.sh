#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
: "${EDGE_LLM_ROOT:?Set an existing TensorRT-Edge-LLM checkout}"
: "${CUTE_DSL_VENV:?Set an existing CuTeDSL4.8.0 CUDA12 environment}"
: "${AOT_OUTPUT_DIR:?Set a task scratch directory for candidate artifacts}"
expected=e8a6f4b8a5f220d283e436429878396778da2239
test "$(git -C "$EDGE_LLM_ROOT" rev-parse HEAD)" = "$expected"
test -z "$(git -C "$EDGE_LLM_ROOT" status --porcelain --untracked-files=no)"
python_bin="$CUTE_DSL_VENV/bin/python"
"$python_bin" -c 'import importlib.metadata as m; assert m.version("nvidia-cutlass-dsl")=="4.8.0"'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MAX_JOBS=1 NVCC_THREADS=1
mkdir -p "$AOT_OUTPUT_DIR"
"$python_bin" -m pip freeze > "$AOT_OUTPUT_DIR/environment.txt"
taskset -c 0 nice -n 15 ionice -c 3 "$python_bin" "$EDGE_LLM_ROOT/kernelSrcs/build_cutedsl.py" \
  --gpu_arch sm_110 --kernels qsa --arch aarch64 --cuda-version 12.8 \
  --jobs 1 --output_dir "$AOT_OUTPUT_DIR" > "$AOT_OUTPUT_DIR/build.log" 2>&1
output="$AOT_OUTPUT_DIR/aarch64/sm_110"
test -f "$output/include/cutedsl_qsa_all.h"
sha256sum "$output/libcutedsl_aarch64.a" "$output/include/"*.h > "$AOT_OUTPUT_DIR/artifacts.sha256"
printf '%s\n' "$expected" > "$AOT_OUTPUT_DIR/upstream-revision.txt"
printf 'Candidate archive: %s\n' "$output/libcutedsl_aarch64.a"
