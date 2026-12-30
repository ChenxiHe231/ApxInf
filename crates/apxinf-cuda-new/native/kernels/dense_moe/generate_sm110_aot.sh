#!/usr/bin/env bash
set -euo pipefail
# Run under the board's ordinary heavy-work lease. Outputs belong to the
# caller's task work directory; an existing environment/source is reused.
: "${EDGE_LLM_ROOT:?set the pinned TensorRT-Edge-LLM checkout}"
: "${CUTE_DSL_VENV:?set the existing CuTeDSL4.8.0 CUDA12 environment}"
: "${AOT_OUTPUT_DIR:?set a new task-owned output directory}"
revision=e8a6f4b8a5f220d283e436429878396778da2239
test "$(git -C "$EDGE_LLM_ROOT" rev-parse HEAD)" = "$revision"
git -C "$EDGE_LLM_ROOT" diff --quiet "$revision" -- kernelSrcs/f16_moe_cutedsl kernelSrcs/cutedsl_utils
python_bin="$CUTE_DSL_VENV/bin/python"
"$python_bin" -c 'import importlib.metadata as m; assert m.version("nvidia-cutlass-dsl")=="4.8.0"'
mkdir "$AOT_OUTPUT_DIR"
export CUTE_DSL_ARCH=sm_110a CUDA_MODULE_LOADING=LAZY
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MAX_JOBS=1 NVCC_THREADS=1
for profile in bf16 fp16; do
 source_root="$AOT_OUTPUT_DIR/$profile-source/kernelSrcs"
 mkdir -p "$source_root/f16_moe_cutedsl"
 cp "$EDGE_LLM_ROOT/kernelSrcs/f16_moe_cutedsl/"{export_common.py,export_grouped_gemm.py,grouped_gemm_blackwell.py} "$source_root/f16_moe_cutedsl/"
 cp -R "$EDGE_LLM_ROOT/kernelSrcs/cutedsl_utils" "$source_root/"
 if test "$profile" = bf16; then
  sed -i 's/cutlass\.Float16/cutlass.BFloat16/g' "$source_root/f16_moe_cutedsl/export_grouped_gemm.py" "$source_root/f16_moe_cutedsl/grouped_gemm_blackwell.py"
 fi
 export PYTHONPATH="$source_root"
 function="dense_moe_sm110_grouped_$profile"
 "$python_bin" "$source_root/f16_moe_cutedsl/export_grouped_gemm.py" --family blackwell \
  --output_dir "$AOT_OUTPUT_DIR/$profile" --file_name "$function" --function_prefix "$function"
done
runtime_archive=$(find "$CUTE_DSL_VENV/lib" -path '*/cu12/lib/libcuda_dialect_runtime_static.a' -print -quit)
test -f "$runtime_archive"
archive="$AOT_OUTPUT_DIR/libapxinf_dense_moe_sm110_cuda12.a"
cp "$runtime_archive" "$archive"
ar rcs "$archive" "$AOT_OUTPUT_DIR/"{bf16,fp16}/*.o
sha256sum "$archive" "$AOT_OUTPUT_DIR/"{bf16,fp16}/*.h > "$AOT_OUTPUT_DIR/artifacts.sha256"
"$python_bin" -m pip freeze > "$AOT_OUTPUT_DIR/environment.txt"
