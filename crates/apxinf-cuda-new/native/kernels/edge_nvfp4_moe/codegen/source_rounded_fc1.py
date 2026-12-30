#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage a profile-rounded FC1 candidate from the exact NVIDIA source.

The original export and existing fused F32 artifact stay unchanged. The
SwiGLU epilogue and its activation QDQ change in a separate source directory.
Generation does not establish numerical or performance acceptance.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--upstream', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--profile', choices=['bf16', 'fp16'], required=True)
args = parser.parse_args()
relative = Path('kernelSrcs/nvfp4_moe_cutedsl/blockscaled_contiguous_gather_grouped_gemm_act_fusion.py')
source = (args.upstream/relative).read_bytes()
expected = 'dcaea8675ff5d7b17189f3a0aa05a42a1b5b219bbb137862e44fd9d06f0042d8'
assert hashlib.sha256(source).hexdigest() == expected, 'requires NVIDIA1231d641 FC1 source'
assert not args.output.exists(), 'use a new candidate directory; never modify an active export'
for directory in ['nvfp4_moe_cutedsl', 'cutedsl_utils']:
    shutil.copytree(args.upstream/'kernelSrcs'/directory, args.output/'kernelSrcs'/directory,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
tree = ast.parse(source)
kernel = next(n for n in tree.body if isinstance(n, ast.ClassDef)
              and n.name == 'BlockScaledContiguousGatherGroupedGemmKernel')
method = next(n for n in kernel.body if isinstance(n, ast.FunctionDef)
              and n.name == '_apply_swiglu_epilogue')
profile_type = 'BFloat16' if args.profile == 'bf16' else 'Float16'
body = f'''        # ApxInf: preserve source linear, SiLU, product dtype boundaries.
        for i in cutlass.range_constexpr(cute.size(acc_vec_up.shape)):
            up = (acc_vec_up[i] * cutlass.Float32(alpha_val)).to(cutlass.{profile_type}).to(cutlass.Float32)
            gate = (acc_vec_gate[i] * cutlass.Float32(alpha_val)).to(cutlass.{profile_type}).to(cutlass.Float32)
            activated = source_div_rn(gate, cutlass.Float32(1.0) + cute.math.exp(-gate, fastmath=False)).to(cutlass.{profile_type}).to(cutlass.Float32)
            tCompute[i] = (up * activated).to(cutlass.{profile_type}).to(cutlass.Float32)
'''
lines = source.decode().splitlines(keepends=True)
patched = ''.join(lines[:method.body[0].lineno-1])+body+''.join(lines[method.end_lineno:])
tree = ast.parse(patched)
quant_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.If)
               and ast.unparse(n.test) == 'cutlass.const_expr(self.generate_sfc)'
               and any(isinstance(x, ast.Assign) and any(isinstance(t, ast.Name)
                   and t.id == 'tTR_rAcc_frg' for t in x.targets) for x in n.body)]
assert len(quant_nodes) == 1
quant = quant_nodes[0]
quant_body = '''                        # ApxInf: canonical group16 RN divisions, finite E4M3.
                        sfc_subtile_idx_mn = (
                            tile_info[0] * self.epi_tile_cnt[0],
                            tile_info[1] * self.epi_tile_cnt[1] + real_subtile_idx,
                        )
                        tCgSFC = tCgSFC_mn[(None, None, None, *sfc_subtile_idx_mn)]
                        tTR_rAcc_frg = cute.logical_divide(tCompute, cute.make_layout(self.sf_vec_size))
                        acc_frg = epilogue_op(tTR_rAcc_frg.load())
                        abs_acc_frg_ir = math.absf(acc_frg.ir_value())
                        abs_acc_frg = type(acc_frg)(abs_acc_frg_ir, acc_frg.shape, acc_frg.dtype)
                        source_global = down_input_scale_tensor[expert_idx]
                        for vi in cutlass.range_constexpr(abs_acc_frg.shape[1]):
                            peak = abs_acc_frg[None, vi].reduce(cute.ReductionOp.MAX, cutlass.Float32(0.0), 0)
                            tCrSFC_pvscale[vi] = fmin(source_div_rn(source_div_rn(peak, cutlass.Float32(6.0)), source_global), cutlass.Float32(448.0), nan=True)
                        tCrSFC.store(tCrSFC_pvscale.load().to(self.sf_dtype))
                        cute.autovec_copy(tCrSFC, tCgSFC)
                        source_scales = tCrSFC.load().to(cutlass.Float32)
                        for vi in cutlass.range_constexpr(cute.size(tCrSFC)):
                            denominator = source_scales[vi] * source_global
                            vec = tTR_rAcc_frg[None, vi]
                            for ei in cutlass.range_constexpr(self.sf_vec_size):
                                if denominator != cutlass.Float32(0.0):
                                    vec[ei] = source_div_rn(vec[ei], denominator)
                                else:
                                    vec[ei] = cutlass.Float32(0.0)
                        acc_vec = tiled_copy_r2s.retile(tCompute).load()
                        tRS_rC.store(acc_vec.to(self.c_dtype))
'''
lines = patched.splitlines(keepends=True)
patched = ''.join(lines[:quant.body[0].lineno-1])+quant_body+''.join(lines[quant.body[-1].end_lineno:])
anchor = 'from moe_compat import ActivationType, is_gated_activation\n'
assert patched.count(anchor) == 1
patched = patched.replace(anchor, 'from apxinf_source_math import source_div_rn\n'+anchor)
helper = '''# SPDX-License-Identifier: Apache-2.0
import cutlass
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
@dsl_user_op
def source_div_rn(a, b, *, loc=None, ip=None):
    return cutlass.Float32(llvm.inline_asm(
        T.f32(), [cutlass.Float32(a).ir_value(loc=loc, ip=ip), cutlass.Float32(b).ir_value(loc=loc, ip=ip)],
        "div.rn.f32 $0, $1, $2;", "=f,f,f", has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))
'''
(args.output/'kernelSrcs/nvfp4_moe_cutedsl/apxinf_source_math.py').write_text(helper)
ast.parse(patched)
(args.output/relative).write_text(patched)
(args.output/'source-policy.json').write_text(json.dumps(dict(
    upstream_revision='1231d6415ce38d0b2f20b3308ac24e58ec4100a8',
    upstream_sha256=expected, candidate_sha256=hashlib.sha256(patched.encode()).hexdigest(),
    profile=args.profile, changed_methods=['_apply_swiglu_epilogue', 'activation QDQ body'],
    math_helper_sha256=hashlib.sha256(helper.encode()).hexdigest(),
    scope='source-profile FC1 plus canonical activation QDQ; original fused F32 export untouched'), indent=2)+'\n')
