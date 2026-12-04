#!/usr/bin/env python3
"""Plan measured Qwen3.6 Thor recipe anchors from complete family keys.

This only writes a shape plan and a geometry report. It does not run the GPU,
invent recipes, or prove that a donor configuration restores or is fastest.
Use the qwen35_recipe_prepare example in separate tuning/validation processes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

from build_gemm_range_index import fnv1a64, read_exclusions


def covered_intervals(donors, maximum):
    # Inverse of |D-M| <= max(256, floor(M/8)). Preserve the exact integer
    # endpoints; testing only powers of two would miss gaps between them.
    spans = sorted((max(1, min(d-256, (8*d+8)//9)),
                    min(maximum, max(d+256, 8*d//7))) for d in donors)
    merged = []
    for lo, hi in spans:
        if lo > hi:
            continue
        if merged and lo <= merged[-1][1]+1:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    gaps, begin = [], 1
    for lo, hi in merged:
        if begin < lo:
            gaps.append([begin, lo-1])
        begin = hi+1
    if begin <= maximum:
        gaps.append([begin, maximum])
    return merged, gaps


def missing_anchors(donors, maximum):
    donors, extra = set(donors), []
    while True:
        _, gaps = covered_intervals(donors, maximum)
        if not gaps:
            return extra
        start = gaps[0][0]
        point = min(maximum, start+max(256, start//8))
        if point >= 512:
            point = max(start, point//128*128)
        extra.append(point)
        donors.add(point)


def family_domain(v, maximum):
    """Default 2048-hidden Qwen3.6 NVFP4/FP8-KV text profile only.

    Target projection/router/shared-expert rows follow the requested chunk.
    MTP teacher forcing is internally chunked at 2048 rows. Proposer and
    verification/materialization profiles have at most four rows. Never
    force the latter families through a fictitious 64K domain.
    """
    if v[0] != '9' or v[1] != '0' or v[7] != '0' or v[8] != '2' or v[11] != '0':
        return None
    n, k, quant = int(v[3]), int(v[4]), int(v[9])
    if quant == 1 and v[5:7] == ['3', '3'] and (n, k) in {
        (8192, 2048), (4096, 2048), (512, 2048), (2048, 4096)
    }:
        return 'target', maximum
    if quant == 4 and v[5:7] == ['6', '6'] and v[21] == '16' and (n, k) in {
        (512, 2048), (2048, 512)
    }:
        return 'target', maximum
    if quant == 0 and v[5:7] == ['2', '2']:
        if k == 2048 and n in {1, 32, 256}:
            return 'target', maximum
        if (n, k) in {(2048, 4096), (512, 2048)}:
            return 'teacher_forcing', min(2048, maximum)
        if (n, k) in {(8192, 2048), (2048, 512)}:
            return 'speculative_rows', min(4, maximum)
    return None


def inventory(directory, current_build, compatible_builds, maximum):
    families, excluded = {}, []
    accepted = {current_build, *compatible_builds}
    exact_only = read_exclusions(directory, "gemm")
    for path in sorted(directory.glob('*.recipe')):
        lines = path.read_text().splitlines()
        if len(lines) != 2 or path.name != f'{fnv1a64(lines[0]):x}.recipe':
            raise ValueError(f'malformed recipe or filename/key mismatch: {path}')
        if lines[0] in exact_only:
            excluded.append(lines[0])
            continue
        a = lines[0].split('|')
        if a[0] != 'gemm-recipe-v11' or a[2] not in accepted:
            continue
        first = a.index('op')+1
        v = a[first:]
        if len(v) != 28:
            raise ValueError(f'unknown GEMM key contract: {path}')
        domain = family_domain(v, maximum)
        if domain is None:
            excluded.append(lines[0])
            continue
        # Only an explicitly accepted old build namespace is canonicalized.
        # Keep toolkit/device/N/K/quantization/layout/policy/alignment intact.
        original_build = a[2]
        a[2], a[first+2] = current_build, '*'
        family = '|'.join(a)
        entry = families.setdefault(family, dict(family=family, domain=domain[0],
                    maximum_m=domain[1], donors=[], source_builds=[]))
        entry['donors'].append(int(v[2]))
        entry['source_builds'].append(original_build)
    if not families:
        raise ValueError('no matching Qwen GEMM families; verify binary and recipe identities')
    for entry in families.values():
        entry['donors'] = sorted(set(entry['donors']))
        entry['source_builds'] = sorted(set(entry['source_builds']))
        entry['eligible_intervals'], entry['geometry_gaps'] = covered_intervals(entry['donors'], entry['maximum_m'])
        entry['additional_anchors'] = missing_anchors(entry['donors'], entry['maximum_m'])
    return list(families.values()), excluded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recipes', required=True, type=Path)
    p.add_argument('--binary', required=True, type=Path,
                   help='The reviewed CUDA binary; build IDs must be present in it')
    p.add_argument('--current-build', required=True)
    p.add_argument('--compatible-build', action='append', default=[],
                   help='Explicit reviewed parent alias, not an arbitrary old namespace')
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--observed-log', type=Path)
    p.add_argument('--max-input-tokens', type=int, default=65536)
    p.add_argument('--max-output-tokens', type=int, default=4096)
    p.add_argument('--plan', required=True, type=Path)
    p.add_argument('--report', required=True, type=Path)
    a = p.parse_args()
    if not 4 <= a.max_input_tokens <= 65536 or a.max_output_tokens < 8:
        p.error('profile requires 4..65536 input tokens and at least 8 output slots')
    c = json.loads((a.checkpoint/'config.json').read_text())['text_config']
    expected = {'hidden_size': 2048, 'num_attention_heads': 16, 'num_key_value_heads': 2,
                'head_dim': 256, 'moe_intermediate_size': 512, 'num_experts': 256}
    if any(c.get(k) != v for k, v in expected.items()):
        p.error('checkpoint is outside this Qwen3.6 Thor geometry profile')
    binary = a.binary.read_bytes()
    builds = set(x.decode() for x in re.findall(rb'gemm-kb1-[0-9a-f]{32}', binary))
    if not {a.current_build, *a.compatible_build} <= builds:
        p.error('requested build/alias absent from the binary; do not combine incompatible banks')
    families, excluded = inventory(a.recipes, a.current_build, a.compatible_build, a.max_input_tokens)
    observed = set()
    if a.observed_log:
        observed = {int(x) for x in re.findall(r'\[apxinf-gemm\] sem=0 m=(\d+)', a.observed_log.read_text())}
        observed = {m for m in observed if 1 <= m <= a.max_input_tokens}
    target, teacher = set(observed), set()
    # Observed on the accepted Thor/CUDA 13 profile: a geometrically eligible
    # FP8 N=8192,K=2048 donor can have an unavailable Lt heuristic at the odd
    # 16K neighbors and M=24001. Measure these contracts instead of trusting geometry.
    target.update(m for m in (16383, 16385, 24001) if m <= a.max_input_tokens)
    for f in families:
        (target if f['domain'] == 'target' else teacher).update(f['additional_anchors'])
    cases, seen = [], set()
    def add(prefix, count, output=8, scalar=False, label='shape'):
        key = (prefix, count, output, scalar)
        if count < 1 or prefix+count > a.max_input_tokens or key in seen:
            return
        seen.add(key)
        cases.append(dict(id=f'{label}-{len(cases):03d}', prefix_tokens=prefix,
                          input_tokens=count, output_tokens=output, scalar=scalar))
    # Exact hot shapes first; measured anchors cover gaps for unknown lengths.
    for m in sorted(target, reverse=True):
        add(0, m, scalar=True, label='target')
    for m in sorted(teacher, reverse=True):
        add(0, min(m+1, a.max_input_tokens), label='teacher')
    for m in [1, 2, 3, 4, 5, 64, 2048, 2049]:
        add(0, m, label='mtp')
    for output in [1, 2, 3, 4]:
        add(0, 64, output=output, label='output-tail')
    for scalar in [True, False]:
        add(0, a.max_input_tokens, scalar=scalar, label='64k-cold')
        for count in [1, 2, 3, 4, min(4096, a.max_input_tokens-1)]:
            add(a.max_input_tokens-count, count, scalar=scalar, label='64k-append')
    plan = dict(kv_capacity=a.max_input_tokens+a.max_output_tokens+3, cases=cases)
    report = dict(performance_result=False, binary_sha256=hashlib.sha256(binary).hexdigest(),
                  current_build=a.current_build, compatible_builds=a.compatible_build,
                  maximum_input_tokens=a.max_input_tokens, physical_kv_capacity=plan['kv_capacity'],
                  observed_m=sorted(observed), family_geometry=families, excluded_keys=excluded,
                  cases=len(cases), limitations=[
                      'Geometry eligibility does not prove restoration, accuracy or fastest tactics',
                      'Default NVFP4 / dynamic FP8 KV text profile; other precision/policy/image/parallel variants need separate acceptance',
                      'Validate using a fresh process, unchanged recipes and zero fallback reports; strict exact-only mode intentionally rejects ranges'])
    for path, value in [(a.plan, plan), (a.report, report)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2)+'\n')
    print(json.dumps({'cases': len(cases), 'families': len(families), 'excluded_families': len(excluded)}))


if __name__ == '__main__':
    main()
