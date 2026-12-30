"""CPU proofs of lookup-window coverage and full-family separation."""
import tempfile
from pathlib import Path
import unittest

from build_gemm_range_index import fnv1a64
from plan_qwen35_recipes import covered_intervals, family_domain, inventory, missing_anchors


class Coverage(unittest.TestCase):
    def test_inverse_matches_native_integer_predicate_through_64k(self):
        for donor in [1, 2, 255, 256, 257, 2047, 2048, 2049, 4096, 10000, 49152, 65536]:
            intervals, _ = covered_intervals([donor], 65536)
            for m in range(1, 65537):
                self.assertEqual(any(lo <= m <= hi for lo, hi in intervals),
                                 abs(donor-m) <= max(256, m//8), (donor, m))

    def test_sparse_anchors_fill_gaps_without_exhaustive_enumeration(self):
        old = [2, 3, 4, 4096, 8192, 16384, 24576, 32768, 49152]
        new = missing_anchors(old, 65536)
        self.assertLess(len(new), 32)
        self.assertEqual(covered_intervals(old+new, 65536)[1], [])
        self.assertTrue(all(1 <= p <= 65536 for p in new))

    def test_exact_only_repair_is_not_counted_as_range_coverage(self):
        v = ['9', '0', '128', '32', '2048', '2', '2', '0', '2', '0', '0', '0',
             '0', '32', '32', '0', '0', '0', '0', '0', '0', '0', '32', '1', '1',
             '268435456', '1', '0']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            keys = []
            for m in [128, 4096]:
                v[2] = str(m)
                key = 'gemm-recipe-v11|ns|current|op|' + '|'.join(v)
                keys.append(key)
                (root / f'{fnv1a64(key):x}.recipe').write_text(key + '\n1 1 1 0\n')
            (root / 'gemm-range-exclusions-v1.txt').write_text(keys[0] + '\n')
            families, excluded = inventory(root, 'current', [], 65536)
            self.assertEqual(families[0]['donors'], [4096])
            self.assertIn(keys[0], excluded)

    def test_aliases_do_not_merge_other_key_fields(self):
        # version/semantic/M/N/K/types/quant/layout/numerics/immutability,
        # all alignments, scale-vector size, scale predicates and policy.
        v = ['9', '0', '128', '32', '2048', '2', '2', '0', '2', '0', '0', '0',
             '0', '32', '32', '0', '0', '0', '0', '0', '0', '0', '32', '1', '1',
             '268435456', '1', '0']
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            def seed(build, m, alpha):
                values = v.copy();values[2], values[23] = str(m), str(alpha)
                key = '|'.join(['gemm-recipe-v11', 'ns', build, 'toolkit=13020', 'op', *values])
                (root/f'{fnv1a64(key):x}.recipe').write_text(key+'\n1 1 1 0\n')
            seed('current', 128, 1);seed('parent', 4096, 1)
            seed('parent', 256, 0);seed('unrelated', 1024, 1)
            families, excluded = inventory(root, 'current', ['parent'], 65536)
            self.assertEqual(excluded, [])
            self.assertEqual(len(families), 2)
            self.assertEqual(sorted(f['donors'] for f in families), [[128, 4096], [256]])
            (root/'bad.recipe').write_text('wrong key\n1 1 1 0\n')
            with self.assertRaises(ValueError):inventory(root, 'current', ['parent'], 65536)

    def test_teacher_forcing_and_target_have_different_domains(self):
        v = ['9', '0', '1', '32', '2048', '2', '2', '0', '2', '0', '0', '0',
             '0', '32', '32', '0', '0', '0', '0', '0', '0', '0', '32', '1', '1',
             '268435456', '1', '0']
        self.assertEqual(family_domain(v, 65536), ('target', 65536))
        v[3] = '512'
        self.assertEqual(family_domain(v, 65536), ('teacher_forcing', 2048))
        v[3] = '8192'
        self.assertEqual(family_domain(v, 65536), ('speculative_rows', 4))
        v[9] = '3'
        self.assertIsNone(family_domain(v, 65536))


if __name__ == '__main__':
    unittest.main()
