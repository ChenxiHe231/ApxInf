import tempfile
from pathlib import Path
import unittest
from build_gemm_range_index import fnv1a64, render


class ExactOnlyRepairs(unittest.TestCase):
    def write_recipe(self, root, key):
        path = root / f"{fnv1a64(key):x}.recipe"
        path.write_text(key + "\n1 1 1 0\n")
        return path

    def test_exact_repair_does_not_become_range_donor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old, repair = "gemm-recipe-v11|old", "gemm-recipe-v11|repair"
            original = self.write_recipe(root, old)
            extra = self.write_recipe(root, repair)
            self.assertIn(repair.encode(), render(root, "gemm"))
            (root / "gemm-range-exclusions-v1.txt").write_text(repair + "\n")
            self.assertEqual(render(root, "gemm"), (old + "\n").encode())
            self.assertTrue(extra.is_file())
            self.assertEqual(extra.read_text(), repair + "\n1 1 1 0\n")
            self.assertEqual(original.read_text(), old + "\n1 1 1 0\n")

    def test_unknown_exclusion_and_foreign_operator_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_recipe(root, "gemm-recipe-v11|old")
            sidecar = root / "gemm-range-exclusions-v1.txt"
            for key in ["gemm-recipe-v11|missing", "attention-recipe-v8|old"]:
                sidecar.write_text(key + "\n")
                with self.assertRaises(ValueError):
                    render(root, "gemm")


if __name__ == "__main__":
    unittest.main()
