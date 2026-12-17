"""Check the exact X5 warp reductions and their guarded fallback without CUDA."""

import hashlib
import os
from pathlib import Path
import re
import unittest

import build_inverse_pair as pair


class ParallelSumsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        default = Path(__file__).resolve().parents[3] / "analysis/gpu/ptx/libMediaSDK.197.sm_87.ptx"
        path = Path(os.environ.get("X5_INVERSE_PTX", default))
        if "X5_INVERSE_PTX" not in os.environ and not path.is_file():
            raise unittest.SkipTest("Set X5_INVERSE_PTX to the local MediaSDK PTX to run these tests")
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != pair.REFERENCE_PTX_SHA256:
            raise ValueError("This test needs the audited X5 PTX")
        cls.source = source.decode()
        cls.bodies = [code for name, (_, code) in pair.entries(cls.source).items()
                      if "KernelPatchInverseSearch" in name and any("P8If" + v in name for v in pair.VARIANTS.values())]

    def test_ordered_sums(self):
        self.assertEqual(len(self.bodies), 4)
        for body in self.bodies:
            result = pair.parallel_sums(body)
            self.assertEqual(result.count("shfl.sync.idx.b32 "), 17)
            self.assertEqual(result.count("bar.warp.sync "), 10)
            self.assertEqual(result.count("ld.shared.v4.f32 "), 40)
            self.assertEqual(re.findall(r"add\.rn\.ftz\.f32 %acc, %acc, %val(\d+);", result),
                             list(map(str, range(32))) * 5)
            for last, count in ((34, 3), (56, 3), (81, 3), (106, 3), (142, 5)):
                for i in range(count):
                    self.assertIn(f"shfl.sync.idx.b32 %f{last-i}, %out, {i}, 31, 0xffffffff;", result)

    def test_guarded_only(self):
        with self.assertRaisesRegex(ValueError, "requires --wavefront"):
            pair.render(self.source, True, specialize=True, sums=True)
        args = dict(include_originals=True, specialize=True, wavefront=True)
        # Generated entries have nested register scopes, so stop at the next
        # entry declaration rather than the first closing brace.
        def kernels(text):
            return dict(entry.split("(", 1) for entry in text.split(".visible .entry ")[1:])

        original = kernels(pair.render(self.source, **args))
        optimized = kernels(pair.render(self.source, **args, sums=True))
        self.assertEqual(original.keys(), optimized.keys())
        for name, code in optimized.items():
            if name not in pair.VARIANTS:
                self.assertEqual(code, original[name])
                continue
            self.assertIn("scratch[5760]", code)
            self.assertEqual(code.split("$generic_pair:")[1], original[name].split("$generic_pair:")[1])

    def test_reject_wrong_order(self):
        body = self.bodies[0]
        first = next(line for line in body.splitlines() if line.startswith("shfl.sync.idx.b32 "))
        altered = first.split(", ")
        altered[2] = altered[3]  # lane 31 instead of lane 0
        with self.assertRaisesRegex(ValueError, "ascending lane order"):
            pair.parallel_sums(body.replace(first, ", ".join(altered), 1))


if __name__ == "__main__":
    unittest.main()
