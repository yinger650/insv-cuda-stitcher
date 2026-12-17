"""Verify the X5 native NVENC report without a CUDA device."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compare_encoder_hashes import verify_nvenc_tuning


class NvencTuningTest(unittest.TestCase):
    def test_session(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            report = directory / "native-nvenc.json"
            session = dict(record="native-nvenc", tuning="ull", submitted=12085,
                           packets=12085, closed=1, bytes=2003838604)
            report.write_text(json.dumps(session))
            verify_nvenc_tuning(directory, "ull")
            for key, value in (("tuning", "hq"), ("tuning", None), ("packets", 12084), ("submitted", 12084),
                               ("closed", 0), ("bytes", 2003838603), ("record", "sdk")):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, "NVENC"):
                    report.write_text(json.dumps({**session, key: value}))
                    verify_nvenc_tuning(directory, "ull")


if __name__ == "__main__":
    unittest.main()
