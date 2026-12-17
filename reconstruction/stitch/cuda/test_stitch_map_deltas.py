"""Validate delta transfer counters independently of CUDA and the SDK."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compare_encoder_hashes import verify_map_deltas


class MapDeltasTest(unittest.TestCase):
    def test_delta_coverage(self):
        last = dict(cudaRender=dict(hostMapFrames=12084, asyncFrames=12084, hostMapUploads=24168))
        data = dict(record="map-deltas", full=1, partial=12083, unchanged=0, chunks=9537980,
                    uploadBytes=1259413360, originalBytes=4833600000)
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            path = directory / "map-deltas.json"
            verify_map_deltas(directory, last, False)
            with self.assertRaises(FileNotFoundError):
                verify_map_deltas(directory, last, True)
            path.write_text(json.dumps(data))
            verify_map_deltas(directory, last, True)
            with self.assertRaisesRegex(ValueError, "asynchronous"):
                verify_map_deltas(directory, {}, True)
            for change in (dict(record="unrelated"), dict(full=True), dict(full=0), dict(partial=12082),
                           dict(chunks=9537981), dict(chunks=1, uploadBytes=400132),
                           dict(uploadBytes=400000 + 128 * data["chunks"]), dict(originalBytes=0),
                           dict(full=12084, partial=0, chunks=0, uploadBytes=data["originalBytes"])):
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, "stitch map"):
                    path.write_text(json.dumps(dict(data, **change)))
                    verify_map_deltas(directory, last, True)


if __name__ == "__main__":
    unittest.main()
