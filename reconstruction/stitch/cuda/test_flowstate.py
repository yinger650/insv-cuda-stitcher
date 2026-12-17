"""Coverage and mode checks for the continuous X5 FlowState export."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compare_encoder_hashes import verify_flowstate


class FlowStateTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.ref = Path(temp.name) / "reference"
        self.out = Path(temp.name) / "candidate"
        self.log = ("input Gyro Data count: 204456, total size: 204456\n"
                    "set stab type: kStill\nGyroFilter After feed, gyrolib quat size: 12084\n"
                    "PlaneStitchingRenderModelImpl.cc:0525: set stabilizer: 0x1234\n"
                    "flowstate ON, compute type: CPU\nPlaneRenderModelImpl.cc:0209: set stabilizer: null\n")
        for directory in (self.ref, self.out):
            directory.mkdir()
            (directory / "sdk.log").write_text(self.log)

    def report(self, mapper="cuda", **updates):
        state = dict(record="flowstate", frames=12084, changes=12083, mapper=mapper)
        if mapper != "sdk":
            state.update(maps=24168, compared=24168 if mapper == "verify" else 0)
        state.update(updates)
        (self.out / "flowstate.json").write_text(json.dumps(state))

    def test_all_mappers(self):
        for mapper in ("sdk", "cuda", "verify"):
            self.report(mapper)
            verify_flowstate(self.ref, self.out, mapper)

    def test_incomplete_or_static_projection(self):
        for changes in (dict(frames=12083), dict(changes=0), dict(maps=24167), dict(compared=1)):
            self.report(**changes)
            with self.assertRaises(ValueError):
                verify_flowstate(self.ref, self.out, "cuda")

    def test_missing_comparisons(self):
        self.report("verify", compared=0)
        with self.assertRaises(ValueError):
            verify_flowstate(self.ref, self.out, "verify")

    def test_mismatched_configuration(self):
        self.report()
        for line in ("set stab type: kStill", "flowstate ON", "set stabilizer: 0x1234",
                     "input Gyro Data count: 204456", "gyrolib quat size: 12084"):
            (self.ref / "sdk.log").write_text(self.log.replace(line, "disabled"))
            with self.assertRaises(ValueError):
                verify_flowstate(self.ref, self.out, "cuda")


if __name__ == "__main__":
    unittest.main()
