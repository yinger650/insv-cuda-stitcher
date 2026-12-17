"""Check v4 replay inputs before opening an SDK process."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from capture_fds_checkpoints import load_resume_checkpoint
from capture_stitch_history import write_fds_manifest


class ResumeCheckpointTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.manifest = self.directory / "fds-checkpoints.json"
        self.files = {}
        for role, size in (("10", 303000), ("-10", 303000), ("motion", 194400), ("initial-flow", 9600)):
            name = f"fds-120120-{role}.bin"
            data = bytes(size)
            (self.directory / name).write_bytes(data)
            self.files[name] = dict(file=name, sourcePts=120120, bytes=size, sha256=hashlib.sha256(data).hexdigest())
        write_fds_manifest(self.manifest, [120], self.files, compact="gop")

    def test_aggregate_and_published_manifest(self):
        self.assertEqual(load_resume_checkpoint(self.directory, 120), self.files)
        self.manifest.rename(self.directory / "fds-checkpoints-120.json")
        self.assertEqual(load_resume_checkpoint(self.directory, 120), self.files)

    def test_wrong_frame_or_version(self):
        with self.assertRaises(ValueError):
            load_resume_checkpoint(self.directory, 240)
        data = json.loads(self.manifest.read_text())
        data["version"] = 3
        self.manifest.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            load_resume_checkpoint(self.directory, 120)

    def test_each_plane_is_checked(self):
        for name, entry in self.files.items():
            with self.subTest(name=name):
                path = self.directory / name
                path.write_bytes(b"\x01" + bytes(entry["bytes"] - 1))
                with self.assertRaisesRegex(ValueError, "Corrupt"):
                    load_resume_checkpoint(self.directory, 120)
                path.write_bytes(bytes(entry["bytes"]))

    def test_valid_digest_but_wrong_layout(self):
        name = "fds-120120-motion.bin"
        (self.directory / name).write_bytes(b"")
        self.files[name].update(bytes=0, sha256=hashlib.sha256(b"").hexdigest())
        write_fds_manifest(self.manifest, [120], self.files, compact="gop")
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            load_resume_checkpoint(self.directory, 120)


if __name__ == "__main__":
    unittest.main()
