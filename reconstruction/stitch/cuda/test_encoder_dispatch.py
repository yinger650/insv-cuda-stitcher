"""Binary encoder report checks for the X5 CUDA export."""
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from capture_stitch_draw import unpack_native_encoder
from compare_encoder_hashes import verify_encoder_dispatch


def report():
    data = bytearray()
    for i in range(2):
        data.extend(struct.pack("<qI3i23Ii", 1001 * i, i, 1920, 960, 117, *range(i, i + 23), 0))
    data.extend(bytes(range(64)))
    return dict(record="native-encoder", peak=2, count=2, data=data, tail={"cudaWaveLaunches": 11})


class NativeEncoderTest(unittest.TestCase):
    def test_fields_and_digests(self):
        first, last = unpack_native_encoder([report()], 2)
        self.assertEqual(first["sha256"], bytes(range(32)).hex())
        self.assertEqual(last["sha256"], bytes(range(32, 64)).hex())
        self.assertEqual(first["cudaRender"]["seamDecodeEventWaits"], 14)
        self.assertEqual(first["cudaRenderBypass"], dict(stitch=15, plane=16, draws=17))
        self.assertEqual(last["cudaMedianCalls"], 19)
        self.assertEqual(last["cudaFlowTransfers"], dict(uploads=20, downloads=21))
        self.assertEqual(last["cudaInversePairs"], 22)
        self.assertEqual(last["cudaInverseSplits"], 23)
        self.assertNotIn("cudaWaveLaunches", first)
        self.assertEqual(last["cudaWaveLaunches"], 11)

    def test_bad_header_or_status(self):
        for offset in (0, 8, 12, 16, 20, 116):
            with self.subTest(offset=offset):
                row = report()
                row["data"][120 + offset] ^= 1
                with self.assertRaisesRegex(RuntimeError, "input or send status"):
                    unpack_native_encoder([row], 2)

    def test_missing_duplicate_and_mixed_reports(self):
        for rows in ([], [report(), report()], [dict(report(), data=None)], [dict(report(), peak=5)],
                     [dict(report(), data=report()["data"][:-1])], [report(), {"record": "encoder-digests"}],
                     [dict(report(), tail={"pts": "0"})]):
            with self.assertRaises(RuntimeError):
                unpack_native_encoder(rows, 2)

    def test_worker_must_cover_every_frame(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            worker = dict(record="encoder-hash-worker", count=12085, peak=3, waits=12085,
                          waitNs=42, hashNs=75, nativeDispatch=True)
            for change in (dict(waits=12084), dict(count=12084), dict(nativeDispatch=False), dict(peak=0)):
                (path / "encoder-hash-worker.json").write_text(json.dumps({**worker, **change}))
                with self.assertRaises(ValueError):
                    verify_encoder_dispatch(path)


if __name__ == "__main__":
    unittest.main()
