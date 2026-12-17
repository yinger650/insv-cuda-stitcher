import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from x5_output import source_options, verify_source_output


class X5OutputTest(unittest.TestCase):
    source = Path("sample.insv")
    track = dict(width=2880, height=2880, codec_name="hevc", avg_frame_rate="60000/1001")
    inputs = [dict(track, bit_rate="79257525"), dict(track, bit_rate="74864450")]

    def test_video_uses_both_lenses(self):
        with patch("x5_output.subprocess.check_output", return_value=json.dumps(dict(streams=self.inputs))):
            self.assertEqual(source_options(self.source, True),
                             ["-output_size", "5760x2880", "-enable_h265_encoder", "-bitrate", "154121975"])

    def test_still_uses_same_viewport(self):
        self.assertEqual(source_options(self.source, False), ["-output_size", "5760x2880"])

    def test_reject_mismatched_inputs(self):
        for tracks in (self.inputs[:1], [self.inputs[0], self.track],
                       [self.inputs[0], dict(self.inputs[1], width=3840)]):
            with patch("x5_output.subprocess.check_output", return_value=json.dumps(dict(streams=tracks))):
                with self.assertRaises(ValueError):
                    source_options(self.source, True)

    def test_detect_override_of_encoder_bitrate(self):
        video = dict(self.track, width=5760, height=2880, nb_frames="12085", bit_rate="154421062")
        reports = [json.dumps(dict(streams=tracks)) for tracks in ([video], self.inputs)]
        with tempfile.TemporaryDirectory() as tmp, patch("x5_output.subprocess.check_output", side_effect=reports):
            (Path(tmp) / "sdk.log").write_text(
                "Open FFmpegEncoder:hevc_nvenc\nwidth 5760 height 2880 bitrate 79257525 videoGopSize -1")
            with self.assertRaises(ValueError):
                verify_source_output(Path(tmp), self.source)


if __name__ == "__main__":
    unittest.main()
