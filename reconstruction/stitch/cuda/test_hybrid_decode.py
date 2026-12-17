"""Check hybrid HEVC GOP selection and reporting without a GPU."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compare_encoder_hashes import verify_upload_queues
from hybrid_decode import spaced_windows, verify_copy_retirement, verify_producer_waits, worker_plan


BOUNDARIES = [*range(0, 12084, 120), 12084]


class CopyRetirementTest(unittest.TestCase):
    def test_local_copy_coverage(self):
        stats = dict(retired=3, waits=1, retireNs=200)
        lane = dict(track=0, index=1, frames=65, direct=62, peerCopies=0)
        verify_copy_retirement(dict(lane, copies=stats))
        with self.assertRaises(RuntimeError):
            verify_copy_retirement(lane)
        for change in (dict(retired=2), dict(retired=4), dict(waits=-1), dict(waits=4),
                       dict(waits=True), dict(retireNs=-1), dict(retireNs=None)):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                verify_copy_retirement(dict(lane, copies={**stats, **change}))

    def test_no_local_copy(self):
        for direct in (0, 60):
            lane = dict(track=1, index=0, frames=60, direct=direct, peerCopies=60 - direct)
            stats = dict(retired=0, waits=0, retireNs=0)
            verify_copy_retirement(dict(lane, copies=stats))
            with self.assertRaises(RuntimeError):
                verify_copy_retirement(dict(lane, copies=dict(stats, retireNs=1)))


class ProducerWaitTest(unittest.TestCase):
    def test_backpressure(self):
        stats = dict(depth=160, waits=40, fullNs=700, startupFullNs=200)
        lane = dict(track=0, index=0, frames=200, peak=160, producer=stats)
        verify_producer_waits(lane, 160)
        verify_producer_waits(dict(lane, frames=120, peak=120,
                                   producer=dict(stats, waits=0, fullNs=0, startupFullNs=0)), 160)
        for change in (dict(waits=41), dict(waits=0), dict(depth=112), dict(startupFullNs=-1),
                       dict(fullNs=100), dict(fullNs=None)):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                verify_producer_waits(dict(lane, producer={**stats, **change}), 160)
        with self.assertRaises(RuntimeError):
            verify_producer_waits(dict(lane, peak=159), 160)
        with self.assertRaises(RuntimeError):
            verify_producer_waits({}, 160)
        verify_producer_waits({}, 112)


class WorkerPlanTest(unittest.TestCase):
    def test_spacing(self):
        for lanes in (1, 2):
            for advance in (0, 2):
                actual = spaced_windows(BOUNDARIES, 9, 20, advance, lanes)
                expected = [9, 14, 19, 23, 28, 33, 38, 43, 47, 52, 57, 62, 66, 71, 76, 81, 86, 90, 95, 100]
                self.assertEqual(actual, [([120 * (g - advance), 84 if g - advance == 100 else 120], i % lanes)
                                          for i, g in enumerate(expected)])
        # The midpoint 50.5 goes to GOP 51, not GOP 50.
        self.assertEqual(spaced_windows(BOUNDARIES, 1, 3, 0, 1)[1], ([6120, 120], 0))

    def test_spacing_bounds(self):
        for first, count, advance in [(0, 10, 0), (1, 101, 0), (7, 10, 7), (1, 1, 0), (99, 3, 0)]:
            with self.assertRaisesRegex(ValueError, "Invalid CPU"):
                spaced_windows(BOUNDARIES, first, count, advance, 1)

    def test_spacing_extremes(self):
        for first in range(1, 100):
            for count in range(2, 102 - first):
                for shift in {0, first - 1}:
                    plan = spaced_windows(BOUNDARIES, first, count, shift, 2)
                    gops = [start // 120 for (start, _), _lane in plan]
                    self.assertEqual((gops[0], gops[-1]), (first - shift, 100 - shift))
                    gaps = [b - a for a, b in zip(gops, gops[1:])]
                    self.assertGreaterEqual(min(gaps), 1)
                    self.assertLessEqual(max(gaps) - min(gaps), 1)
                    self.assertEqual(sum(n for (_, n), _lane in plan), count * 120 - (0 if shift else 36))

    def test_verify_spaced_windows(self):
        report = dict(record="hybrid-decode", spacedWindows=[12, 18], advance=2, workersPerTrack=2,
                      trackRanges=[], owners=[], workerTimings=[], decoders=[])
        for track in (0, 1):
            plan = spaced_windows(BOUNDARIES, 12, 18, 2 * track, 2)
            report["trackRanges"].append([span for span, _ in plan])
            report["owners"].append([owner for _, owner in plan])
            for lane in (0, 1):
                windows = [dict(first=i, count=n) for (i, n), owner in plan if owner == lane]
                report["workerTimings"].append(dict(track=track, lane=lane, windows=windows))
            cpu = 2160 if track else 2124
            report["decoders"].append(dict(track=track, input=12084, output=12084, cpu=cpu,
                                           native=12084 - cpu, upload=dict(count=cpu)))
        with TemporaryDirectory() as path:
            def verify(shift):
                (Path(path) / "hybrid-decode.json").write_text(json.dumps(report), encoding="utf-8")
                verify_upload_queues(Path(path), None, False, windows=[12, 18, shift])

            verify(2)
            with self.assertRaisesRegex(ValueError, "schedule"):
                verify(1)
            report["owners"][1][1] = 0
            with self.assertRaisesRegex(ValueError, "owners"):
                verify(2)
            report["owners"][1][1] = 1
            report["trackRanges"][0][-1][1] = 120
            with self.assertRaisesRegex(ValueError, "windows"):
                verify(2)

    def test_default_order(self):
        for lanes in (1, 2):
            plan = worker_plan(BOUNDARIES, 7, 1, lanes)
            self.assertEqual(plan, [([120 * g, 120], i % lanes)
                                    for i, g in enumerate(range(6, 101, 7))])

    def test_independent_intervals(self):
        # GOP 80 is requested by both workers. Only the primary gets it.
        for shift in (0, 1):
            plan = worker_plan(BOUNDARIES, 10, shift, 2, 16)
            main = [([120 * g, 84 if g == 100 else 120], 0) for g in range(10 - shift, 101, 10)]
            extra = [([120 * (g - shift), 120], 1) for g in (16, 32, 48, 64, 96)]
            self.assertEqual(plan, sorted(main + extra))

    def test_secondary_delay(self):
        for shift in (0, 2):
            plan = worker_plan(BOUNDARIES, 9, shift, 2, 12, 1)
            expected = [([120 * (i - shift), 120], 0) for i in range(9, 100, 9)]
            expected.extend(([120 * (i - shift), 120], 1) for i in range(13, 98, 12))
            self.assertEqual(plan, sorted(expected))
            self.assertEqual(len(plan), 19)
        # A delayed window ending in the short GOP must use its real length.
        tail = worker_plan(BOUNDARIES, 9, 0, 2, 12, 4)
        self.assertEqual(tail[-1], ([12000, 84], 1))
        self.assertEqual(worker_plan(BOUNDARIES, 9, 0, 2, 12, 0),
                         worker_plan(BOUNDARIES, 9, 0, 2, 12))
        for interval, delay in ((None, 1), (12, -1), (12, 12), (12, 13)):
            with self.assertRaises(ValueError):
                worker_plan(BOUNDARIES, 9, 0, 2, interval, delay)

    def test_invalid_secondary(self):
        for shift, lanes, secondary in ((0, 1, 16), (3, 2, 3), (0, 2, 20)):
            with self.assertRaises(ValueError):
                worker_plan(BOUNDARIES, 10, shift, lanes, secondary)

    def test_delayed_window_coverage(self):
        # Build an independent oracle one GOP at a time, including collisions
        # and cases where no work remains for the secondary decoder.
        for interval in range(6, 13):
            for second in range(7, 18):
                for delay in range(second):
                    for shift in range(min(interval, second)):
                        args = (BOUNDARIES, interval, shift, 2, second, delay)
                        expected = []
                        for gop in range(1, 101):
                            slot = gop + shift
                            if slot % interval == 0:
                                lane = 0
                            elif slot > delay and (slot - delay) % second == 0:
                                lane = 1
                            else:
                                continue
                            expected.append(([120 * gop, 84 if gop == 100 else 120], lane))
                        if any(owner == 1 for _, owner in expected):
                            self.assertEqual(worker_plan(*args), expected, args[1:])
                        else:
                            with self.assertRaises(ValueError):
                                worker_plan(*args)

    def test_verify_assignments(self):
        self.check_assignments(0)
        self.check_assignments(1)

    def check_assignments(self, delay):
        report = dict(record="hybrid-decode", workersPerTrack=2, primaryIntervals=[9, 10],
                      secondaryInterval=16, advance=1, trackRanges=[], owners=[], workerTimings=[], decoders=[])
        if delay:
            report["secondaryDelay"] = delay
        for track, interval in enumerate(report["primaryIntervals"]):
            plan = worker_plan(BOUNDARIES, interval, track, 2, 16, delay)
            report["trackRanges"].append([span for span, _ in plan])
            report["owners"].append([owner for _, owner in plan])
            for lane in (0, 1):
                windows = [dict(first=i, count=n) for (i, n), owner in plan if owner == lane]
                report["workerTimings"].append(dict(track=track, lane=lane, windows=windows))
            cpu = sum(n for (_, n), _ in plan)
            report["decoders"].append(dict(track=track, input=12084, output=12084, cpu=cpu,
                                           native=12084 - cpu, upload=dict(count=cpu)))
        with TemporaryDirectory() as path:
            def verify(interval, expected=delay):
                (Path(path) / "hybrid-decode.json").write_text(json.dumps(report), encoding="utf-8")
                verify_upload_queues(Path(path), None, False, interval, secondary_delay=expected)

            verify(16)
            with self.assertRaisesRegex(ValueError, "delay"):
                verify(16, delay + 1)
            report["secondaryDelay"] = delay + 1
            with self.assertRaisesRegex(ValueError, "assignment"):
                verify(16, delay + 1)
            report["secondaryDelay"] = delay
            with self.assertRaisesRegex(ValueError, "interval"):
                verify(17)
            report["owners"][1][0] = 1
            with self.assertRaisesRegex(ValueError, "assignment"):
                verify(16)
            report["owners"][1][0] = 0
            report["workerTimings"][0]["windows"].pop()
            with self.assertRaisesRegex(ValueError, "windows"):
                verify(16)


if __name__ == "__main__":
    unittest.main()
