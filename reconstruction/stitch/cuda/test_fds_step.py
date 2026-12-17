"""Coverage guards for X5 FDS graph exports and checkpoint runs."""

from contextlib import redirect_stdout
from io import StringIO
import unittest

from compare_encoder_hashes import verify_step_graph


class StepGraphTest(unittest.TestCase):
    def test_both_workers(self):
        with redirect_stdout(StringIO()):
            for calls, graphs, launches, changes in (
                (6, 0, 0, 0), (16, 0, 0, 0), (18, 2, 2, 0),
                (966, 2, 950, 1896), (24006, 2, 23990, 47976), (24172, 2, 24156, 48308),
            ):
                verify_step_graph(dict(graphs=graphs, launches=launches, changes=changes), calls, True)

    def test_missing_report(self):
        verify_step_graph(None, 24172)
        with self.assertRaisesRegex(ValueError, "coverage"):
            verify_step_graph(None, 24172, True)

    def test_bad_report(self):
        stats = dict(graphs=2, launches=24156, changes=48308)
        for field in stats:
            for delta in (-1, 1):
                with self.subTest(field=field, delta=delta), self.assertRaisesRegex(ValueError, "coverage"):
                    verify_step_graph({**stats, field: stats[field] + delta}, 24172)


if __name__ == "__main__":
    unittest.main()
