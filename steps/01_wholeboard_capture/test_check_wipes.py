"""Regression checks for annotation parsing and wipe event matching."""
import tempfile
import unittest
from pathlib import Path

from check_wipes import ordered_match, parse_annotations


class CheckWipesTests(unittest.TestCase):
    def test_parses_fullwidth_and_hms_times(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.txt"
            path.write_text("27：10 b00e01擦板\n01:12:54\tb01e00\n",
                            encoding="utf-8")
            parsed = parse_annotations(path, None)
        self.assertEqual(parsed["b00e01"][0][0], 1630.0)
        self.assertEqual(parsed["b01e00"][0][0], 4374.0)

    def test_limit_excludes_events_after_window(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.txt"
            path.write_text("00:49:57 b01e01\n00:50:01 b01e01\n",
                            encoding="utf-8")
            parsed = parse_annotations(path, 3000.0)
        self.assertEqual([x[0] for x in parsed["b01e01"]], [2997.0])

    def test_matching_is_one_to_one_and_reports_unmatched(self):
        labels = [(10.0, "a"), (30.0, "b")]
        events = [{"t": 11.0}, {"t": 29.0}, {"t": 45.0}]
        pairs, missed, extra = ordered_match(labels, events, 60.0)
        self.assertEqual(pairs, [(0, 0), (1, 1)])
        self.assertEqual(missed, [])
        self.assertEqual(extra, [2])

    def test_far_event_is_not_misreported_as_a_match(self):
        pairs, missed, extra = ordered_match([(1000.0, "label")],
                                              [{"t": 100.0}], 60.0)
        self.assertEqual(pairs, [])
        self.assertEqual(missed, [0])
        self.assertEqual(extra, [0])


if __name__ == "__main__":
    unittest.main()
