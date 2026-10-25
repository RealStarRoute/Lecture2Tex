import unittest

import numpy as np

from select_state_images import _panel_for


class PanelSelectTest(unittest.TestCase):
    def setUp(self):
        top = [[10, 10], [90, 10], [90, 40], [10, 40]]
        bottom = [[10, 50], [90, 50], [90, 80], [10, 80]]
        self.frames = [{"t": 10.0, "panels": [top, bottom]}]

    def test_top_side(self):
        q = _panel_for(self.frames, "c", 10.0, 25.0, [0, 0, 100, 100])
        self.assertIsNotNone(q)
        self.assertLess(float(q[:, 1].mean()), 30.0)

    def test_bottom_side(self):
        q = _panel_for(self.frames, "c", 10.0, 65.0, [0, 0, 100, 100])
        self.assertIsNotNone(q)
        self.assertGreater(float(q[:, 1].mean()), 50.0)

    def test_no_panels(self):
        self.assertIsNone(_panel_for([{"t": 10, "panels": []}], "c", 10.0, 25.0, [0, 0, 1, 1]))


if __name__ == "__main__":
    unittest.main()
