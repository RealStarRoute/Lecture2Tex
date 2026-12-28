# -*- coding: utf-8 -*-
"""验证同一 PPT 板上重叠的局部残缺框会自动合并为一张完整大图框。"""
from __future__ import annotations

import unittest
from pathlib import Path
import cv2
import numpy as np

from extract_pictures import Candidate, merge_overlapping_ppt_candidates


class LinkedBoxSequenceTest(unittest.TestCase):
    def setUp(self):
        self.path = Path("sequence.png")
        self.page = np.full((640, 920, 3), 240, np.uint8)
        self.cells = []
        for y in (90, 250, 410):
            for x in (80, 300):
                cv2.rectangle(self.page, (x, y), (x+80, y+80), (0,0,0), 2)
                cv2.putText(self.page, "X", (x+25, y+50), 0, .8, (0,0,0), 2)
                self.cells.append(Candidate((x-8,y-8,x+88,y+88), .6, None,
                                            "trained-diagram", image_path=self.path))
            if y > 90:
                cv2.line(self.page, (160,y+40), (300,y+40), (0,0,0), 8)
                cv2.putText(self.page, "flow", (185,y+10), 0, .7, (0,0,0), 2)
        self.peer = Candidate((600,100,800,300), .8, None, "trained-diagram", image_path=self.path)

    def merge(self, mode="ppt"):
        return merge_overlapping_ppt_candidates(self.cells+[self.peer],
                                                 {self.path:mode}, {self.path:self.page})

    def test_single_region_with_captions_and_untouched_peer(self):
        original = self.page.copy()
        panel, peer = self.merge()
        self.assertEqual(peer, self.peer)
        a,b,r,d = panel.box
        for c in self.cells:
            x,y,u,v = c.box
            self.assertTrue(a <= x and b <= y and r >= u and d >= v)
        np.testing.assert_array_equal(original, self.page)

    def test_require_complete_sequence_and_continuous_bars(self):
        self.assertEqual(len(self.merge("board")), 7)
        self.page[280:300, 205:212] = 240
        self.assertEqual(len(self.merge()), 7)
        self.cells.pop()
        self.assertEqual(len(self.merge()), 6)


class RepeatedSymbolPanelsTest(unittest.TestCase):
    def setUp(self):
        self.path = Path("comparison.png")
        self.page = np.full((640, 920, 3), 240, np.uint8)
        self.rows = (143, 265, 412, 534)
        for y in (199, 468):
            cv2.line(self.page, (111, y), (853, y+2), (0,0,0), 1)
            cv2.line(self.page, (295, y-9), (295, y+9), (0,0,0), 2)
        for y in self.rows:
            cv2.putText(self.page, "S", (60,y), 0, .7, (0,0,0), 2)
            for x in (295,565,755):
                cv2.circle(self.page,(x,y),35,(0,0,0),2)
                cv2.line(self.page,(x,y),(x+28,y),(0,0,0),2)
                cv2.putText(self.page,"45",(x+36,y+38),0,.6,(0,0,0),1)
        cv2.putText(self.page, "Header", (102,49), 0,.7,(0,0,0),2)
        cv2.putText(self.page, "Footer", (503,616), 0,.7,(0,0,0),2)
        self.candidates = [self.candidate((212,89,838,313))]
        self.candidates.extend(self.candidate((x-40,494,x+40,574)) for x in (295,565,755))

    def candidate(self, box):
        return Candidate(box,.7,None,"trained-diagram",image_path=self.path)

    def merge(self, mode="ppt"):
        return merge_overlapping_ppt_candidates(self.candidates,{self.path:mode},{self.path:self.page})

    def test_multiple_disjoint_marks_and_labels_preserved_in_one_panel(self):
        saved = self.page.copy()
        result = self.merge()
        self.assertEqual(len(result),1)
        x,y,r,b = result[0].box
        self.assertLess(x,61)
        self.assertGreater(r,853)
        self.assertTrue(51 < y < 106)
        self.assertTrue(572 < b < 600)
        np.testing.assert_array_equal(self.page, saved)
        self.assertEqual(result[0].image_path,self.path)

    def test_one_partial_panel_can_recover_the_comparison(self):
        self.candidates = self.candidates[:1]
        self.assertGreater(self.merge()[0].box[3],572)

    def test_no_merge_with_foreign_object_or_non_slide(self):
        self.assertEqual(self.merge("chalk"),self.candidates)
        self.candidates.append(self.candidate((70,340,147,406)))
        self.assertEqual(self.merge(),self.candidates)

    def test_no_merge_when_axes_or_marks_are_not_paired(self):
        original = self.page.copy()
        self.page[360:455,700:830] = 240
        self.assertEqual(self.merge(),self.candidates)
        self.page = original
        self.page[452:485] = 240
        self.assertEqual(self.merge(),self.candidates)

    def test_single_axis_with_fragment_at_other_end(self):
        self.page[330:] = 240
        self.candidates = [self.candidate((182,89,673,313)),self.candidate((715,103,795,183))]
        result = self.merge()
        self.assertEqual(len(result),1)
        self.assertGreater(result[0].box[2],853)


class PptOverlapMergeTest(unittest.TestCase):
    def test_merges_two_overlapping_halves_into_single_union_box(self):
        p = Path("b00e00_s09.png")
        cands = [
            Candidate(box=(331, 396, 739, 809), score=0.90, board_state=0,
                      source="diagram-yolo", label="diagram", image_path=p),
            Candidate(box=(402, 375, 885, 651), score=0.85, board_state=0,
                      source="diagram-yolo", label="diagram", image_path=p),
        ]
        colors = {p: np.zeros((1080, 1440, 3), dtype=np.uint8)}
        out = merge_overlapping_ppt_candidates(cands, {p: "ppt"}, colors)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].box, (331, 375, 885, 809))

    def test_merges_three_chain_overlapping_rocket_boxes(self):
        p = Path("b00e00_s24.png")
        cands = [
            Candidate(box=(230, 471, 1080, 690), score=0.90, board_state=0,
                      source="diagram-yolo", label="diagram", image_path=p),
            Candidate(box=(96, 457, 646, 645), score=0.82, board_state=0,
                      source="diagram-yolo", label="diagram", image_path=p),
            Candidate(box=(766, 454, 1287, 643), score=0.80, board_state=0,
                      source="diagram-yolo", label="diagram", image_path=p),
        ]
        colors = {p: np.zeros((1080, 1440, 3), dtype=np.uint8)}
        out = merge_overlapping_ppt_candidates(cands, {p: "ppt"}, colors)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].box, (96, 454, 1287, 690))


if __name__ == "__main__":
    unittest.main()
