"""离线复现提图后预读、语音融合后正式取图的两次调用。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import efficient_writer
import numeric_evidence as evidence


class FigurePrefetchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name).resolve()
        self.rel = "pictures/fig_0001.png"
        self.pic = {"image": self.rel, "caption": "两种气体的速率分布",
                    "source_image": "boards/b001.png"}
        (self.work/"pictures").mkdir()
        self.image = self.work/self.rel
        self.image.write_bytes(b"crop")
        self.index(self.pic)
        call = patch("api_base.APIClient")
        self.api = call.start().return_value.chat_image
        self.addCleanup(call.stop)
        self.api.return_value = ("第一幅", {})

    def index(self, *pics):
        (self.work/"pictures.json").write_text(json.dumps({"pictures":pics}), "utf8")

    def early(self):
        return evidence.describe(self.work, [], prefetch=True)

    def formal(self, *pics):
        with patch("figure_selection.collect_candidate_figures", return_value=(pics, [])):
            return evidence.describe(self.work, [])

    def test_only_fused_images_returned_and_cache_requires_identical_bytes_and_prompt(self):
        self.assertEqual(self.early(), {self.rel:"第一幅"})
        self.assertEqual(self.formal(), {})
        self.assertEqual(self.formal(self.pic), {self.rel:"第一幅"})
        self.assertEqual(self.api.call_count, 1)
        self.image.write_bytes(b"updated")
        self.api.return_value = ("另一幅", {})
        self.assertEqual(self.formal(self.pic), {self.rel:"另一幅"})
        with patch.object(evidence, "VISION_PROMPT", "different"):
            self.formal(self.pic)
        self.assertEqual(self.api.call_count, 3)

    def test_empty_read_is_retried(self):
        self.api.side_effect = [(" ", {}), ("成功", {})]
        with self.assertRaises(ValueError):
            self.early()
        self.assertEqual(self.formal(self.pic), {self.rel:"成功"})
        self.assertEqual(self.api.call_count, 2)

    def test_skip_reference_decorative_and_invalid_paths(self):
        for changes in (dict(reference_only=True), dict(refine={"role":"装饰"}),
                        dict(image="../fig_0001.png"), dict(source_image="../boards/b.png"),
                        dict(image=str(self.image)), dict(figure=False)):
            self.index({**self.pic, **changes})
            self.assertEqual(self.early(), {})
        self.api.assert_not_called()

    def test_verified_series_uses_the_same_snapshot_and_invalidates_on_change(self):
        with patch.object(evidence, "_series_image", side_effect=[b"panel",b"panel",b"new"]):
            self.early()
            self.formal(self.pic)
            self.assertEqual(self.api.call_args.args[1].read_bytes(), b"panel")
            self.formal(self.pic)
            self.assertEqual(self.api.call_args.args[1].read_bytes(), b"new")
        self.assertEqual(self.api.call_count, 2)
        self.assertEqual(self.image.read_bytes(), b"crop")
