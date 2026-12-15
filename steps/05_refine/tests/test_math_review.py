"""数学复核离线回归，禁止加载真实模型或访问收费服务。"""

from pathlib import Path
import json
import os
import sys
import tempfile
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

STEPS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STEPS / d) for d in ["05_refine", "common", "06_json_to_tex", "03_ocr"]]
import math_speech as speech
import math_review as review
import math_views as views
import plan
import json_to_tex as tex


def check(text, ocr, **kwargs):
    return review.decide(
        {"ocr": ocr, **kwargs.get("views", {})},
        list(speech.equations(text)),
        kwargs.get("ppt", ""),
        kwargs.get("context", text),
        kwargs.get("role", "supplement"),
    )


class Claims(unittest.TestCase):
    def test_coords(self):
        a, b = check(
            "x一等于三倍的y一，x二等于二分之一的y二",
            r"\begin{cases}x_1=3y_1\\x_2=\frac{1}{2}y_2\end{cases}",
        )
        self.assertEqual(a["latex"], "x_{1}=3y_{1}")
        self.assertEqual(b["latex"], r"x_{2}=\frac{1}{2}y_{2}")
        self.assertEqual(b["grade"], "medium")
        self.assertIn("x^{1}=3y^{1}", a["speech"]["alternatives"])

    def test_short_pause(self):
        words = [Obj(start=1, end=2, text="x等于"), Obj(start=2.4, end=3, text="一")]
        self.assertEqual(speech.statements(words)[0]["end"], 3)
        words[-1].start = 8
        self.assertFalse(speech.statements(words))

    def test_unsupported(self):
        for s in [
            "x等于零分之一",
            "x不等于y",
            "x等于0.5",
            "x等于1/3",
            "x等于二点五",
            "x等于y除以z",
            "x等于y的三次方",
        ]:
            self.assertFalse(list(speech.equations(s)), s)

    def test_notation(self):
        n = list(speech.notation("R二，A一乘以A二不一定等于A二乘以A一"))
        self.assertTrue(n[1]["caution"])
        self.assertIn(r"\mathbb{R}^{2}", n[0]["options"])
        self.assertIn("A_{1}A_{2}", n[1]["options"])
        self.assertFalse(list(speech.equations("A一乘以A二不一定等于A二乘以A一")))
        self.assertEqual(check("B等于A的转置", "B=A^T")[0]["grade"], "medium")

    def test_conflicts(self):
        for expr, label in [
            ("x=4y_1", "系数"),
            ("x=3y^1", "上下标"),
            ("x=3z_1", "变量"),
            ("x=-3y_1", "运算符"),
        ]:
            c = check("x等于三倍的y一", "x=3y_1", views={"blind": expr})[0]
            self.assertEqual(c["grade"], "conflict")
            self.assertIn(label, "".join(c["issues"]))

    def test_no_rewrite(self):
        self.assertFalse(check("x等于y", "", ppt="x=y"))
        self.assertEqual(check("x等于y", "x=y+z")[0]["grade"], "conflict")
        for phrase in ["反例", "刚才写错了", "这不成立", "是不是"]:
            self.assertEqual(check(phrase + "x等于y", "x=y")[0]["grade"], "conflict")
        self.assertEqual(check("x等于y", "x=y", role="question")[0]["grade"], "conflict")

    def test_matrix(self):
        self.assertEqual(
            check("C等于A乘以B", "C=AB", context="A 2×3 B 4×5")[0]["grade"], "conflict"
        )
        self.assertEqual(
            check("C等于A乘以B", "C=AB", ppt="C=AB", context="A 2×3 B 3×5")[0]["grade"], "high"
        )

    def test_partial(self):
        frag = r"\frac{y=Ax}{0}"
        self.assertEqual(check("y等于Ax", frag)[0]["grade"], "low")
        c = check("Ax等于b，y等于Ax", "Ax=b\n" + frag, views={"earlier": frag})
        self.assertEqual([e["latex"] for e in c if e["grade"] == "medium"], ["Ax=b", "y=Ax"])

    def test_conditions(self):
        ocr = "x_1+y_1+z_1=0\nx_2+y_2+z_2=0"
        self.assertEqual(len(check("", ocr, ppt="x+y+z=0", role="derivation")), 2)
        self.assertFalse(check("", ocr, ppt="x+y-z=0", role="derivation"))
        self.assertFalse(check("", ocr, ppt="x+y+z=0", role="question"))

    @patch.dict(os.environ, MATH_REVIEW_MODE="smart")
    def test_modality(self):
        img = "boards/delta_0010.png"
        page = Obj(image=img, t_start=1, t_done=8, lines=[Obj(text=r"A_1A_2\neq A_2A_1")])
        bundle = Obj(
            workdir=Path("."),
            raw_ocr={"boards": [dict(image=img, cause="mixed_delta", t_start=1, t_done=8)]},
            boards=[page],
            asr_items=[Obj(start=2, end=6, text="A一乘以A二不一定等于A二乘以A一")],
        )
        sections = [dict(blocks=[dict(kind="figure", image=img, board=img)])]
        stats, events = review.review(sections, bundle)
        self.assertEqual(stats["review_queue"], [img])
        self.assertEqual(events[0]["grade"], "conflict")
        self.assertFalse(events[0]["inserted"])

    def test_timeline(self):
        history = {}
        row = dict(t_start=5, t_done=10, image="one", slide="A")
        e = review.timeline(row, "spelling", [], r"\text{线性} linear", history)
        self.assertTrue(e["bilingual"])
        row.update(image="two", t_start=11, t_done=18)
        e = review.timeline(row, "supplement", [Obj(start=16, text="画一条直线")], "", history)
        self.assertEqual(e["previous"], "one")
        self.assertEqual(e["cues"][0]["actions"], ["作图"])
        self.assertIsNone(review.timeline(dict(row, slide="B"), "", [], "", history)["previous"])


class Bounded(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "board_ocr"
        self.out.mkdir()
        self.model = Mock()
        self.model.recognize.return_value = "x=3y"
        self.rows = []
        for i in range(12):
            image = f"d{i}.png"
            cv2.imwrite(str(self.root / image), np.zeros((25, 42, 3), np.uint8))
            (self.out / f"d{i}.board_ocr.json").write_text(
                json.dumps({"regions": [{"text": "x=y"}]})
            )
            self.rows.append(dict(image=image, t_start=1, t_done=6, cause="mixed_delta"))
        (self.root / "boards.json").write_text(json.dumps({"boards": self.rows}))

    def test_light(self):
        for mode in ["off", "light"]:
            with patch.dict(os.environ, MATH_REVIEW_MODE=mode):
                views.reread(self.out, self.model)
        self.model.recognize.assert_not_called()

    @patch.dict(os.environ, MATH_REVIEW_MODE="smart")
    def test_caps(self):
        self.assertEqual(views.reread(self.out, self.model, seconds=0)["reads"], 0)
        r = views.reread(self.out, self.model)
        self.assertEqual(r["reads"], 10)
        self.assertEqual(r["api_calls"], 0)
        self.assertEqual(self.model.recognize.call_count, 10)
        self.assertEqual(views.priority(dict(cause="ppt"), "x=y", "等于", True), 0)
        sig = r["records"]["d0.png"]["signature"]
        (self.root / "d0.png").write_bytes(b"other")
        self.assertNotEqual(sig, views.signature(self.root, self.rows[0]))

    @patch.dict(os.environ, MATH_REVIEW_MODE="full")
    def test_failure(self):
        self.model.recognize.side_effect = ValueError("do not persist")
        r = views.reread(self.out, self.model)
        self.assertIn("ValueError", str(r))
        self.assertNotIn("do not persist", str(r))

    def test_no_frame_leak(self):
        frame = np.zeros((60, 960, 3), np.uint8)
        cv2.rectangle(frame, (15, 10), (80, 35), (255, 255, 255), 2)
        crop = frame[:50, :100].copy()
        cap = Mock()
        cap.read.return_value = (True, frame)
        page = dict(t_start=1, t_picked=10, rect=[0, 0, 100, 50])
        out, trace = views.rewind(cap, page, crop, [12, 8, 4])
        self.assertIn("median", out)
        self.assertEqual(len(trace), 2)
        cap.read.return_value = (True, np.zeros_like(frame))
        self.assertFalse(views.rewind(cap, page, crop, [2])[0])

    @patch.dict(os.environ, MATH_REVIEW_MODE="smart")
    def test_api_reuses_existing_dispute(self):
        import arbitrate

        image = self.root / "boards/delta_0000.png"
        image.parent.mkdir()
        cv2.imwrite(str(image), np.zeros((64, 128, 3), np.uint8))
        (self.root / "boards.json").write_text(
            json.dumps({"boards": [dict(image="boards/delta_0000.png", cause="mixed_delta")]})
        )
        client = Mock()
        client.chat_image.return_value = ('{"1":"B"}', {})
        blind = dict(regions=[dict(text="x_1+y_1=0")])
        final = dict(regions=[dict(text="x_1+y_2=0")])
        arbitrate.arbitrate_board(client, image, blind, blind)
        client.chat_image.assert_not_called()
        arbitrate.arbitrate_board(client, image, blind, final, upscale=1)
        client.chat_image.assert_called_once()
        self.assertEqual(client.chat_image.call_args.args[1].shape, (64, 128, 3))
        self.assertEqual(final["arbitration_view"], "contrast")

    @patch.dict(os.environ, MATH_REVIEW_MODE="smart")
    def test_uncertain_formula_reverts_to_crop(self):
        image = "boards/delta_0100.png"
        (self.root / "boards").mkdir()
        (self.root / image).write_bytes((self.root / "d0.png").read_bytes())
        page = Obj(image=image, t_start=1, t_done=8, lines=[Obj(text="x=3y")])
        bundle = Obj(
            workdir=self.root,
            raw_ocr={"boards": [dict(image=image, cause="mixed_delta", t_start=1, t_done=8)]},
            boards=[page],
            asr_items=[Obj(start=2, end=6, text="x等于四倍的y")],
        )
        for enabled in [False, True]:
            blocks = [dict(kind="formula", board=image, text="x=3y")]
            meta, events = review.review([dict(blocks=blocks)], bundle, allow_figures=enabled)
            self.assertEqual(events[0]["grade"], "conflict")
            self.assertEqual(len(blocks), 1 + enabled)
            self.assertEqual(bool(blocks[0].get("reference_only")), enabled)
            if enabled:
                self.assertEqual(blocks[1]["image"], image)

    def test_prompt_and_render(self):
        fig = dict(kind="figure", image="d0.png", src="figure:d0", text="原图", t=1)
        formula = dict(kind="formula", text="x=3y", src="math:B1:1", board="d0.png", t=1)
        doc = dict(meta={}, sections=[dict(title="示例", id=1, blocks=[formula, fig])])
        b, s, f = plan.collect(doc)
        self.assertFalse(b)
        replanned = plan.apply(doc, [dict(title="示例", lines=[])], b, s, f)
        segs, *_ = tex.load_segments_fuse(replanned)
        self.assertFalse(segs[0]["lines"])
        txt, n = tex.insert_figures("%%FIG1%%", segs[0]["figures"], self.root)
        self.assertEqual(n, 1)
        self.assertEqual(txt.count("x=3y"), 1)
        self.assertIn("d0.png", txt)
