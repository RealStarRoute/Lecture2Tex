"""Exact footer pixels and formula provenance survive OCR compaction."""
import sys
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arbitrate as ar
import board_ocr as bo


class SlideEconomyTest(unittest.TestCase):
    def test_echo_requires_same_image_full_speech_and_equation_evidence(self):
        ref = "那么这里的熵和 W 一有什么关系？我们接下来逐步分析这个问题。" * 8
        prefix = ref.replace("W 一", "$W_1$").replace("熵", "", 1)
        math = r"$V=\frac{123 \times 456}{3}$"
        image = np.zeros((16,16,3), np.uint8)

        def run(text=prefix, prior=math, same=True, speech=ref):
            first = Mock()
            first.read_bytes.return_value = json.dumps({
                "mode":"whole", "task":"board", "ocr_backend":"api",
                "slide_bgr_sha256":hashlib.sha256(image).hexdigest() if same else None,
                "regions":[{"text":prior, "needs_review":False}]}).encode()
            raw = text + "\n\n" + math
            row = {"text":raw,"attempts":1,"candidates":[{"text":raw}]}
            bo._strip_speech_echo([row], speech, first, image)
            self.assertEqual(row["candidates"][0]["text"], raw)
            return row["text"]

        self.assertEqual(run(), math)
        self.assertEqual(run(ref), math)
        self.assertNotEqual(run(same=False), math)
        self.assertNotEqual(run(prior="题设" + math), math)
        self.assertNotEqual(run(prior=math.replace("456","457")), math)
        self.assertNotEqual(run(text=prefix+"因此"), math)
        self.assertNotEqual(run(speech=ref+"注意"), math)
        self.assertNotEqual(run(text=ref[:70],speech=ref[:70]), math)

    def test_blank_gap_preserves_every_mark_and_decoded_jpeg(self):
        frame = np.full((1080, 1432, 3), 235, np.uint8)
        frame[0, 0] = 234
        frame[510, 235, 1] -= 1
        frame[1010:, 200:1245:3] = (122, 24, 51)
        frame[60:420, 22:1410:2] = (182, 91, 64)
        view = bo.slide_request_view(frame)
        shrink = len(frame)-len(view)
        self.assertGreater(shrink, 0)
        self.assertEqual(shrink % 32, 0)
        self.assertGreaterEqual(1010-shrink-511, 96)
        np.testing.assert_array_equal(view[:511], frame[:511])
        np.testing.assert_array_equal(view[-70:], frame[-70:])

        def jpeg(img):
            encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
            return cv2.imdecode(encoded, 1)
        full, small = jpeg(frame), jpeg(view)
        np.testing.assert_array_equal(small[:550], full[:550])
        np.testing.assert_array_equal(small[-100:], full[-100:])

    def test_never_compress_nonuniform_or_internal_rows(self):
        frame = np.full((1080, 1432, 3), 235, np.uint8)
        frame[:220] = 22
        frame[800:] = 21
        frame[0, 0] = 235
        self.assertIs(bo.slide_request_view(frame), frame)
        frame[800:960] = 235
        frame[220:960:45, 321, 0] = 234
        self.assertIs(bo.slide_request_view(frame), frame)

    def test_case_equations_require_matching_payload(self):
        a = r"$\begin{cases}N=n_1+n_2 \\ E=n_1 E_1+n_2 E_2\end{cases}$"
        b = r"$\left\{\begin{array}{l}N=n_1+n_2 \\ E=n_1 E_1+n_2 E_2\end{array}\right.$"
        self.assertTrue(ar._display_equivalent(a,b))
        self.assertFalse(ar._display_equivalent(a,b.replace("+","-")))
        self.assertFalse(ar._display_equivalent(a,b.replace("{l}","{ll}")))

    def test_same_numbered_list_only(self):
        a = r"粒子(数量): $N_1,N_2,...,N_i,... \rightarrow$ 分布"
        b = r"粒子（数量）：$N_1,\ N_2,\dots,N_i,\dots\ \rightarrow$ 分布"
        self.assertTrue(ar._display_equivalent(a,b))
        self.assertFalse(ar._display_equivalent(a,b.replace("N_2","N_3")))
        self.assertFalse(ar._display_equivalent("A B "+a,"AB "+b))

    def test_different_rows_must_not_overwrite_each_other(self):
        fd = r"$x=\frac{1}{A+1}$ (FD)"
        be = r"$\phantom{x=} A-1\quad(\text{BE})$"
        one = [fd, "$-1$ (BE)"]
        two = [fd.replace("(FD)",r"(\text{FD})"), be]
        self.assertTrue(ar._other_equation(be,fd,two,one))
        self.assertFalse(ar._other_equation(be,fd,two,[fd]))
        self.assertFalse(ar._other_equation(be,fd,[be],one))

    def test_reflow_only_with_both_unique_and_ordered(self):
        a, b = r"$X_I=\frac{12}{2}$", r"$X_{II}=\frac{34}{2}$"
        combined = r"$X_{I}=\frac{12}{2}\qquad X_{II}=\frac{34}{2}$"
        self.assertTrue(ar._other_equation(b,combined,[a,b],[combined]))
        self.assertTrue(ar._other_equation(combined,a,[combined],[a,b]))
        for rows in [[b,a],[a,b,a],[a,"new",b],[a.replace("12","13"),b]]:
            self.assertFalse(ar._other_equation(b,combined,rows,[combined]))
            self.assertFalse(ar._other_equation(combined,a,[combined],rows))
