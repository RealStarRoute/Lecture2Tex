"""Offline regressions for image identity, camera overlaps and TeX bookkeeping."""
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import slide_variants as sv


def editor(obstructed=False, wrong=False):
    image = np.full((1080, 1920, 3), 212, np.uint8)
    image[:65] = [40, 75, 175]
    slide = np.full((811, 1081, 3), 235, np.uint8)
    for y in range(120, 700, 80):
        cv2.putText(slide, f"Velocity = {y}", (60, y), cv2.FONT_HERSHEY_SIMPLEX,
                    1.8, (40, 40, 40), 4)
    cv2.circle(slide, (750, 400), 170, (190, 50, 80), 6)
    if obstructed:
        cv2.putText(slide, "p=2", (920, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 4)
    image[177:988, 560:1641] = slide
    cv2.rectangle(image, (560, 177), (1640, 987), (190,)*3)
    for i, top in enumerate((175, 384, 593, 802)):
        selected = i == 1
        thumb = cv2.resize(slide, (254, 191), interpolation=cv2.INTER_AREA)
        if not selected or wrong:
            thumb = cv2.flip(thumb, 1)
        image[top:top+191, 36:290] = thumb
        color = (45, 70, 161) if selected else (188,)*3
        cv2.rectangle(image, (36, top), (289, top+190), color, 2 if selected else 1)
    image[:272, 1440:] = 0
    image[2:270, 1442:1918] = 164
    return image


def figure(n, pic):
    return (r"\begin{center}" + "\n" +
            rf"\includegraphics[width=.55\linewidth]{{pictures/fig_{pic:04d}.png}}" + "\n" +
            r"\\[2pt]{\small\textbf{图 " + str(n) + r"}\quad PPT：曲线" +
            rf"{n}。\tstamp{{00:0{n}}}{{图 · 00:0{n} · figure:fig\_{pic:04d}}}\allowbreak" +
            r"}\label{fig:" + str(n) + "}\n" + r"\end{center}" + "\n")


class TestSlideVariants(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "boards").mkdir()
        (self.root / "pictures").mkdir()
        self.sidebar = self.root / "pictures/fig_0001.png"
        self.sidebar.write_bytes(b"untouched")
        pics = [{"id": i, "board_mode": "ppt", "source_image": "boards/a.png",
                 "bbox_native": box}
                for i, box in enumerate(([2, 360, 330, 586], [610, 295, 1220, 812]), 1)]
        (self.root / "pictures.json").write_text(json.dumps({"pictures": pics}), "utf8")
        self.tex = figure(1, 1) + figure(2, 2) + figure(3, 3)

    def run_repair(self, image, tex=None):
        (self.root / "boards/a.png").write_bytes(cv2.imencode(".png", image)[1].tobytes())
        return sv.repair(self.root, self.tex if tex is None else tex)

    def test_recovered_slide_subsumes_only_a_visible_exact_crop(self):
        pics = [{"id": i, "source_image": "boards/a.png", "figure_mode": "ppt-direct"}
                for i in (1, 2)]
        meta = self.root / "pictures.json"
        meta.write_text(json.dumps({"pictures": pics}), "utf8")
        full = cv2.cvtColor(editor()[177:988, 560:1641], cv2.COLOR_BGR2BGRA)
        crop = full[:350, :610, :3].copy()
        crop = cv2.copyMakeBorder(crop, 1, 0, 2, 0, cv2.BORDER_CONSTANT, value=(185,)*3)
        path = self.root / "pictures/fig_0002_page.png"
        self.sidebar.write_bytes(cv2.imencode(".png", crop)[1].tobytes())
        second = figure(2, 2).replace("0002.png", "0002_page.png").replace(
            r"}\label", r" 补图\tstamp{00:08}{图 · figure:fig\_0008}\allowbreak}\label")
        tex = figure(1, 1) + second + figure(3, 3) + r"参见图~{2}。图\ref{fig:3}"

        def repair(image, src=tex):
            path.write_bytes(cv2.imencode(".png", image)[1].tobytes())
            return sv.repair(self.root, src)

        result = repair(full)
        self.assertEqual(result.count(r"\includegraphics"), 2)
        self.assertIn("0002_page.png", result)
        self.assertIn(r"参见图~{1}。图\ref{fig:2}", result)
        self.assertEqual(re.findall(r"\\label\{fig:(\d+)\}", result), ["1", "2"])
        self.assertEqual(re.findall(r"\\tstamp\{[^}]+\}\{[^}]+\}", result),
                         re.findall(r"\\tstamp\{[^}]+\}\{[^}]+\}", tex))
        self.assertEqual(result, repair(full, result))
        for channel in (0, 3):
            changed = full.copy()
            changed[100, 100, channel] ^= 255
            self.assertEqual(repair(changed), tex)
        for other in (tex + "见图 2–3", tex.replace(second, "正文\n"+second)):
            self.assertEqual(repair(full, other), other)
        pics[0]["source_image"] = "boards/b.png"
        meta.write_text(json.dumps({"pictures": pics}), "utf8")
        self.assertEqual(repair(full), tex)

    def test_verified_blank_camera_and_bookkeeping(self):
        image = editor()
        result = self.run_repair(image)
        self.assertIn("fig_0001_page.png", result)
        self.assertEqual(result.count(r"\includegraphics"), 2)
        self.assertEqual(re.findall(r"\\label\{fig:(\d+)\}", result), ["1", "2"])
        self.assertEqual(re.findall(r"\\textbf\{图 (\d+)\}", result), ["1", "2"])
        self.assertEqual(re.findall(r"\\tstamp\{[^}]+\}", result),
                         re.findall(r"\\tstamp\{[^}]+\}", self.tex))
        self.assertEqual(self.sidebar.read_bytes(), b"untouched")
        data = np.fromfile(self.root / "pictures/fig_0001_page.png", np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        self.assertEqual(frame.shape, (806, 1076, 4))
        self.assertEqual(frame[5, -9, 3], 0)
        np.testing.assert_array_equal(frame[100:, :, :3], image[279:985, 562:1638])
        self.assertEqual(result, sv.repair(self.root, result))

    def test_hidden_text_keeps_original_slide_evidence(self):
        result = self.run_repair(editor(obstructed=True))
        self.assertIn("fig_0001_page.png", result)
        self.assertIn("fig_0002.png", result)
        data = np.fromfile(self.root / "pictures/fig_0001_page.png", np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        self.assertLess(frame.shape[1], 260)
        self.assertLess(frame[:25, -40:].min(), 160)

    def test_no_editor_or_wrong_page_does_not_replace(self):
        self.assertEqual(self.run_repair(editor(wrong=True)), self.tex)
        image = editor()
        image[:65] = 200
        self.assertEqual(self.run_repair(image), self.tex)

    def test_external_references_never_lose_their_target(self):
        for ref in (r"见图 2", r"\ref{fig:2}", r"\hyperref[fig:2]{图}"):
            result = self.run_repair(editor(), self.tex + ref)
            self.assertEqual(result.count(r"\includegraphics"), 3)
            self.assertIn(ref, result)
            self.assertIn(r"\label{fig:2}", result)

    def test_cross_frame_reuse_checks_the_entire_thumbnail(self):
        image = editor()
        _, _, active = sv._screen(image)
        thumb = sv._mini(image, active)
        self.assertTrue(sv._same_thumb(thumb, thumb.copy()))
        changed = thumb.copy()
        changed[12:15, 226:229] = 10
        self.assertFalse(sv._same_thumb(thumb, changed))
        self.assertFalse(sv._same_thumb(changed, thumb))

    def test_repeated_full_page_retains_local_reference_after_renumber(self):
        tex = (figure(1,1) + figure(2,2) + figure(3,3) +
               "\\section{另一个应用}\n" + figure(4,1) + "图中的横轴不变。")
        result = self.run_repair(editor(),tex)
        self.assertEqual(result.count(r"\includegraphics"),2)
        self.assertIn("参见图~{1}",result)
        self.assertIn("图中的横轴不变。",result)
        self.assertEqual(result.count(r"\tstamp"),4)
        self.assertEqual(sv.repair(self.root,result),result)

    def test_forward_link_only_after_a_complete_page_exists(self):
        tex = figure(1,2) + figure(2,3) + figure(3,1)
        result = self.run_repair(editor(),tex)
        self.assertIn("参见图~{2}",result)
        self.assertEqual(result.count(r"\includegraphics"),2)
        self.assertEqual(result.count(r"\tstamp"),3)
        self.assertIn("曲线1",result)
        obstructed = self.run_repair(editor(obstructed=True),tex)
        self.assertIn("fig_0002.png",obstructed)
        self.assertNotIn("参见图~",obstructed)

    def test_thumbnail_recovery_keeps_visible_pixels_and_rejects_unsafe_seams(self):
        image = editor(obstructed=True)
        box,_,active = sv._screen(image)
        raw = sv._crop(image,box,2)
        page = sv._main(image,box,active,recover=True)
        self.assertIsNotNone(page)
        self.assertLess(page[:95,-150:].min(),185)
        np.testing.assert_array_equal(page[145:],raw[145:])
        np.testing.assert_array_equal(page[:,:850],raw[:,:850])
        damaged = raw.copy()
        damaged[:170,873:880] = 0
        self.assertIsNone(sv._recover_corner(damaged,sv._crop(image,active,4),878,93))
        self.assertIsNone(sv._recover_corner(raw,cv2.flip(sv._crop(image,active,4),1),878,93))

    def test_plots_need_independent_label_and_tick_agreement(self):
        page = np.full((500,500,3),234,np.uint8)
        for x,t in [(15,"a"),(190,"b"),(360,"c")]:
            cv2.rectangle(page,(x,8),(x+111,90),(213,206,155),-1)
            cv2.putText(page,t,(x+26,65),0,1.9,(0,0,0),5)
        cv2.line(page,(30,400),(475,400),(30,30,30),4)
        cv2.line(page,(30,400),(230,150),(225,45,35),6)
        cv2.line(page,(230,150),(450,360),(25,45,210),6)
        def check(a,b):
            data = []
            for i,m in enumerate((a,b)):
                name = f"pictures/test{i}_context.png"
                (self.root/name).write_bytes(cv2.imencode(".png",m)[1].tobytes())
                data.append({"file":name})
            return sv._repeated_chart(self.root,*data)
        self.assertTrue(check(page,page))
        extra = page.copy()
        cv2.putText(extra,"X",(300,355),0,.6,(0,0,0),2)
        self.assertFalse(check(extra,page))
        changed = page.copy()
        changed[8:91,15:127] = (213,206,155)
        self.assertFalse(check(page,changed))


if __name__ == "__main__":
    unittest.main()
