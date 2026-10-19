"""⑥ assemble 的单元测试：按时间戳把图并进 fuse.json。

钉住四件事（都是实现时真会踩的）：
1. 有板的图按 **board t_done** 落到对应节，并且按时间插在正确位置；
2. 没有时间的图进「未定位」附录节，不静默丢、也不塞进别的节；
3. 重复跑是**幂等**的（先摘旧图块再插，不会越跑越多）；
4. `meta.assemble` 有统计，块上带档1 渲染需要的 `image` 字段。
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import assemble_figures as A  # noqa: E402


def _fuse() -> dict:
    return {
        "meta": {"video": "t.mp4", "duration": 100.0},
        "sections": [
            {"id": 1, "title": "第一节", "t_start": 0.0, "t_end": 50.0,
             "boards": ["boards/b1.png"], "blocks": [
                 {"kind": "speech", "text": "开场", "src": "asr:u0001",
                  "t": 10.0, "t_span": [10.0, 12.0], "time_quality": "unit"},
             ]},
            {"id": 2, "title": "第二节", "t_start": 50.0, "t_end": 100.0,
             "boards": ["boards/b2.png"], "blocks": [
                 {"kind": "speech", "text": "后半段", "src": "asr:u0002",
                  "t": 80.0, "t_span": [80.0, 82.0], "time_quality": "unit"},
             ]},
        ],
        "warnings": [],
    }


def _boards() -> dict:
    return {"boards": [
        {"image": "boards/b1.png", "t_start": 0.0, "t_done": 40.0},
        {"image": "boards/b2.png", "t_start": 50.0, "t_done": 95.0},
    ]}


def _pictures() -> dict:
    return {"pictures": [
        {"id": 7, "image": "pictures/f7.png", "source_image": "boards/b2.png",
         "bbox_native": [1, 2, 3, 4], "type": "diagram", "figure": True},
        {"id": 8, "image": "pictures/f8.png", "source_image": "boards/unknown.png",
         "bbox_native": [0, 0, 1, 1], "type": "diagram", "figure": True},
    ]}


class AssembleTest(unittest.TestCase):
    def _wd(self, td: Path) -> Path:
        wd = td / "w"
        wd.mkdir()
        (wd / "fuse.json").write_text(json.dumps(_fuse(), ensure_ascii=False), encoding="utf-8")
        (wd / "boards.json").write_text(json.dumps(_boards(), ensure_ascii=False), encoding="utf-8")
        (wd / "pictures.json").write_text(json.dumps(_pictures(), ensure_ascii=False), encoding="utf-8")
        return wd

    def test_placed_by_board_time(self):
        with tempfile.TemporaryDirectory() as td:
            wd = self._wd(Path(td))
            st = A.assemble(wd)
            self.assertEqual(st["placed"], 1)
            self.assertEqual(st["appendix"], 1)      # b/unknown.png 没有时间
            fuse = json.loads((wd / "fuse.json").read_text(encoding="utf-8"))
            secs = {s["id"]: s for s in fuse["sections"]}
            figs = [b for b in secs[2]["blocks"] if b["kind"] == "figure"]
            self.assertEqual(len(figs), 1)
            self.assertEqual(figs[0]["image"], "pictures/f7.png")
            self.assertEqual(figs[0]["t"], 95.0)      # 板的 t_done
            self.assertIn("image", figs[0])
            # 附录节
            app = [s for s in fuse["sections"] if s["title"] == A.APPENDIX_TITLE]
            self.assertEqual(len(app), 1)
            self.assertEqual(len(app[0]["blocks"]), 1)

    def test_sorted_into_timeline(self):
        with tempfile.TemporaryDirectory() as td:
            wd = self._wd(Path(td))
            A.assemble(wd)
            fuse = json.loads((wd / "fuse.json").read_text(encoding="utf-8"))
            sec2 = [s for s in fuse["sections"] if s["id"] == 2][0]
            ts = [b.get("t") for b in sec2["blocks"]]
            self.assertEqual(ts, sorted(t for t in ts if t is not None))

    def test_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            wd = self._wd(Path(td))
            A.assemble(wd)
            first = json.loads((wd / "fuse.json").read_text(encoding="utf-8"))
            st2 = A.assemble(wd)
            second = json.loads((wd / "fuse.json").read_text(encoding="utf-8"))
            n1 = sum(1 for s in first["sections"] for b in s["blocks"] if b["kind"] == "figure")
            n2 = sum(1 for s in second["sections"] for b in s["blocks"] if b["kind"] == "figure")
            self.assertEqual(n1, n2, "重复跑不能叠加图块")
            self.assertEqual(st2["removed_previous"], n1)

    def test_no_pictures_is_noop(self):
        with tempfile.TemporaryDirectory() as td:
            wd = self._wd(Path(td))
            (wd / "pictures.json").unlink()
            st = A.assemble(wd)
            self.assertEqual(st["figures"], 0)
            fuse = json.loads((wd / "fuse.json").read_text(encoding="utf-8"))
            self.assertFalse(any(b["kind"] == "figure"
                                 for s in fuse["sections"] for b in s["blocks"]))


if __name__ == "__main__":
    unittest.main()
