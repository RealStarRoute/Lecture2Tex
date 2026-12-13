r"""档1 的 fuse.json 接入测试：不依赖 boards/asr/board_ocr。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STEP = HERE.parent
sys.path.insert(0, str(STEP))

import build_tex_boards as btb


def _fuse() -> dict:
    return {
        "meta": {"video": "demo.mp4", "duration": 40.0,
                 "source": {"asr": "asr.json", "boards": "boards.json"}},
        "sections": [{
            "id": 1, "title": "函数的定义", "t_start": 0.0, "t_end": 40.0,
            "boards": ["b1.png"],
            "blocks": [
                {"kind": "formula", "text": "f(x)=x^2+1",
                 "src": "ocr:B001L001", "t": 10.0, "time_quality": "phrase"},
                {"kind": "speech", "text": "这里讲函数的定义",
                 "src": "asr:u0001", "t": 10.0, "time_quality": "unit"},
                {"kind": "text", "text": "定义域：X，值域：Y",
                 "src": "ocr:B001L002", "t": 20.0, "time_quality": "unit"},
                {"kind": "formula", "text": "\\\\begin{cases}x>0\\\\\\\\x<1\\end{cases}",
                 "src": "ocr:B001L003", "t": 30.0, "time_quality": "unit"},
            ],
        }],
    }


class FuseInputTest(unittest.TestCase):
    def test_retry_only_failed_section(self):
        import json_to_tex as writer
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = _fuse()
            data["sections"].append(dict(data["sections"][0], id=2, title="第二节"))
            (root / "fuse.json").write_text(json.dumps(data), encoding="utf8")
            tex = root / "notes.tex"
            tex.write_text("old", encoding="utf8")
            args = [tmp, "--no-plan", "--workers", "1", "--api", "mock"]
            good = (r"\section{函数}函数的定义域为实数。", {"prompt_tokens": 1, "completion_tokens": 1})
            with patch.object(writer, "chat", side_effect=[good, RuntimeError("offline"), good]) as chat, \
                    patch.object(writer, "section_compile_error", return_value=None):
                self.assertEqual(writer.main(args), 1)
                self.assertEqual(tex.read_text("utf8"), "old")
                self.assertTrue((root / ".writing-incomplete").exists())
                self.assertEqual(writer.main(args), 0)
                self.assertEqual(chat.call_count, 3)
                self.assertFalse((root / ".writing-incomplete").exists())

    def test_reads_fuse_without_upstream_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "fuse.json").write_text(
                json.dumps(_fuse(), ensure_ascii=False), encoding="utf-8")
            out = root / "notes.tex"
            rc = btb.main([str(root), "--out", str(out)])
            self.assertEqual(rc, 0)
            tex = out.read_text(encoding="utf-8")
            self.assertIn("source=fuse.json", tex)
            self.assertIn("函数的定义", tex)
            # 2026-10-19：行间公式统一过 adjustbox 收宽（超宽自动缩到版心）
            self.assertIn("f(x)=x^2+1", tex)
            self.assertIn("adjustbox", tex)
            self.assertIn("这里讲函数的定义", tex)
            self.assertIn("\\\\begin{cases}", tex)
            tier1 = json.loads((root / "tier1.json").read_text(encoding="utf-8"))
            # schema 2：给档2 补了全局视野（outline / notation / 上下节 / 结构环境）
            self.assertEqual(tier1["schema_version"], 2)
            self.assertIn("outline", tier1["meta"])
            self.assertIn("notation", tier1["meta"])
            self.assertEqual(tier1["meta"]["source"], "fuse.json")
            self.assertEqual(tier1["sections"][0]["title"], "函数的定义")
            self.assertFalse((root / "boards.json").exists())
            self.assertFalse((root / "asr.json").exists())

    def test_force_fuse_reports_missing(self):
        with tempfile.TemporaryDirectory() as td:
            rc = btb.main([td, "--source", "fuse"])
            self.assertEqual(rc, 2)

    def test_upstream_fallback_still_selectable(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "fuse.json").write_text(
                json.dumps(_fuse(), ensure_ascii=False), encoding="utf-8")
            # --source upstream must not read fuse; without boards/asr it fails.
            rc = btb.main([str(root), "--source", "upstream"])
            self.assertNotEqual(rc, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class SplitLongTest(unittest.TestCase):
    """档1 的长句断行（超宽公式收窄的第一道闸）。"""

    def test_long_row_is_split(self):
        from build_tex_boards import split_long_rows
        row = ("\\text{设} \\{a_n\\} \\text{为数列，若} \\exists C > 0, "
               "\\text{则} \\{a_n\\} \\text{为} Cauchy \\text{列，}"
               "\\text{并且当} n \\to \\infty \\text{时} q^n \\to 0")
        out = split_long_rows(row, limit=20)
        self.assertGreater(out.count("\\\\\n"), 0, "超长行必须被断开")

    def test_short_row_untouched(self):
        from build_tex_boards import split_long_rows
        row = "\\text{短公式} a_n \\to A"
        self.assertEqual(split_long_rows(row), row)

    def test_does_not_break_inside_math(self):
        """断点后不能紧跟运算符，否则会把一个式子拆到两行。"""
        from build_tex_boards import split_long_rows
        row = "\\text{一} |a_m - a_{m-1}| + \\text{二} |a_{m-1} - a_{m-2}| + \\text{三}"
        out = split_long_rows(row, limit=12)
        for line in out.split("\\\\\n"):
            self.assertFalse(line.lstrip().startswith(("-", "+", "=")),
                             "断行不能以运算符开头：%r" % line[:20])


class InlineMixedBoardLineTest(unittest.TestCase):
    """03 board 格式（中文 + 行内 $…$）不能被当成整段公式塞进行间数学。"""

    LINE = "定义（Cauchy列）对于数列 $\\{a_n\\}$，若 $\\forall \\varepsilon>0$，s.t."

    def test_chinese_outside_math_is_kept(self):
        tex = btb._fuse_block_tex({"kind": "text", "text": self.LINE})
        self.assertIn("对于数列", tex)
        self.assertIn("$\\{a_n\\}$", tex)
        self.assertNotIn("\\displaystyle", tex)

    def test_definition_environment_still_detected(self):
        tex = btb._fuse_block_tex({"kind": "text", "text": self.LINE})
        self.assertTrue(tex.startswith("\\begin{definition}"))

    def test_pure_math_and_old_format_are_not_mixed(self):
        self.assertFalse(btb.is_inline_mixed("$|a_n|\\le M$"))
        self.assertFalse(btb.is_inline_mixed("\\text{证：} $x$"))
        self.assertFalse(btb.is_inline_mixed("取 $m$ 和 $n"))      # $ 不成对
