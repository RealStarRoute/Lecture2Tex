"""⑤ 纯音频降级（口授课/考试课 0 板）的切节与入口测试。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import ingest  # noqa: E402


def _asr_doc(n: int = 120, gap_every: int = 10, gap: float = 20.0) -> dict:
    """造 n 条句子，每 gap_every 条留一个 gap 秒的停顿。"""
    segs = []
    t = 0.0
    for i in range(n):
        dur = 4.0
        segs.append({"start": round(t, 2), "end": round(t + dur - 0.4, 2),
                     "text": f"第 {i + 1} 句讲解。"})
        t += dur
        if (i + 1) % gap_every == 0:
            t += gap
    return {"segments": segs}


class AudioSectionsTest(unittest.TestCase):
    def test_splits_on_gap_and_max_len(self):
        units = ingest.normalize_asr(_asr_doc())[1]
        secs = ingest._audio_sections(units, 120 * 4.0)
        self.assertGreaterEqual(len(secs), 2, "有 20s 停顿应切出多节")
        for a, b in zip(secs, secs[1:]):
            self.assertLessEqual(a.t_end, b.t_start + 0.01)
        # 标题带时间范围，供 ⑥ 写稿上下文
        self.assertIn("部分", secs[0].title)
        self.assertLessEqual(len(secs[0].title), 60)

    def test_single_long_flow_hard_split(self):
        doc = _asr_doc(n=300, gap_every=10 ** 9)   # 无停顿的连续讲话
        units = ingest.normalize_asr(doc)[1]
        secs = ingest._audio_sections(units, 300 * 4.0)
        self.assertGreaterEqual(len(secs), 2, "连续讲话也应按 max_len 硬切")
        self.assertLess(max(s.t_end - s.t_start for s in secs), 480 * 1.4)


class LoadInputsAudioOnlyTest(unittest.TestCase):
    def _mk_workdir(self) -> Path:
        d = Path(tempfile.mkdtemp())
        (d / "asr.json").write_text(json.dumps(_asr_doc()), encoding="utf-8")
        return d

    def test_audio_only_builds_sections_without_ocr(self):
        d = self._mk_workdir()
        b = ingest.load_inputs(d, allow_audio_only=True)
        self.assertEqual(b.boards, [])
        self.assertEqual(b.lines, [])
        self.assertGreaterEqual(len(b.sections), 2)
        codes = {w.get("code") for w in b.warnings}
        self.assertIn("audio_only_lecture", codes)

    def test_without_flag_still_raises(self):
        d = self._mk_workdir()
        with self.assertRaises(ingest.InputError):
            ingest.load_inputs(d)

    def test_ocr_present_takes_priority(self):
        # 有正常板级 OCR 行时，audio_only 标志不改变走板级路径
        d = self._mk_workdir()
        (d / "boards.json").write_text(json.dumps(
            {"video": "v.mp4", "boards": [{"stem": "b00e00_s00",
                                           "image": "boards/b00e00_s00.png",
                                           "mode": "ppt"}]}), encoding="utf-8")
        (d / "board_ocr").mkdir()
        (d / "board_ocr" / "b00e00_s00.board_ocr.json").write_text(json.dumps(
            {"schema_version": 1, "image": "boards/b00e00_s00.png",
             "n_regions": 1,
             "regions": [{"id": "r001", "bbox": [0, 0, 10, 10],
                          "source": "tile", "kind": "text",
                          "text": "牛顿第二定律 F=ma"}]}), encoding="utf-8")
        b = ingest.load_inputs(d, allow_audio_only=True)
        codes = {w.get("code") for w in b.warnings}
        self.assertNotIn("audio_only_lecture", codes)
        self.assertGreater(len(b.lines), 0)


if __name__ == "__main__":
    unittest.main()
