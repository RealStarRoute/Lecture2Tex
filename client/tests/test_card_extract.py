import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import card_extract as cards, cloud_sync, config


class CardTests(unittest.TestCase):
    def test_exam_only_not_a_failed_model_call(self):
        text = r"\section{考试结束}仅有考务，交卷签到。"
        with patch.object(cards, "source", return_value=text), patch.object(cards.summarize, "_chat") as chat:
            with self.assertRaises(cards.NoLessonContent):
                cards.extract(Path("exam"), 34, True, True)
            chat.assert_not_called()
        self.assertFalse(cards._exam_only(text + r"\section{热力学}理想气体"))
        self.assertFalse(cards._exam_only(text + r"$pV=nRT$"))

    def test_math_only(self):
        self.assertTrue(cards.safe_body(r"有限域 $|E|=p^{n}$，$E\supseteq\mathbb{F}_{p}$。"))
        for text in (r"$\input{file}$", r"\write18{bad}", r"$\csname input\endcsname$",
                     r"$x^{2$", r"$x$$", "$^^41$", "$x%y$"):
            self.assertFalse(cards.safe_body(text))

    def test_review_cache(self):
        with tempfile.TemporaryDirectory() as t, patch.object(config, "runtime_dir", return_value=Path(t)):
            root = Path(t)
            (root / "notes.tex").write_text(r"\begin{document}Theorem $p^n$\end{document}")
            card = dict(topic="代数", title="有限域", body="错误", priority=5)
            updated = dict(index=0, title="有限域阶数", body=r"设 $[E:\mathbb{F}_p]=n$，则 $|E|=p^n$。")
            responses = [json.dumps(dict(cards=[card, card])), json.dumps(dict(fixes=[updated], drop=[1]))]
            with patch.object(cards.summarize, "_chat", side_effect=responses) as chat:
                for _ in range(2):
                    result = cards.extract(root, 4, True, True)
                    self.assertEqual([x["body"] for x in result], [updated["body"]])
                self.assertEqual(chat.call_count, 2)

    def test_empty_model_response_retries_one_lecture(self):
        with tempfile.TemporaryDirectory() as t, patch.object(config, "runtime_dir", return_value=Path(t)):
            folder = Path(t)
            (folder / "notes.tex").write_text("lecture", encoding="utf8")
            card = dict(topic="代数", title="域", body="完整条目")
            responses = ['{"cards":[]}', json.dumps({"cards":[card]}), '{"drop":[]}']
            with patch.object(cards.summarize, "_chat", side_effect=responses) as chat:
                self.assertEqual(cards.extract(folder, 34, True, True)[0]["title"], "域")
                self.assertEqual(chat.call_count, 3)

    def test_tex_only_when_pdf_matches(self):
        with tempfile.TemporaryDirectory() as t:
            folder = Path(t)
            pdf = folder / "notes.pdf"
            pdf.write_bytes(b"%PDF-example")
            (folder / "notes.tex").write_text("preamble\\begin{document}\nabc % private\n"
                                             "\\includegraphics{/home/test.png}\n\\end{document}")
            row = dict(video_id="v", sha256="wrong")
            args = ([{"id": "l"}], {"l":"v"}, {"lectures":{"k":row}}, "https://example.invalid", 10)
            with patch.object(cards.vault, "resolve_lecture_dir", return_value=folder), \
                    patch.object(cloud_sync, "_put_pdf", return_value={"ok":True}) as send:
                self.assertEqual(cloud_sync._publish_sources(*args), (0, 0))
                row["sha256"] = cloud_sync._sha256_file(pdf)
                self.assertEqual(cloud_sync._publish_sources(*args), (1, 0))
                row["has_tex"] = True
                self.assertEqual(cloud_sync._publish_sources(*args), (0, 0))
                self.assertEqual(send.call_count, 1)
                self.assertEqual(send.call_args.args[1], b"abc")

    def test_cloud_source_is_used_as_text_only(self):
        with tempfile.TemporaryDirectory() as t, patch.object(cloud_sync, "fetch_tex", return_value=r"$p^n$"):
            folder = Path(t)
            (folder / "cloud.pdf").write_bytes(b"%PDF-source")
            self.assertEqual(cards.source(folder), r"$p^n$")
