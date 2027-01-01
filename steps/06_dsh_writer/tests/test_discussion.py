import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import efficient_writer as writer


class DiscussionTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(42)
        self.parts = ["".join(chr(rng.randrange(0x4e00, 0x9000)) for _ in range(160)) for _ in range(16)]
        self.source = "第2/2章\n本章完整证据\n1 speech asr:u0 哲学伦理学社会学\n" + "\n".join(
            f"{n+2} speech asr:u{n+1} {part}" for n, part in enumerate(self.parts))
        self.body = r"\section{议题}" + "".join(p[:31] for p in self.parts) + "。\n% END-CHAPTER"

    def test_retry_requires_coverage(self):
        with self.assertRaisesRegex(ValueError, "论述正文不足"):
            writer.parse(self.body, [], 16000, source=self.source)
        writer.parse(self.body, [], 16000, source=self.source, fallback=True)
        missing = self.body.replace("".join(p[:31] for p in self.parts[-4:]), self.parts[1][50:])
        with self.assertRaisesRegex(ValueError, "第4段"):
            writer.parse(missing, [], 16000, source=self.source, fallback=True)
        with self.assertRaisesRegex(ValueError, "缺少结束"):
            writer.parse(self.body[:-13], [], 16000, source=self.source, fallback=True)

    def test_stem_and_unknown_keep_floor(self):
        for evidence in ("", self.source + "\n22 formula ocr:B01 $F=ma$",
                         self.source + "\n23 speech asr:u52 请推导矩阵的行列式"):
            with self.assertRaisesRegex(ValueError, "正文相对原始证据过短"):
                writer.parse(self.body, [], 16000, source=evidence, fallback=True)

    def test_tail_requires_dismissal_and_silence(self):
        end = self.source + "\n60 speech asr:u60 今天的课程结束了\n66 speech asr:u61 可以回去了"
        sparse = end + "\n2000 speech asr:u82 嗯"
        self.assertEqual(writer.discussion_tail(sparse), end)
        for src in (end, sparse.replace("第2/2章", "第1/2章"), sparse.replace("可以回去了", "听得见吗"),
                    sparse + "\n2001 speech asr:u83 继续上课", sparse + "\n2099 formula ocr:B1 $x=y$"):
            self.assertEqual(writer.discussion_tail(src), src)

    def test_replay_bound_to_evidence_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "draft-old"
            job = old / "chapter_jobs/01-2"
            live = Path(tmp) / "draft-new/chapter_jobs/01-1"
            for folder in (live, job):
                folder.mkdir(parents=True)
                (folder / "evidence.txt").write_bytes(self.source.encode())
            (job / "draft.txt").write_bytes(self.body.encode())
            self.assertIsNone(writer.recover_discussion(live, self.source))
            report = {"chapters": [{"failure": "正文相对原始证据过短"}]}
            (old / "dsh_telemetry.json").write_text(json.dumps(report))
            self.assertEqual(writer.recover_discussion(live, self.source)["raw"], self.body)
            (live / "evidence.txt").write_bytes(b"different")
            self.assertIsNone(writer.recover_discussion(live, self.source))
