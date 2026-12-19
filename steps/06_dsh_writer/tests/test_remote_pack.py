"""远端写稿只发送实际引用资源。"""
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from remote_dsh_client import pack_lecture_inputs


class PackageTest(unittest.TestCase):
    def test_referenced_inputs_are_lossless(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"pictures").mkdir()
            (root/"fuse.json").write_text('{"image":"pictures/main.png"}')
            for name in ("main.png", "draft.png", "video.mp4"):
                (root/"pictures"/name).write_bytes(b"original")
            with zipfile.ZipFile(io.BytesIO(pack_lecture_inputs(root))) as z:
                self.assertEqual(set(z.namelist()), {"pictures/main.png", "fuse.json"})
                self.assertEqual(z.read("pictures/main.png"), b"original")
