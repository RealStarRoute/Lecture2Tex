"""board_ocr --workers：API 后端并发识别，每张图的语音上下文不能串。

本地起一个回显服务器（回复 = 提示词末尾），环境变量把 base_url / key 指过去，
真实 api_config.json 里的 key 不会被发出去。

    python -m unittest steps/03_ocr/test_board_ocr_workers.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import board_ocr  # noqa: E402


class SchedulingTest(unittest.TestCase):
    def test_priority_keeps_every_image(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            first = root/"board_ocr_pass1"
            first.mkdir()
            paths = [root/f"board{i}.png" for i in range(4)]
            for p, size in zip(paths,[20,80,40,20]):
                p.write_bytes(bytes(size))
            for p, value in zip(paths, ["{}", '{"recognition_seconds":2}', '{"recognition_seconds":8}', "{"]):
                (first/f"{p.stem}.board_ocr.json").write_text(value)
            self.assertEqual(board_ocr._parallel_order(paths,first), [paths[i] for i in [1,2,0,3]])
            self.assertEqual(board_ocr._parallel_order(paths,root/"board_ocr"), [paths[i] for i in [2,1,0,3]])
            self.assertEqual(board_ocr._parallel_order(paths,root/"custom"), paths)


class BoardListRetryTest(unittest.TestCase):
    def test_contiguous_numbered_symbol_explanations(self):
        from board_structure import BoardRegion, recognize_region
        image = np.zeros((48, 96, 3), np.uint8)
        region = BoardRegion("test", (0, 0, 96, 48), "whole")
        full = "讨论：1) $T$ 表示温度\n2) $E$ 是内能\n3) 保持体积不变 $S(E)$"
        for text, attempts in [(full, 1), (full.replace("3)", "5)"), 2),
                               (full.splitlines()[0], 2), (full + " $x)$", 2),
                               (full + " $x^{2$", 2), (full + " +", 2)]:
            model = mock.Mock()
            model.recognize.return_value = text
            row = recognize_region(model, image, region, task="board", whole_board_api=True)
            self.assertEqual(row["attempts"], attempts, text)
            self.assertEqual(row["text"], text)
            self.assertTrue(row["needs_review"])

    def test_numbering_is_not_a_reason_to_repeat_paid_ocr(self):
        text = "讨论：1) 第一种方法\n2) 第二种方法 $f(x)=g((x+1))$\n10) 总结"
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("api_base.load_api_config", return_value={"endpoints": {}}), \
                mock.patch("api_base.APIClient.chat_image", return_value=(text, {})) as read:
            root = Path(tmp)
            cv2.imwrite(str(root/"img.png"), np.zeros((48, 96, 3), np.uint8))
            for dest in ("board_ocr_pass1", "board_ocr"):
                rc = board_ocr.main([tmp, "--mode", "whole", "--task", "board",
                                     "--ocr-backend", "api", "--outdir", str(root/dest)])
                self.assertEqual(rc, 0)
                doc = json.loads((root/dest/"img.board_ocr.json").read_text(encoding="utf-8"))
                row = doc["regions"][0]
                self.assertEqual((row["text"], row["attempts"]), (text, 1))
                self.assertTrue(row["needs_review"])
            self.assertEqual(read.call_count, 2)

    def test_real_errors_and_other_modes_still_reread(self):
        from board_structure import BoardRegion, recognize_region
        image = np.zeros((48, 96, 3), np.uint8)
        region = BoardRegion("test", (0, 0, 96, 48), "whole")
        for text in ("1) 标题 $f(x))$", "1) 标题 $x^{2$", "1) 标题 $x$ +",
                     "1) 标题 $f(x)", "1) 标题 $x)(y$", "1) 标题\n$x($\n$y)$",
                     "1) 标题 $x($ 和 $y)$", "2) + x", "$x+1)$ 中文"):
            with self.subTest(text=text):
                model = mock.Mock()
                model.recognize.return_value = text
                row = recognize_region(model, image, region, task="board", whole_board_api=True)
                self.assertEqual(row["attempts"], 2)
        model = mock.Mock()
        model.recognize.return_value = "1) 标题"
        self.assertEqual(recognize_region(model, image, region, task="board")["attempts"], 2)


class SlideViewTest(unittest.TestCase):
    def test_editor_chart_edge_keeps_full_slide_and_rejects_unreliable_border(self):
        frame = np.full((1064, 1920, 3), 212, dtype=np.uint8)
        frame[:48] = (50, 60, 160)
        frame[161:981, 533:1625] = 190
        frame[162:980, 534:1624] = 235
        frame[280:820, 1590] = 0  # 图表的边缘
        np.testing.assert_array_equal(board_ocr.slide_view(frame), frame[156:986, 528:1630])
        frame[161:981, 1631:1637] = 225  # 外侧灰底不一致
        self.assertIs(board_ocr.slide_view(frame), frame)
        frame[161:981, 1631:1637] = 212
        frame[300:750, 1624:1643] = 235  # 图片溢出页面，右边框不完整
        self.assertIs(board_ocr.slide_view(frame), frame)

    def test_editor_notes_separator_stays_in_crop_and_ambiguous_frame_is_rejected(self):
        frame = np.full((1064, 1920, 3), 212, dtype=np.uint8)
        frame[:48] = (50, 60, 160)
        frame[186:878, 656:1578] = 190
        frame[187:877, 657:1577] = 235
        frame[893, :] = 190
        np.testing.assert_array_equal(board_ocr.slide_view(frame), frame[181:899, 651:1583])
        frame[893, :] = 212
        frame[186:878, 1579] = 190  # 两条竖线都符合 4:3 尺寸
        self.assertIs(board_ocr.slide_view(frame), frame)

    def test_only_editor_removes_chrome_and_preserves_pixels(self):
        frame = np.full((1064, 1920, 3), 212, dtype=np.uint8)
        frame[:48] = (50, 60, 160)
        frame[161:981, 533:1625] = 190
        frame[162:980, 534:1624] = 235
        frame[600:651, 542:1618] = 0
        np.testing.assert_array_equal(board_ocr.slide_view(frame), frame[156:986, 528:1630])
        frame[:48] = 122
        self.assertIs(board_ocr.slide_view(frame), frame)
        frame[:48] = (50, 60, 160)
        frame[161:980, 533] = 212
        self.assertIs(board_ocr.slide_view(frame), frame)
        small = frame[100:300]
        self.assertIs(board_ocr.slide_view(small), small)


_LOCK = threading.Lock()
_STATE = {"inflight": 0, "peak": 0}


class _Echo(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        content = body["messages"][-1]["content"]
        prompt = next(p["text"] for p in content if p.get("type") == "text")
        with _LOCK:
            _STATE["inflight"] += 1
            _STATE["peak"] = max(_STATE["peak"], _STATE["inflight"])
        time.sleep(0.2)                       # 让并发真的重叠
        with _LOCK:
            _STATE["inflight"] -= 1
        out = json.dumps({"choices": [{"message": {"content": prompt[-12:]}}],
                          "usage": {"prompt_tokens": 1, "completion_tokens": 1}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


class WorkersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_usage = tempfile.TemporaryDirectory()
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), _Echo)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.env = mock.patch.dict(os.environ, {
            "DEEPSEEK_BASE_URL": f"http://127.0.0.1:{cls.srv.server_address[1]}/v1",
            "DEEPSEEK_API_KEY": "test-key",
            "NO_PROXY": "127.0.0.1",
            "LECTURE_USAGE_DB": str(Path(cls.tmp_usage.name) / "usage.sqlite3"),
        })
        cls.env.start()

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.srv.shutdown()
        cls.tmp_usage.cleanup()

    def _run(self, td: Path, workers: int) -> dict[str, str]:
        imgs = td / "imgs"
        imgs.mkdir(exist_ok=True)
        stems = [f"b00e00_s{i:02d}" for i in range(6)]
        for s in stems:
            cv2.imwrite(str(imgs / f"{s}.png"), np.full((120, 300, 3), 40, np.uint8))
        out = td / f"out{workers}"
        speech = {s: f"<ctx-{s[-3:]}>" for s in stems}
        with mock.patch.object(board_ocr, "_board_speech", lambda *a: speech):
            rc = board_ocr.main([str(imgs), "--mode", "whole", "--task", "board",
                                 "--ocr-backend", "api", "--no-retry", "--asr", "x",
                                 "--workers", str(workers), "--outdir", str(out)])
        self.assertEqual(rc, 0)
        res = {}
        for s in stems:
            doc = json.loads((out / f"{s}.board_ocr.json").read_text(encoding="utf-8"))
            self.assertEqual(doc["image"], f"../imgs/{s}.png")
            self.assertEqual(doc["overlay"], f"{s}.regions.png")
            res[s] = "".join(str(r.get("text", "")) for r in doc["regions"])
        return res

    def test_duplicate_requests_keep_each_board_and_reset_between_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(6):
                cv2.imwrite(str(root/f"{i}.png"), np.full((100, 200, 3), 50+i//5, np.uint8))
            with mock.patch.object(board_ocr, "_board_speech", return_value={"4":"different"}), \
                    mock.patch("api_base.APIClient.chat_image", return_value=("abc", {})) as read:
                for n in (1, 2):
                    out = root/f"out{n}"
                    self.assertEqual(board_ocr.main([tmp, "--mode", "whole", "--task", "board",
                        "--ocr-backend", "api", "--asr", "x", "--workers", "4",
                        "--no-retry", "--outdir", str(out)]), 0)
                    self.assertEqual(read.call_count, 3*n)
                    self.assertEqual(len(list(out.glob("*.board_ocr.json"))), 6)

    def test_empty_and_failed_read_do_not_poison_next_call(self):
        api = board_ocr.APIBoardModel(mode="whole", max_new_tokens=100, device=None)
        img = np.zeros((12, 12, 3), np.uint8)
        with mock.patch.object(api._client, "chat_image",
                               side_effect=[RuntimeError("network"), ("", {}), ("ok", {})]) as read:
            with self.assertRaises(RuntimeError):
                api.recognize(img, task="board")
            for expected in ("", "ok", "ok"):
                self.assertEqual(api.recognize(img, task="board"), expected)
            self.assertEqual(read.call_count, 3)

    def test_daily_limit_stops_queue_without_empty_cache(self):
        requests = []
        def reject(handler):
            requests.append(1)
            handler.send_response(429)
            handler.end_headers()
            handler.wfile.write("本设备今日生成量较多".encode())
        with tempfile.TemporaryDirectory() as td, mock.patch.object(_Echo, "do_POST", reject):
            for n in range(3):
                cv2.imwrite(str(Path(td)/f"b00e00_s0{n}.png"), np.full((120, 300, 3), 40, np.uint8))
            rc = board_ocr.main([td, "--mode", "whole", "--task", "board", "--ocr-backend", "api",
                                 "--workers", "1", "--outdir", str(Path(td)/"out")])
            self.assertEqual(rc, 1)
            self.assertEqual(len(requests), 1)
            self.assertFalse(list(Path(td).rglob("*.board_ocr.json")))

    def test_parallel_matches_serial_and_contexts_stay_per_image(self):
        with tempfile.TemporaryDirectory() as td:
            _STATE["peak"] = 0
            par = self._run(Path(td), 3)
            self.assertGreater(_STATE["peak"], 1, "并发没生效")
            ser = self._run(Path(td), 1)
        self.assertEqual(par, ser)
        for s, text in par.items():
            self.assertIn(f"<ctx-{s[-3:]}>", text)


if __name__ == "__main__":
    unittest.main()
