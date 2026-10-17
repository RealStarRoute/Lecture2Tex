"""无 key 本地假 API 服务器：测通 03_ocr 的 API 分支全链路。

真实 API 要钱、要网、要等 batch 轮询；这个 mock 用标准库 http.server
把 ``api_base.py`` / ``ocr_api.py`` 的每条路径都走一遍：

  * POST /v1/chat/completions   —— 按请求里的提示词返回假识别文本；
  * POST /v1/files              —— 收 JSONL，返回 file_id（数行数）；
  * POST /v1/batches            —— 建 batch（默认第 3 次 poll 后完成）；
  * GET  /v1/batches/{id}       —— 状态机 in_progress -> completed；
  * GET  /v1/files/{id}/content —— 输出 JSONL（每行回一个假结果）。

用法::

    python steps/03_ocr/api_mock.py                 # 127.0.0.1:8464
    python steps/03_ocr/api_mock.py --port 9000

然后（另一个终端）::

    DEEPSEEK_BASE_URL=http://127.0.0.1:8464/v1 \\
    DEEPSEEK_API_KEY=mock-key \\
    python steps/03_ocr/ocr_api.py test
"""

from __future__ import annotations

import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_POLLS_TO_COMPLETE = 3

_FAKE_OCR = "设 f(x)=\\frac{1}{x}+\\ln x，求 f'(1)。"
_FAKE_FORMULA = "\\[\\int_{0}^{1} \\frac{dx}{1+x^{2}} = \\frac{\\pi}{4}\\]"


class _Store:
    """mock 的全部状态（单进程内存）。"""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.batches: dict[str, dict] = {}

    def new_batch(self, file_id: str) -> dict:
        batch_id = f"batch_mock_{int(time.time())}"
        info = {
            "id": batch_id,
            "input_file_id": file_id,
            "status": "in_progress",
            "output_file_id": None,
            "error_file_id": None,
            "request_counts": {"total": 0, "completed": 0, "failed": 0},
            "_polls": 0,
            "_created": time.time(),
        }
        self.batches[batch_id] = info
        return info

    def poll(self, batch: dict) -> dict:
        batch["_polls"] += 1
        if batch["_polls"] >= _POLLS_TO_COMPLETE and batch["status"] != "completed":
            n = batch["request_counts"]["total"]
            batch["status"] = "completed"
            batch["output_file_id"] = f"file_out_{batch['id']}"
            batch["request_counts"]["completed"] = n
            body = self._make_output(batch)
            self.files[batch["output_file_id"]] = body
        return batch

    def _make_output(self, batch: dict) -> bytes:
        raw = self.files[batch["input_file_id"]]
        out = []
        for line in raw.decode("utf-8").splitlines():
            if not line.strip():
                continue
            req = json.loads(line)
            prompt = ""
            content = req["body"]["messages"][0]["content"]
            if isinstance(content, list):
                prompt = next(
                    (p.get("text", "") for p in content if p.get("type") == "text"), ""
                )
            text = _FAKE_FORMULA if "公式" in prompt else _FAKE_OCR
            out.append(
                {
                    "id": f"resp_{req['custom_id']}",
                    "custom_id": req["custom_id"],
                    "response": {
                        "status_code": 200,
                        "body": {
                            "choices": [
                                {"message": {"role": "assistant", "content": text}}
                            ],
                            "usage": {"prompt_tokens": 900, "completion_tokens": 40},
                        },
                    },
                    "error": None,
                }
            )
        return ("\n".join(json.dumps(o, ensure_ascii=False) for o in out)).encode("utf-8")


STORE = _Store()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # 安静点，只报一行
        print(f"  [mock] {self.command} {self.path}")

    # ---- helpers
    def _send(self, code: int, obj) -> None:
        body = (
            obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode("utf-8")
        )
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    # ---- POST
    def do_POST(self):
        if self.path == "/v1/chat/completions":
            body = json.loads(self._read_body().decode("utf-8"))
            content = body["messages"][-1]["content"]
            prompt = ""
            if isinstance(content, str):
                prompt = content
            elif isinstance(content, list):
                prompt = next(
                    (p.get("text", "") for p in content if p.get("type") == "text"), ""
                )
            text = _FAKE_FORMULA if "公式" in prompt else _FAKE_OCR
            if "只回复两个字母" in prompt:
                text = "OK"
            return self._send(
                200,
                {
                    "id": "chat_mock",
                    "choices": [{"message": {"role": "assistant", "content": text}}],
                    "usage": {"prompt_tokens": 900, "completion_tokens": 40},
                },
            )
        if self.path == "/v1/files":
            # 手工解 multipart：找 filename="batch.jsonl" 的那段
            raw = self._read_body()
            m = re.search(
                rb'name="file"; filename="[^"]+"\r\nContent-Type:[^\r]*\r\n\r\n', raw
            )
            payload = raw[m.end():] if m else raw
            payload = payload.rsplit(b"\r\n--", 1)[0]
            file_id = f"file_mock_{len(STORE.files) + 1}"
            STORE.files[file_id] = payload
            n = sum(1 for ln in payload.splitlines() if ln.strip())
            print(f"  [mock] 收到 {n} 条 batch 请求")
            return self._send(200, {"id": file_id, "purpose": "batch", "bytes": len(payload)})
        if self.path == "/v1/batches":
            body = json.loads(self._read_body().decode("utf-8"))
            info = STORE.new_batch(body["input_file_id"])
            raw = STORE.files[body["input_file_id"]]
            info["request_counts"]["total"] = sum(
                1 for ln in raw.splitlines() if ln.strip()
            )
            return self._send(200, info)
        self._send(404, {"error": "not found"})

    # ---- GET
    def do_GET(self):
        if self.path.startswith("/v1/batches/"):
            bid = self.path.rsplit("/", 1)[-1]
            info = STORE.batches.get(bid)
            if info is None:
                return self._send(404, {"error": "no such batch"})
            return self._send(200, STORE.poll(info))
        m = re.match(r"^/v1/files/([^/]+)/content$", self.path)
        if m:
            data = STORE.files.get(m.group(1))
            if data is None:
                return self._send(404, {"error": "no such file"})
            return self._send(200, data)
        if self.path.startswith("/v1/files/"):
            fid = self.path.rsplit("/", 1)[-1]
            if fid in STORE.files:
                return self._send(200, {"id": fid})
        self._send(404, {"error": "not found"})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="03_ocr API 分支的本地假服务器")
    ap.add_argument("--port", type=int, default=8464)
    args = ap.parse_args(argv)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[mock] http://127.0.0.1:{args.port}/v1  （batch 第 {_POLLS_TO_COMPLETE} 次 poll 完成）")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[mock] bye")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
