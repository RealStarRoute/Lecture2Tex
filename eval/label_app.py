#!/usr/bin/env python3
r"""浏览器里拖框标注手绘图——不选格子，直接画框。

为什么是网页工具
================
标注要在**你自己的屏幕**上做：WSL 里起一个本地 HTTP 服务，Windows 浏览器打开
``http://localhost:8099`` 就能用（和 DSH 的 3080 是一个通路）。不需要装任何东西。

用法
----
    python eval/label_app.py data/1/boards data/2/boards data/test/picture
    # 浏览器打开 http://localhost:8099

操作
----
- **拖鼠标**：画一个框（一张图可以画多个）
- **点框**：选中；``Delete`` 删除选中；``Ctrl+Z`` 撤销上一步
- **N / 空格**：下一张；**P**：上一张；**E**：本张标为「没有图」
- 每次翻页/点击保存都会**自动写盘**到 ``labels/labels.json``
- 顶部有缩放条（宽幅板页字太小就放大），图片区域可拖动平移

标签格式（训练脚本直接吃）
--------------------------
    {"data/2/boards/b01e00_s00.png": {"boxes": [[0.83,0.25,1.0,1.0]]},
     "data/1/boards/b00e01_s00.png": {"boxes": []}}

``boxes`` 是**归一化坐标**（0~1，原点左上），空数组表示这张图没有手绘图。
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path.cwd()
LABELS_PATH = Path("labels/labels.json")
LOCK = threading.Lock()
DERIVED = ("_src", "_ocr", "_revealed", "_ink")


def collect_images(sources: list[str]) -> list[str]:
    """收集待标注图片（相对工作目录的路径），跳过 *_src/_ocr/_revealed/_ink。"""
    out: list[str] = []
    for s in sources:
        p = (ROOT / s).resolve()
        def _nat(x):
            """1.png, 2.png … 10.png 按数字排，别按字符串（1,10,11,2…）。"""
            return [int(t) if t.isdigit() else t.lower()
                    for t in __import__("re").split(r"(\d+)", x.name)]

        files = sorted(p.glob("*.png"), key=_nat) if p.is_dir() else ([p] if p.is_file() else [])
        for f in files:
            if f.stem.endswith(DERIVED):
                continue
            try:
                out.append(f.relative_to(ROOT).as_posix())
            except ValueError:
                out.append(f.as_posix())
    # 去重保序
    seen: set[str] = set()
    uniq = [x for x in out if not (x in seen or seen.add(x))]
    return uniq


def load_labels() -> dict:
    if LABELS_PATH.is_file():
        try:
            return json.loads(LABELS_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def save_labels(doc: dict) -> None:
    LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = LABELS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(LABELS_PATH)


PAGE = r"""<!doctype html>
<meta charset="utf-8">
<title>手绘图标注</title>
<style>
  body { margin:0; background:#111; color:#eee; font:14px/1.4 system-ui, sans-serif; }
  #bar { display:flex; gap:10px; align-items:center; padding:8px 12px; background:#1c1c1c;
         position:sticky; top:0; z-index:10; flex-wrap:wrap; }
  #bar b { color:#7cc4ff; }
  button { background:#2b2b2b; color:#eee; border:1px solid #444; border-radius:6px;
           padding:5px 10px; cursor:pointer; }
  button:hover { background:#3a3a3a; }
  button.primary { background:#1f6feb; border-color:#1f6feb; }
  button.warn { background:#8a1f1f; border-color:#8a1f1f; }
  #wrap { position:relative; overflow:auto; height:calc(100vh - 52px); }
  #stage { position:relative; transform-origin:0 0; }
  canvas { display:block; cursor:crosshair; }
  #hint { color:#888; }
  #count { color:#7cc4ff; }
</style>
<div id="bar">
  <b id="idx">–</b>
  <span id="name" style="color:#aaa"></span>
  <button id="prev">← 上一张 (P)</button>
  <button id="next">下一张 (N) →</button>
  <button id="empty" class="warn">本张无图 (E)</button>
  <button id="undo">撤销 (Ctrl+Z)</button>
  <span id="hint">拖动=画框 ｜ 点框=选中 ｜ Delete=删除选中</span>
  <label style="color:#888">缩放
    <input id="zoom" type="range" min="100" max="400" value="100" style="width:120px">
    <span id="zv">100%</span>
  </label>
  <span>已标：<span id="count">0</span> 框</span>
</div>
<div id="wrap"><div id="stage"><canvas id="cv"></canvas></div></div>
<script>
let IMAGES = [], CUR = 0, IMG = null, DPR = 1;
let boxes = [], selected = -1, dragStart = null, dragging = false, undoStack = [];
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const wrap = document.getElementById('wrap');

function api(url, opts) { return fetch(url, opts).then(r => r.json()); }

async function boot() {
  const d = await api('/api/images');
  IMAGES = d.images; CUR = d.index || 0;
  renderNav(); await loadImage();
}

function renderNav() {
  document.getElementById('idx').textContent = (CUR + 1) + ' / ' + IMAGES.length;
  document.getElementById('name').textContent = IMAGES[CUR] || '';
  document.getElementById('count').textContent = boxes.length;
}

async function loadImage() {
  const path = IMAGES[CUR];
  const d = await api('/api/label?path=' + encodeURIComponent(path));
  boxes = (d.boxes || []).map(b => b.slice());
  selected = -1; undoStack = [];
  IMG = new Image();
  IMG.onload = () => { resizeCanvas(); draw(); renderNav(); };
  IMG.src = '/img?path=' + encodeURIComponent(path);
}

function zoomFactor() { return parseInt(document.getElementById('zoom').value, 10) / 100; }

function resizeCanvas() {
  const z = zoomFactor();
  DPR = window.devicePixelRatio || 1;
  const w = Math.round(IMG.naturalWidth * z), h = Math.round(IMG.naturalHeight * z);
  cv.width = Math.round(w * DPR); cv.height = Math.round(h * DPR);
  cv.style.width = w + 'px'; cv.style.height = h + 'px';
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  draw();
}

function draw() {
  if (!IMG) return;
  const z = zoomFactor();
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.drawImage(IMG, 0, 0, IMG.naturalWidth * z, IMG.naturalHeight * z);
  boxes.forEach((b, i) => {
    const [x1, y1, x2, y2] = b;
    const X = x1 * cv.width / DPR, Y = y1 * cv.height / DPR;
    const W = (x2 - x1) * cv.width / DPR, H = (y2 - y1) * cv.height / DPR;
    ctx.lineWidth = i === selected ? 3 : 2;
    ctx.strokeStyle = i === selected ? '#ffd400' : '#ff3b30';
    ctx.strokeRect(X, Y, W, H);
    ctx.fillStyle = i === selected ? 'rgba(255,212,0,.18)' : 'rgba(255,59,48,.12)';
    ctx.fillRect(X, Y, W, H);
    ctx.fillStyle = i === selected ? '#ffd400' : '#ff3b30';
    ctx.font = 'bold 12px system-ui';
    ctx.fillText(String(i + 1), X + 4, Math.max(12, Y - 4));
  });
  if (dragging && dragStart) {
    const r = rectFrom(dragStart, lastPos);
    const X = r[0] * cv.width / DPR, Y = r[1] * cv.height / DPR;
    ctx.setLineDash([6, 4]); ctx.strokeStyle = '#4ea1ff'; ctx.lineWidth = 2;
    ctx.strokeRect(X, Y, (r[2] - r[0]) * cv.width / DPR, (r[3] - r[1]) * cv.height / DPR);
    ctx.setLineDash([]);
  }
}

let lastPos = null;
function posOf(ev) {
  const rect = cv.getBoundingClientRect();
  const x = Math.min(Math.max(0, (ev.clientX - rect.left) / rect.width), 1);
  const y = Math.min(Math.max(0, (ev.clientY - rect.top) / rect.height), 1);
  return [x, y];
}
function rectFrom(a, b) {
  return [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1])];
}
function hitTest(p) {
  for (let i = boxes.length - 1; i >= 0; i--) {
    const [x1, y1, x2, y2] = boxes[i];
    if (p[0] >= x1 && p[0] <= x2 && p[1] >= y1 && p[1] <= y2) return i;
  }
  return -1;
}

cv.addEventListener('mousedown', ev => {
  if (ev.button !== 0) return;
  const p = posOf(ev);
  const hit = hitTest(p);
  if (hit >= 0) { selected = hit; draw(); return; }
  dragStart = p; lastPos = p; dragging = true; selected = -1; draw();
});
cv.addEventListener('mousemove', ev => { if (dragging) { lastPos = posOf(ev); draw(); } });
cv.addEventListener('mouseup', ev => {
  if (!dragging) return;
  dragging = false;
  const r = rectFrom(dragStart, posOf(ev));
  dragStart = null;
  if ((r[2] - r[0]) > 0.004 && (r[3] - r[1]) > 0.004) {
    undoStack.push(JSON.stringify(boxes));
    boxes.push(r); selected = boxes.length - 1;
  }
  draw(); renderNav(); save();
});

document.addEventListener('keydown', ev => {
  if (ev.target.tagName === 'INPUT') return;
  const k = ev.key.toLowerCase();
  if (k === 'delete' || k === 'backspace') {
    if (selected >= 0) {
      undoStack.push(JSON.stringify(boxes));
      boxes.splice(selected, 1); selected = -1; draw(); renderNav(); save();
      ev.preventDefault();
    }
  } else if (k === 'z' && (ev.ctrlKey || ev.metaKey)) {
    if (undoStack.length) { boxes = JSON.parse(undoStack.pop()); selected = -1; draw(); renderNav(); save(); }
    ev.preventDefault();
  } else if (k === 'n' || k === ' ') { go(1); ev.preventDefault(); }
  else if (k === 'p') { go(-1); ev.preventDefault(); }
  else if (k === 'e') { goEmpty(); }
  else if (k === 'escape') { selected = -1; draw(); }
});

function go(d) {
  save();
  CUR = Math.min(IMAGES.length - 1, Math.max(0, CUR + d));
  loadImage();
}
function goEmpty() {
  undoStack.push(JSON.stringify(boxes));
  boxes = []; selected = -1; draw(); renderNav(); save();
}

async function save() {
  if (!IMAGES.length) return;
  await api('/api/save', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path: IMAGES[CUR], boxes: boxes })
  });
}

document.getElementById('prev').onclick = () => go(-1);
document.getElementById('next').onclick = () => go(1);
document.getElementById('empty').onclick = goEmpty;
document.getElementById('undo').onclick = () => {
  if (undoStack.length) { boxes = JSON.parse(undoStack.pop()); selected = -1; draw(); renderNav(); save(); }
};
document.getElementById('zoom').oninput = () => {
  document.getElementById('zv').textContent = document.getElementById('zoom').value + '%';
  resizeCanvas();
};
boot();
</script>
"""


class Handler(BaseHTTPRequestHandler):
    images: list[str] = []

    def log_message(self, fmt, *args):        # 安静点
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:                 # noqa: N802
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/":
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif u.path == "/api/images":
            with LOCK:
                doc = load_labels()
            done = [i for i, p in enumerate(self.images) if p in doc]
            idx = (done[-1] + 1) if done else 0
            idx = min(idx, max(0, len(self.images) - 1))
            body = json.dumps({"images": self.images, "index": idx}).encode()
            self._send(200, body, "application/json")
        elif u.path == "/api/label":
            path = unquote((q.get("path") or [""])[0])
            with LOCK:
                doc = load_labels()
            boxes = (doc.get(path) or {}).get("boxes") or []
            self._send(200, json.dumps({"boxes": boxes}).encode(), "application/json")
        elif u.path == "/img":
            rel = unquote((q.get("path") or [""])[0])
            f = (ROOT / rel).resolve()
            if not str(f).startswith(str(ROOT)) or not f.is_file():
                self._send(404, b"not found", "text/plain")
                return
            ctype = mimetypes.guess_type(str(f))[0] or "image/png"
            self._send(200, f.read_bytes(), ctype)
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:                # noqa: N802
        if urlparse(self.path).path != "/api/save":
            self._send(404, b"not found", "text/plain")
            return
        n = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(n).decode("utf-8"))
        except json.JSONDecodeError:
            self._send(400, b"bad json", "text/plain")
            return
        path = str(payload.get("path") or "")
        boxes = [[float(v) for v in b[:4]] for b in (payload.get("boxes") or [])]
        with LOCK:
            doc = load_labels()
            doc[path] = {"boxes": boxes}
            save_labels(doc)
            total = sum(len((v or {}).get("boxes") or []) for v in doc.values())
        self._send(200, json.dumps({"ok": True, "total_boxes": total}).encode(),
                   "application/json")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="浏览器拖框标注手绘图")
    ap.add_argument("sources", nargs="+", help="目录或图片")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--labels", default="labels/labels.json", type=Path)
    args = ap.parse_args(argv)

    global LABELS_PATH
    LABELS_PATH = args.labels

    Handler.images = collect_images(args.sources)
    if not Handler.images:
        print("没有找到待标注图片")
        return 2
    with LOCK:
        doc = load_labels()
    done = sum(1 for p in Handler.images if p in doc)
    import re as _re
    unnum = [im for im in Handler.images
             if not Path(im).stem.isdigit()
             # 板页名 b00e00_s00 是采集产物，被 boards.json 引用，不算「没编号」
             and not _re.fullmatch(r"b\d{2}e\d{2}_s\d{2}", Path(im).stem)]
    if unnum:
        print(f"  ⚠️ 有 {len(unnum)} 张没编号（{Path(unnum[0]).name} 等），"
              "建议先跑：python eval/renumber_images.py <目录> --apply")
    print(f"  待标注 {len(Handler.images)} 张（已标 {done} 张）")
    print(f"  标签文件：{LABELS_PATH.resolve()}")
    print(f"  打开： http://localhost:{args.port}")
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n  已停止；标签已写入", LABELS_PATH.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
