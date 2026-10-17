"""DeepSeek v4.1 API 识别入口（03_ocr 的 API 分支）。

与 ``ocr_lines.py`` 同 I/O 契约：读 ``<lines_dir>/lines.json``，写
``<lines_dir>/ocr.json``（schema 一致，下游 07_tier1_tex 不用改）。
区别只在识别引擎——本地 PaddleOCR-VL 换成远端 API：

  * ``direct`` —— 逐行直调 chat，即时出结果，全价；
  * ``batch``  —— 整批上传 + 轮询 + 取回，约半价、24h 完成窗口，
                  适合整堂课上百行板书的一次性处理。

用法::

    python steps/03_ocr/ocr_api.py test                    # 连通性自检
    python steps/03_ocr/ocr_api.py direct data/5/lines    # -> ocr.json
    python steps/03_ocr/ocr_api.py batch  data/5/lines
    python steps/03_ocr/ocr_api.py status  <batch_id>     # 查批次
    python steps/03_ocr/ocr_api.py collect <batch_id> data/5/lines  # 断线取回

配置：复制 ``api_config.example.json`` 为 ``api_config.json`` 填入
base_url / api_key / model，或用环境变量 ``DEEPSEEK_API_KEY`` 等。
无 key 也能测：先起 ``api_mock.py``，再
``DEEPSEEK_BASE_URL=http://127.0.0.1:8464/v1 DEEPSEEK_API_KEY=mock``。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2

from api_base import (
    APIError,
    APIClient,
    describe_config,
    encode_image,
    load_api_config,
)

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# 与 PaddleOCR-VL 的任务语义对齐；措辞按通用多模态模型习惯重写。
PROMPTS: dict[str, str] = {
    "ocr": (
        "你是板书 OCR 引擎。逐字识别图中的全部板书内容，保持原有阅读顺序；"
        "数学表达式用 LaTeX。只输出识别结果本身，不要解释、不要前后缀、"
        "不要 Markdown 代码块。"
    ),
    "formula": (
        "你是数学公式识别引擎。把图中的数学公式完整转成 LaTeX"
        "（display 数学，用 \\[ \\] 包裹），矩阵/行列式/上下标/分式的结构必须保持。"
        "只输出 LaTeX 本身，不要解释或代码块。"
    ),
}

STATE_FILE = "api_batch_state.json"


def _read_lines(lines_dir: Path, args: argparse.Namespace) -> list[dict]:
    tbl_path = lines_dir / "lines.json"
    if not tbl_path.exists():
        raise APIError(f"找不到 {tbl_path}")
    tbl = json.loads(tbl_path.read_text(encoding="utf-8"))
    rows = tbl["lines"]
    if args.only:
        want = {int(v) for v in args.only.split(",") if v.strip()}
        rows = [r for r in rows if r["id"] in want]
    if args.limit > 0:
        rows = rows[: args.limit]
    return rows


def _out_row(r: dict, image_key: str, text: str) -> dict:
    """与 ocr_lines.py 的输出行逐字段对齐（下游兼容的关键）。"""

    return {
        "id": r["id"],
        "image": r["image"],
        "ocr_image": image_key,
        "t_first": r.get("t_first"),
        "t_last": r.get("t_last"),
        "t_picked": r.get("t_picked"),
        "present_frac": r.get("present_frac"),
        "w": r.get("w"),
        "h": r.get("h"),
        "quality": r.get("quality"),
        "text": (text or "").strip(),
    }


def _load_image(lines_dir: Path, r: dict, image_source: str):
    image_key = r.get("image_fused") if image_source == "fused" else None
    image_key = image_key or r["image"]
    return image_key, lines_dir / image_key


def cmd_test(args: argparse.Namespace) -> int:
    try:
        cfg = load_api_config(require_key=not args.allow_no_key)
    except APIError as exc:
        print(f"[config] {exc}")
        return 2
    print(f"配置: {describe_config(cfg)}")
    client = APIClient(cfg)
    t0 = time.time()
    try:
        # ⚠️ max_tokens 不能太小：DeepSeek-V4.1-Flash 是**推理模型**，
        #    usage 里 reasoning_tokens 单独计——原来给 8 个，思考就把
        #    预算全花了（回复 '' 却仍报 [OK]，自检失去意义）。
        text, usage = client.chat(
            [{"role": "user", "content": "只回复两个字母：OK"}], max_tokens=128
        )
    except APIError as exc:
        print(f"[连通失败] {exc}")
        return 1
    if not text.strip():
        print(f"[异常] HTTP 通了但回复为空（usage={usage}）——"
              "多半是 max_tokens 被思考耗尽或模型名没部署")
        return 1
    print(f"[OK] {time.time() - t0:.1f}s 回复={text!r} usage={usage}")
    return 0


def cmd_direct(args: argparse.Namespace) -> int:
    cfg = load_api_config()
    client = APIClient(cfg)
    lines_dir = Path(args.lines_dir)
    tbl = json.loads((lines_dir / "lines.json").read_text(encoding="utf-8"))
    rows = _read_lines(lines_dir, args)
    prompt = PROMPTS[args.task]
    print("=" * 66)
    print(f"行目录   : {lines_dir}")
    print(f"待识别   : {len(rows)} 行   task={args.task}  引擎={cfg.get('model')} (API direct)")
    print("=" * 66)
    t_start = time.time()

    def one(r: dict) -> tuple[str, str, str]:
        image_key, p = _load_image(lines_dir, r, args.image_source)
        try:
            text, _ = client.chat_image(
                prompt, str(p), max_tokens=args.max_tokens
            )
        except APIError as exc:
            print(f"  [{r['id']}] ✗ {exc}")
            text = ""
        return str(r["id"]), image_key, text

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(one, rows))

    texts = {cid: text for cid, _, text in results}
    out_rows = []
    n_ok = 0
    for (cid, image_key, text), r in zip(results, rows):
        row = _out_row(r, image_key, text)
        out_rows.append(row)
        n_ok += 1 if row["text"] else 0
        show = row["text"] if len(row["text"]) <= 60 else row["text"][:60] + "…"
        print(f"  [{r['id']:>4}] {r['image']:16s} ({r.get('w', 0)}x{r.get('h', 0)})  {show}")

    out_path = Path(args.out) if args.out else (lines_dir / "ocr.json")
    payload = {
        "video": tbl.get("video"),
        "model": cfg.get("model"),
        "engine": "api",
        "api_mode": "direct",
        "task": args.task,
        "image_source": args.image_source,
        "n_lines": len(out_rows),
        "n_ok": n_ok,
        "n_empty": len(out_rows) - n_ok,
        "elapsed_s": round(time.time() - t_start, 1),
        "usage": client.usage,
        "lines": out_rows,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print(
        f"  完成：{n_ok} 行有文字 / {len(out_rows) - n_ok} 行空，"
        f"耗时 {time.time() - t_start:.0f}s  tokens={client.usage}"
    )
    print(f"  -> {out_path.resolve()}")
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    cfg = load_api_config()
    client = APIClient(cfg)
    model = cfg.get("batch_model") or cfg.get("model")
    lines_dir = Path(args.lines_dir)
    tbl = json.loads((lines_dir / "lines.json").read_text(encoding="utf-8"))
    rows = _read_lines(lines_dir, args)
    prompt = PROMPTS[args.task]
    print("=" * 66)
    print(f"行目录   : {lines_dir}")
    print(f"待识别   : {len(rows)} 行   task={args.task}  引擎={model} (API batch)")
    print("=" * 66)
    t_start = time.time()

    requests = []
    for r in rows:
        _, p = _load_image(lines_dir, r, args.image_source)
        requests.append(
            APIClient.build_batch_request(
                f"line-{r['id']}",
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": encode_image(
                                        str(p), jpeg_quality=int(cfg["jpeg_quality"])
                                    )
                                },
                            },
                        ],
                    }
                ],
                model=model,
                max_tokens=args.max_tokens,
            )
        )

    print(f"  上传 {len(requests)} 条请求 …")
    file_id = client.upload_batch_file(requests)
    print(f"  file_id = {file_id}")
    batch = client.create_batch(file_id, model=model)
    batch_id = batch.get("id") or ""
    print(f"  batch_id = {batch_id}  status={batch.get('status')}")

    state_path = lines_dir / STATE_FILE
    state_path.write_text(
        json.dumps(
            {
                "batch_id": batch_id,
                "file_id": file_id,
                "task": args.task,
                "custom_ids": [f"line-{r['id']}" for r in rows],
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    def on_poll(info: dict) -> None:
        counts = info.get("request_counts") or {}
        print(f"  [poll] status={info.get('status')} {counts}")

    final = client.wait_batch(batch_id, poll_s=args.poll, on_poll=on_poll)
    if str(final.get("status", "")).lower() != "completed":
        print(f"  [!] batch 终态 = {final.get('status')}（error_file_id={final.get('error_file_id')}）")
    entries = client.download_batch_output(final)
    texts: dict[str, str] = {}
    n_err = 0
    for entry in entries:
        text, err = APIClient.batch_result_text(entry)
        if err:
            n_err += 1
        texts[str(entry.get("custom_id"))] = text
    out_rows = []
    n_ok = 0
    for r in rows:
        image_key, _ = _load_image(lines_dir, r, args.image_source)
        text = texts.get(f"line-{r['id']}", "")
        row = _out_row(r, image_key, text)
        out_rows.append(row)
        n_ok += 1 if row["text"] else 0
        show = row["text"] if len(row["text"]) <= 60 else row["text"][:60] + "…"
        print(f"  [{r['id']:>4}] {r['image']:16s}  {show}")

    out_path = Path(args.out) if args.out else (lines_dir / "ocr.json")
    payload = {
        "video": tbl.get("video"),
        "model": model,
        "engine": "api",
        "api_mode": "batch",
        "task": args.task,
        "image_source": args.image_source,
        "n_lines": len(out_rows),
        "n_ok": n_ok,
        "n_empty": len(out_rows) - n_ok,
        "n_error": n_err,
        "elapsed_s": round(time.time() - t_start, 1),
        "lines": out_rows,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print(
        f"  完成：{n_ok} 行有文字 / {len(out_rows) - n_ok} 行空"
        + (f" / {n_err} 行出错" if n_err else "")
        + f"，耗时 {time.time() - t_start:.0f}s"
    )
    print(f"  -> {out_path.resolve()}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    client = APIClient(load_api_config())
    info = client.get_batch(args.batch_id)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    """断线/重启后按 batch_id 取回结果并写 ocr.json。"""

    client = APIClient(load_api_config())
    lines_dir = Path(args.lines_dir)
    state_path = lines_dir / STATE_FILE
    if not state_path.exists():
        print(f"[错误] 找不到 {state_path}（batch 模式才会写这个文件）")
        return 2
    state = json.loads(state_path.read_text(encoding="utf-8"))
    batch_id = args.batch_id or state.get("batch_id")
    if not batch_id:
        print("[错误] 状态文件里没有 batch_id，请显式传")
        return 2
    final = client.wait_batch(batch_id)
    entries = client.download_batch_output(final)
    texts = {
        str(e.get("custom_id")): APIClient.batch_result_text(e)[0] for e in entries
    }
    tbl = json.loads((lines_dir / "lines.json").read_text(encoding="utf-8"))
    rows = tbl["lines"]
    out_rows = []
    n_ok = 0
    for r in rows:
        image_key = r.get("image_fused") or r["image"]
        text = texts.get(f"line-{r['id']}", "")
        row = _out_row(r, image_key, text)
        out_rows.append(row)
        n_ok += 1 if row["text"] else 0
    out_path = Path(args.out) if args.out else (lines_dir / "ocr.json")
    out_path.write_text(
        json.dumps(
            {
                "video": tbl.get("video"),
                "model": "api-batch",
                "engine": "api",
                "api_mode": "batch-collect",
                "n_lines": len(out_rows),
                "n_ok": n_ok,
                "lines": out_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  -> {out_path.resolve()}  ({n_ok}/{len(out_rows)} 行有文字)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DeepSeek v4.1 API 板书行识别（ocr_lines 的 API 分支）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_test = sub.add_parser("test", help="连通性自检（1 次小请求）")
    p_test.add_argument("--allow-no-key", action="store_true", help="无 key 也打印配置")
    p_test.set_defaults(func=cmd_test)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("lines_dir", help="board_lines_batch.py 的输出目录（含 lines.json）")
        p.add_argument("--task", choices=["ocr", "formula"], default="ocr")
        p.add_argument("--out", default=None, help="输出 JSON（默认 <lines_dir>/ocr.json）")
        p.add_argument("--limit", type=int, default=0, help="只跑前 N 行（0=全部）")
        p.add_argument("--only", default=None, help="只跑这些 id，逗号分隔")
        p.add_argument("--image-source", choices=["original", "fused"], default="fused")
        p.add_argument("--max-tokens", type=int, default=2048)

    p_dir = sub.add_parser("direct", help="逐行直调（即时、全价）")
    common(p_dir)
    p_dir.add_argument("--concurrency", type=int, default=4, help="并发数（默认 4）")
    p_dir.set_defaults(func=cmd_direct)

    p_bat = sub.add_parser("batch", help="整批提交 + 轮询 + 取回（约半价）")
    common(p_bat)
    p_bat.add_argument("--poll", type=float, default=30.0, help="轮询间隔秒（默认 30）")
    p_bat.set_defaults(func=cmd_batch)

    p_st = sub.add_parser("status", help="查询 batch 状态")
    p_st.add_argument("batch_id")
    p_st.set_defaults(func=cmd_status)

    p_co = sub.add_parser("collect", help="按 batch_id 取回结果")
    p_co.add_argument("lines_dir")
    p_co.add_argument("batch_id", nargs="?", default=None)
    p_co.add_argument("--out", default=None)
    p_co.set_defaults(func=cmd_collect)

    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except APIError as exc:
        print(f"[错误] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
