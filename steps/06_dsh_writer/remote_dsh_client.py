#!/usr/bin/env python3
"""remote_dsh_client.py —— 将第⑥步 DSH 讲义生成提交到云端 DSH 计算节点。

流程：
1. 将 `<workdir>` 最小必要输入（fuse.json / asr.json / ocr.json / boards.json / pictures.json
   + pictures/ + boards/ + board_ocr/，绝不打包 .mp4 视频）打成 zip。
2. 通过托管网关（`https://10.129.246.27/api/dsh/jobs`，自动携带 `X-L2T-Session` 与 `l2t-edge.pem`）
   或直连 `DSH_REMOTE_URL` 提交异步任务。
3. 轮询 `/jobs/<job_id>` 直到完成并实时输出进度。
4. 下载结果 zip，原子写入 `<workdir>/notes.tex` 与 `<workdir>/dsh_work/dsh_telemetry.json`，
   并将 Token/费用记入 `LECTURE_API_USAGE_LOG` 供客户端用量看板统计。
"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import ssl
import sys
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gateway_access  # noqa: E402

_INPUT_FILES = ("fuse.json", "asr.json", "ocr.json", "boards.json", "pictures.json")
_INPUT_DIRS = ("pictures", "boards", "board_ocr")
_SKIP_SUFFIXES = (".mp4", ".mkv", ".mov", ".wav", ".mp3", ".m4a", ".pdf", ".tmp")


def pack_lecture_inputs(lecture_dir: Path) -> bytes:
    """打包第⑥步 DSH 所需的最小输入文件，跳过音视频与中间缓存。"""
    if not (lecture_dir / "fuse.json").is_file():
        raise FileNotFoundError(f"找不到互证成品：{lecture_dir / 'fuse.json'}")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        if (lecture_dir/"chapter_request.json").is_file():
            zf.write(lecture_dir/"chapter_request.json", "chapter_request.json")
        for name in _INPUT_FILES:
            p = lecture_dir / name
            if p.is_file():
                zf.write(p, name)
        references = "\n".join((lecture_dir / n).read_text("utf8").replace("\\\\", "/")
                               for n in _INPUT_FILES if (lecture_dir / n).is_file())
        if (lecture_dir/"chapter_request.json").is_file():
            references += (lecture_dir/"chapter_request.json").read_text("utf8")
        for dname in _INPUT_DIRS:
            dp = lecture_dir / dname
            if not dp.is_dir():
                continue
            for fp in sorted(dp.rglob("*")):
                if not fp.is_file():
                    continue
                if fp.suffix.lower() in _SKIP_SUFFIXES:
                    continue
                rel = fp.relative_to(lecture_dir).as_posix()
                if rel not in references and fp.name not in references:
                    continue
                zf.write(fp, rel)
    return buf.getvalue()


def _resolve_endpoint(explicit_url: str = "") -> tuple[str, str]:
    """返回 (api_prefix, direct_worker_token)。

    - 托管模式（默认）：`https://10.129.246.27/api/dsh` + 空 token（走 `X-L2T-Session`）
    - 直连测试模式：`DSH_REMOTE_URL` + `DSH_WORKER_TOKEN`
    """
    raw = (explicit_url or os.environ.get("DSH_REMOTE_URL", "")).strip().rstrip("/")
    token = os.environ.get("DSH_WORKER_TOKEN", "").strip()
    if raw:
        return raw, token
    gw = os.environ.get("L2T_GATEWAY_URL", "").strip().rstrip("/") or "https://10.129.246.27"
    return f"{gw}/api/dsh", ""


def _http_call(
    method: str,
    url: str,
    *,
    data: bytes | None = None,
    content_type: str = "",
    worker_token: str = "",
    timeout: int = 90,
) -> tuple[int, bytes]:
    headers: dict[str, str] = {}
    if content_type:
        headers["Content-Type"] = content_type
    if data is not None:
        headers["Content-Length"] = str(len(data))
    if worker_token:
        headers["X-DSH-Worker-Token"] = worker_token

    base = gateway_access.gateway_for(url)
    if base and not worker_token:
        opener = gateway_access._opener(base)
        for attempt in range(2):
            req = urllib.request.Request(url, data=data, method=method, headers=dict(headers))
            cred = gateway_access.credentials(base, force=bool(attempt))
            if cred:
                req.add_unredirected_header("X-L2T-Session", cred)
            try:
                with opener.open(req, timeout=timeout) as resp:
                    return resp.status, resp.read()
            except urllib.error.HTTPError as exc:
                if exc.code == 401 and attempt == 0:
                    exc.close()
                    continue
                raise
        raise RuntimeError("网关鉴权重试失败")

    # 非托管网关（例如内网直连测试）
    ctx = ssl.create_default_context() if url.startswith("https://") else None
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        gateway_access.NoRedirect(),
        *([urllib.request.HTTPSHandler(context=ctx)] if ctx else []),
    )
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    with opener.open(req, timeout=timeout) as resp:
        return resp.status, resp.read()


def _record_usage_log(telemetry: dict[str, Any] | None, lecture_dir: Path) -> None:
    """将 DSH 遥测写入客户端 LECTURE_API_USAGE_LOG，补齐用量看板第⑥步统计。"""
    log_path = os.environ.get("LECTURE_API_USAGE_LOG", "").strip()
    if not log_path or not isinstance(telemetry, dict):
        return
    try:
        cached_t = int(telemetry.get("cache_read_tokens") or telemetry.get("cached_tokens") or 0)
        uncached_t = int(telemetry.get("input_uncached_tokens") or 0)
        prompt_t = int(telemetry.get("input_tokens") or telemetry.get("prompt_tokens") or (uncached_t + cached_t))
        comp_t = int(telemetry.get("output_tokens") or telemetry.get("completion_tokens") or 0)
        cost_cny = float(telemetry.get("estimated_cost_cny") or 0.0)
        entry = {
            "ts": time.time(),
            "stage": os.environ.get("LECTURE_API_STAGE") or "6/7 DSH 云端讲义生成",
            "job": os.environ.get("LECTURE_API_JOB") or lecture_dir.name,
            "model": str(telemetry.get("model") or os.environ.get("TIER2_MODEL") or "deepseek-dsh"),
            "prompt_tokens": prompt_t,
            "cached_tokens": cached_t,
            "completion_tokens": comp_t,
            "total_tokens": prompt_t + comp_t,
            "cost_cny": round(cost_cny, 6),
            "calls": int(telemetry.get("llm_calls") or 1),
            "source": "dsh_remote",
        }
        p = Path(log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def run_remote_dsh(
    lecture_dir: Path,
    out_tex: Path,
    *,
    remote_url: str = "",
    mark_mode: str = "copy",
    timeout_s: int = 1800,
    max_resumes: int = 3,
    poll_interval_s: float = 5.0,
    dry_run: bool = False,
) -> int:
    t0 = time.monotonic()
    api_prefix, worker_token = _resolve_endpoint(remote_url)
    print(f"  📦 打包第⑥步最小输入（{lecture_dir.name}）…", flush=True)
    payload = pack_lecture_inputs(lecture_dir)
    if len(payload) > 95 * 1024 * 1024:
        print("引用素材超过云端 95 MiB 限制，请改用本地写稿", file=sys.stderr)
        return 1
    mb = len(payload) / (1024 * 1024)
    print(f"  ☁️  提交至云端 DSH 计算节点（{mb:.2f} MB → {api_prefix}/jobs）…", flush=True)

    qs = urllib.parse.urlencode({
        "title": lecture_dir.name,
        "mark_mode": mark_mode,
        "timeout": str(timeout_s),
        "max_resumes": str(max_resumes),
        "dry_run": "1" if dry_run else "0",
    })
    try:
        code, raw = _http_call(
            "POST",
            f"{api_prefix}/jobs?{qs}",
            data=payload,
            content_type="application/zip",
            worker_token=worker_token,
            timeout=120,
        )
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        print(f"❌ 云端 DSH 提交失败（HTTP {exc.code}）：{detail}", file=sys.stderr, flush=True)
        return 1
    except Exception as exc:
        print(f"❌ 无法连接云端 DSH 服务：{exc}", file=sys.stderr, flush=True)
        return 1

    submit_doc = json.loads(raw.decode("utf-8"))
    job_id = submit_doc.get("job_id", "")
    if code not in (200, 202) or not job_id:
        print(f"❌ 云端 DSH 提交响应异常：{submit_doc}", file=sys.stderr, flush=True)
        return 1
    print(f"  ⏳ 云端任务已入队：job_id={job_id}", flush=True)

    # 轮询任务状态
    deadline = time.monotonic() + 3600  # 排队与生成使用独立时限
    started = False
    last_report = ""
    consecutive_errors = 0
    final_status: dict[str, Any] = {}
    while time.monotonic() < deadline:
        time.sleep(poll_interval_s)
        try:
            _, sraw = _http_call(
                "GET",
                f"{api_prefix}/jobs/{job_id}",
                worker_token=worker_token,
                timeout=30,
            )
            st = json.loads(sraw.decode("utf-8"))
            consecutive_errors = 0
        except Exception as exc:
            consecutive_errors += 1
            if consecutive_errors >= 6:
                print(f"❌ 连续多次查询云端 DSH 状态失败：{exc}", file=sys.stderr, flush=True)
                return 1
            continue

        state = st.get("status", "")
        if state == "running" and not started:
            started = True
            deadline = time.monotonic() + timeout_s + 180
        report = f"status={state}, sections={st.get('sections_done', 0)}, elapsed={st.get('elapsed_s', 0)}s"
        if report != last_report:
            print(f"  [DSH云端] {report}", flush=True)
            last_report = report

        if state == "done":
            final_status = st
            break
        if state == "failed":
            print(f"❌ 云端 DSH 生成失败：{st.get('error') or st.get('log_tail')}", file=sys.stderr, flush=True)
            return 1
    else:
        print(f"❌ 云端 DSH {'生成' if started else '排队'}超时", file=sys.stderr, flush=True)
        return 1

    # 下载结果包
    try:
        _, zraw = _http_call(
            "GET",
            f"{api_prefix}/jobs/{job_id}/result",
            worker_token=worker_token,
            timeout=120,
        )
    except Exception as exc:
        print(f"❌ 下载云端 DSH 结果失败：{exc}", file=sys.stderr, flush=True)
        return 1

    dsh_work = lecture_dir / "dsh_work"
    dsh_work.mkdir(parents=True, exist_ok=True)
    telemetry: dict[str, Any] | None = final_status.get("telemetry")

    with zipfile.ZipFile(io.BytesIO(zraw), "r") as zf:
        names = set(zf.namelist())
        if "notes.tex" in names:
            tex_bytes = zf.read("notes.tex")
            out_tex.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_tex.with_suffix(".tex.tmp")
            tmp.write_bytes(tex_bytes)
            tmp.replace(out_tex)
        elif not dry_run:
            print("❌ 云端 DSH 结果包缺少 notes.tex", file=sys.stderr, flush=True)
            return 1
        if "dsh_telemetry.json" in names:
            tele_bytes = zf.read("dsh_telemetry.json")
            (dsh_work / "dsh_telemetry.json").write_bytes(tele_bytes)
            try:
                telemetry = json.loads(tele_bytes.decode("utf-8"))
            except Exception:
                pass
        if "session_state.json" in names:
            (dsh_work / "session_state.json").write_bytes(zf.read("session_state.json"))

    _record_usage_log(telemetry, lecture_dir)

    # 通知服务端清理临时目录（失败不影响主流程）
    try:
        _http_call("DELETE", f"{api_prefix}/jobs/{job_id}", worker_token=worker_token, timeout=15)
    except Exception:
        pass

    elapsed = round(time.monotonic() - t0, 1)
    if dry_run:
        print(f"  ✅ 云端 DSH dry-run 校验通过（{elapsed}s）", flush=True)
    else:
        tele = telemetry or {}
        print(
            f"  ✅ 云端 DSH 写稿完成：{out_tex}（{elapsed}s，calls={tele.get('llm_calls', 0)}，"
            f"est_cost=¥{float(tele.get('estimated_cost_cny') or 0.0):.4f}）",
            flush=True,
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Lecture2Tex 第⑥步云端 DSH 客户端")
    ap.add_argument("workdir", help="讲次目录（含 fuse.json）")
    ap.add_argument("--out", default="", help="输出 notes.tex 路径")
    ap.add_argument("--remote-url", default="", help="显式指定云端 DSH 地址（默认走托管网关）")
    ap.add_argument("--mark-mode", default="copy", choices=("copy", "link"))
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--max-resumes", type=int, default=3)
    ap.add_argument("--poll-interval", type=float, default=5.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--video", type=Path, help="仅在本机提取有争议的语音数值对应课件帧")
    args = ap.parse_args()

    wd = Path(args.workdir).resolve()
    out_tex = Path(args.out).resolve() if args.out else (wd / "notes.tex")
    if args.video and not args.dry_run:
        from numeric_evidence import prepare
        prepare(wd, args.video)
    return run_remote_dsh(
        wd,
        out_tex,
        remote_url=args.remote_url,
        mark_mode=args.mark_mode,
        timeout_s=args.timeout,
        max_resumes=args.max_resumes,
        poll_interval_s=args.poll_interval,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())
