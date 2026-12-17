#!/usr/bin/env python3
"""dsh_writer.py —— 生产级第⑥步原生 DSH Agent 讲义生成器。

特性：
1. 固定 DSH 默认参数（contextWindow=131072, maxTokens=32768, thresholdRatio=0.80,
   headroomTokens=8192, retainRatio=0.20, compactionRetries=1, timeout=1800s）。
2. 自动构造隔离工作区 `<workdir>/dsh_work/`（source 只读、template 复用生产导言区）。
3. 支持同一会话自动断点续写（持久化 `session_state.json`，遇到 max-tokens 或中途中断
   自动用 `--session-id` 续跑同一会话，跨进程重启亦可自动衔接）。
4. 完成后重写图片相对路径（`../source/pictures/` → `pictures/`）并原子落盘 `<workdir>/notes.tex`，
   同时从 `session.v4.jsonl.zstd` 提取完整 Token 与压缩遥测写入 `dsh_telemetry.json`。
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "steps/06_json_to_tex"))
import json_to_tex as J2T  # noqa: E402
from tex_preamble import render_preamble  # noqa: E402

DEFAULT_TIMEOUT_S = 1800
DEFAULT_MAX_RESUMES = 3

INITIAL_TASK = (
    "请遵循当前目录中的 AGENTS.md 指令，阅读 source/ 中的完整课堂材料，"
    "在 workspace/ 中维护大纲、数学约定与分节进度，必要时调用 Python/SymPy 验算关键公式或用 read_image 核实板书原图，"
    "确保嵌入 source/fuse.json 中的全部有效课堂插图，最终组装完整的 output/notes.tex 并调用本地 tectonic 编译验证 output/notes.pdf 生成成功。"
)

RESUME_TASK = (
    "请从当前断点继续完成剩余讲义生成任务：先检查 workspace/outline.md、workspace/progress.json 与 workspace/sections/，"
    "不要重复生成已完成章节，每次写 1~2 节到 workspace/sections/，确保嵌入 source/fuse.json 中的全部有效课堂插图，"
    "全部完成后组装完整的 output/notes.tex 并用 tectonic 编译为 output/notes.pdf。"
)


def _set_readonly_tree(path: pathlib.Path) -> None:
    for root, _, files in os.walk(path):
        for f in files:
            try:
                (pathlib.Path(root) / f).chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            except OSError:
                pass


def _is_l2t_gateway_url(url: str) -> bool:
    """判断是否为需要私有 X-L2T-Session 签名头且禁思考的共享学生网关。"""
    u = (url or "").strip().lower()
    if not u:
        return False
    gw = os.environ.get("L2T_GATEWAY_URL", "").strip().lower().rstrip("/")
    if gw and u.startswith(gw):
        return True
    return "/api/model/v1" in u


def _resolve_api_config(api_arg: str, model_arg: str) -> tuple[str, str, str]:
    """按优先级解析 (base_url, model, api_key)，自动避开不支持 DSH 的私有签名网关，绝不打印凭据。"""
    env_url = (
        ("" if api_arg in ("", "shared") else api_arg)
        or os.environ.get("TIER2_API", "").strip()
        or os.environ.get("DEEPSEEK_BASE_URL", "").strip()
    )
    env_model = (
        model_arg
        or os.environ.get("TIER2_MODEL", "").strip()
        or os.environ.get("DEEPSEEK_MODEL", "").strip()
    )
    env_key = (
        os.environ.get("TIER2_API_KEY", "").strip()
        or os.environ.get("DEEPSEEK_API_KEY", "").strip()
    )

    # 若环境变量指向需要私有 X-L2T-Session 头的学生网关，DSH 无法携带私有头且网关禁思考，
    # 自动忽略网关 URL/token，回退到本机直连配置（client/config.json 或 api_config.json）。
    if _is_l2t_gateway_url(env_url):
        base_url, model, api_key = "", "", ""
    else:
        base_url, model, api_key = env_url, env_model, env_key

    for cfg_path in (ROOT / "client/config.json", ROOT / "steps/03_ocr/api_config.json"):
        if base_url and model and api_key:
            break
        if not cfg_path.is_file():
            continue
        try:
            doc = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        llm = doc.get("llm") if isinstance(doc.get("llm"), dict) else doc
        if isinstance(llm, dict):
            c_url = str(llm.get("base_url") or llm.get("api") or "").strip()
            c_model = str(llm.get("model") or "").strip()
            c_key = str(llm.get("api_key") or "").strip()
            if _is_l2t_gateway_url(c_url):
                continue
            base_url = base_url or c_url
            # 防止传入旧展示名 DeepSeek-V4.1-Flash 覆盖配置文件中的精确模型 ID
            if not model or (c_model and model.lower() == "deepseek-v4.1-flash" and c_model.lower().startswith("deepseek-v4.1-flash")):
                model = c_model or model
            api_key = api_key or c_key

    return base_url, model, api_key


def prepare_dsh_workspace(lecture_dir: pathlib.Path, dsh_work: pathlib.Path) -> pathlib.Path:
    """幂等构造隔离工作目录；若已存在有效 session_state 则保留 workspace/ 以支持断点续写。"""
    if not (lecture_dir / "fuse.json").is_file():
        raise FileNotFoundError(f"找不到互证成品：{lecture_dir / 'fuse.json'}")

    src_out = dsh_work / "source"
    tpl_out = dsh_work / "template"
    ws_out = dsh_work / "workspace"
    out_dir = dsh_work / "output"
    dsh_home = dsh_work / ".dsh_home"
    for d in (src_out, tpl_out, ws_out / "sections", out_dir, dsh_home):
        d.mkdir(parents=True, exist_ok=True)

    # 同步只读课堂材料（仅当 source/fuse.json 不存在时拷贝，避免重复拷贝和权限冲突）
    if not (src_out / "fuse.json").is_file():
        for name in ("fuse.json", "asr.json", "ocr.json", "boards.json", "pictures.json"):
            p = lecture_dir / name
            if p.is_file():
                shutil.copy2(p, src_out / name)
        for dname in ("pictures", "boards", "board_ocr"):
            dp = lecture_dir / dname
            if dp.is_dir() and not (src_out / dname).exists():
                shutil.copytree(dp, src_out / dname)
        _set_readonly_tree(src_out)

    # 始终更新模板与 AGENTS.md（含联动阅读时间戳宏 TS_MACROS）
    preamble = render_preamble(
        title=lecture_dir.name,
        author="",
        provenance="Lecture2Tex DSH Agent",
        ts_macros=J2T.TS_MACROS,
        extra_lines=(r"\graphicspath{{../source/pictures/}{../source/}}",),
    )
    (tpl_out / "preamble.tex").write_text(preamble, encoding="utf-8")
    shutil.copy2(HERE / "AGENTS.md", dsh_work / "AGENTS.md")
    return dsh_work


def _load_speech_rows(lecture_dir: pathlib.Path) -> list[dict[str, Any]]:
    """从 fuse.json（或 asr.json）加载按时间排序的语音句子列表，供联动阅读时间戳对齐。"""
    rows: list[dict[str, Any]] = []
    fuse_p = lecture_dir / "fuse.json"
    if fuse_p.is_file():
        try:
            doc = json.loads(fuse_p.read_text(encoding="utf-8"))
            for sec in doc.get("sections") or []:
                for b in sec.get("blocks") or []:
                    if b.get("kind") != "speech":
                        continue
                    txt = str(b.get("text") or "").strip()
                    t0 = b.get("t")
                    if t0 is None and isinstance(b.get("t_span"), list) and b["t_span"]:
                        t0 = b["t_span"][0]
                    if txt and isinstance(t0, (int, float)):
                        rows.append({"start": float(t0), "text": txt})
        except Exception:
            pass
    if not rows and (lecture_dir / "asr.json").is_file():
        try:
            asr = json.loads((lecture_dir / "asr.json").read_text(encoding="utf-8"))
            for s in asr.get("segments") or asr.get("units") or []:
                txt = str(s.get("text") or "").strip()
                t0 = s.get("start", s.get("t0"))
                if txt and isinstance(t0, (int, float)):
                    rows.append({"start": float(t0), "text": txt})
        except Exception:
            pass
    rows.sort(key=lambda r: r["start"])
    return rows


def inject_linked_timestamps(tex: str, lecture_dir: pathlib.Path, *, mark_mode: str = "copy") -> tuple[str, int]:
    """为 DSH 生成的完整 TeX 注入联动阅读时间戳宏（TS_MACROS）与句级 \\tsmarkcopy/\\tsmark。"""
    if not tex:
        return tex, 0
    m_beg = re.search(r"\\begin\{document\}", tex)
    m_end = re.search(r"\\end\{document\}", tex)
    if not m_beg or not m_end or m_end.start() <= m_beg.end():
        return tex, 0

    preamble = tex[:m_beg.start()]
    body = tex[m_beg.end():m_end.start()]
    tail = tex[m_end.start():]

    # 1. 确保导言区定义了 \tsmarkcopy / \tsmark 宏（避免 DSH 自写导言区遗漏）
    if r"\tsmarkcopy" not in preamble and r"\tsmark" not in preamble:
        preamble = preamble.rstrip() + "\n" + J2T.TS_MACROS + "\n"

    # 2. 若正文已有时间戳标记则不重复注入
    existing = len(re.findall(r"\\tsmark(?:copy)?\{", body))
    if existing > 0:
        return preamble + m_beg.group(0) + body + tail, existing

    speech_rows = _load_speech_rows(lecture_dir)
    if not speech_rows:
        return preamble + m_beg.group(0) + body + tail, 0

    def _fmt_clock(sec: float) -> str:
        s = max(0, int(round(sec)))
        h, rem = divmod(s, 3600)
        m, ss = divmod(rem, 60)
        return f"{h}:{m:02d}:{ss:02d}" if h else f"{m:02d}:{ss:02d}"

    marked_body = J2T.add_sentence_marks(
        body,
        {"label": "dsh", "speech": speech_rows},
        clock=_fmt_clock,
        mode=mark_mode,
    )
    injected = len(re.findall(r"\\tsmark(?:copy)?\{", marked_body))
    return preamble + m_beg.group(0) + marked_body + tail, injected


def rewrite_tex_for_lecture_dir(tex: str) -> str:
    """将 dsh_work/output/notes.tex 中的 ../source/ 相对路径重写为讲次根目录相对路径。"""
    out = re.sub(
        r"\\graphicspath\{\{\.\./source/pictures/\}\{\.\./source/\}\}",
        r"\\graphicspath{{pictures/}{./}}",
        tex,
    )
    out = out.replace("../source/pictures/", "pictures/").replace("../source/", "")
    return out


def extract_session_id_and_reason(events_path: pathlib.Path) -> tuple[str | None, str | None]:
    """从 DSH --json 输出的 NDJSON 中提取 session_id 与最终退出 reason.kind。"""
    sid: str | None = None
    reason_kind: str | None = None
    if not events_path.is_file():
        return sid, reason_kind
    for ln in events_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        if ev.get("sessionId"):
            sid = str(ev["sessionId"])
        if ev.get("type") in ("final", "status") and isinstance(ev.get("reason"), dict):
            reason_kind = str(ev["reason"].get("kind") or "")
    return sid, reason_kind


def parse_zstd_telemetry(dsh_home: pathlib.Path) -> dict[str, Any]:
    """从 DSH 持久化 session.v4.jsonl.zstd 提取精确调用次数、Token、压缩次数与费用。"""
    tele: dict[str, Any] = {
        "llm_calls": 0,
        "tool_calls": 0,
        "tool_by_name": {},
        "compaction_count": 0,
        "max_context_tokens": 0,
        "input_uncached_tokens": 0,
        "cache_read_tokens": 0,
        "output_tokens": 0,
        "estimated_cost_cny": 0.0,
    }
    zfiles = sorted((dsh_home / "sessions").rglob("session.v4.jsonl.zstd")) if (dsh_home / "sessions").is_dir() else []
    if not zfiles or not shutil.which("zstd"):
        return tele
    try:
        raw = subprocess.check_output(["zstd", "-dc", str(zfiles[-1])], text=True, errors="ignore")
    except Exception:
        return tele

    for ln in raw.splitlines():
        if not ln.strip().startswith("{"):
            continue
        try:
            ev = json.loads(ln)
        except json.JSONDecodeError:
            continue
        tp = str(ev.get("type") or "")
        if tp == "assistant/message":
            tele["llm_calls"] += 1
            data = ev.get("data") or {}
            u = data.get("usage") or (data.get("message") or {}).get("usage") or {}
            i_t = int(u.get("inputTokens") or 0)
            c_t = int(u.get("cacheReadTokens") or 0)
            o_t = int(u.get("outputTokens") or 0)
            tele["input_uncached_tokens"] += i_t
            tele["cache_read_tokens"] += c_t
            tele["output_tokens"] += o_t
            tele["max_context_tokens"] = max(tele["max_context_tokens"], i_t + c_t)
            for blk in ((data.get("message") or {}).get("content") or []):
                if isinstance(blk, dict) and blk.get("type") == "tool-call":
                    tele["tool_calls"] += 1
                    tn = str(blk.get("name") or "unknown")
                    tele["tool_by_name"][tn] = tele["tool_by_name"].get(tn, 0) + 1
        elif tp == "compaction/start":
            tele["compaction_count"] += 1

    tele["estimated_cost_cny"] = round(
        (tele["input_uncached_tokens"] * 1.0 + tele["cache_read_tokens"] * 0.1 + tele["output_tokens"] * 4.0) / 1e6,
        5,
    )
    return tele


def build_dsh_command(
    dsh_bin: str,
    patch_file: pathlib.Path,
    task_text: str,
    *,
    session_id: str = "",
) -> list[str]:
    cmd = [
        dsh_bin,
        "--profile", "headless",
        "--patch", str(patch_file),
        "--json",
        "--permission-mode", "workspace-write",
        "--approval-policy", "never",
    ]
    if session_id:
        cmd += ["--session-id", session_id]
    cmd.append(task_text)
    return cmd


def _find_dsh_bin() -> str | None:
    if os.name == "nt":
        for name in ("dsh.cmd", "dsh.exe", "dsh"):
            found = shutil.which(name)
            if found:
                return found
        return None
    return shutil.which("dsh")


def _subproc_kwargs() -> dict[str, Any]:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def _apply_node_tls_env(env: dict[str, str]) -> None:
    """为 Node.js (DSH) 透传自定义 CA 证书并启用系统根证书库，避免自签名/代理证书报错。"""
    if not env.get("NODE_EXTRA_CA_CERTS"):
        for cand in (
            env.get("SSL_CERT_FILE", "").strip(),
            env.get("REQUESTS_CA_BUNDLE", "").strip(),
            str(ROOT / "client/app/l2t-edge.pem"),
        ):
            if cand and pathlib.Path(cand).is_file():
                env["NODE_EXTRA_CA_CERTS"] = cand
                break
    node_opts = env.get("NODE_OPTIONS", "").strip()
    if "--use-system-ca" not in node_opts.split():
        env["NODE_OPTIONS"] = f"{node_opts} --use-system-ca".strip()


def run_dsh_writer(
    lecture_dir: pathlib.Path,
    out_tex: pathlib.Path,
    *,
    pdf_dir: pathlib.Path | None = None,
    api_arg: str = "",
    model_arg: str = "",
    mark_mode: str = "copy",
    timeout_s: int = DEFAULT_TIMEOUT_S,
    max_resumes: int = DEFAULT_MAX_RESUMES,
    dry_run: bool = False,
) -> int:
    dsh_bin = _find_dsh_bin()
    if not dsh_bin:
        print("❌ 未找到 dsh 可执行文件，请确认已安装 @deepseek-ai/dsh 并加入 PATH", file=sys.stderr)
        return 2

    dsh_work = prepare_dsh_workspace(lecture_dir, lecture_dir / "dsh_work")
    dsh_home = dsh_work / ".dsh_home"
    patch_file = HERE / "dsh_patch.yml"
    state_path = dsh_work / "session_state.json"

    env = os.environ.copy()
    env["DSH_HOME"] = str(dsh_home)
    extra_bins = [str(ROOT / "tools" / "bin"), str(pathlib.Path.home() / "bin")]
    old_path = env.get("PATH", "")
    env["PATH"] = os.pathsep.join([p for p in extra_bins if pathlib.Path(p).is_dir()] + ([old_path] if old_path else []))
    _apply_node_tls_env(env)

    if dry_run:
        chk = subprocess.run(
            [dsh_bin, "--profile", "headless", "--patch", str(patch_file), "--dump-config"],
            capture_output=True, text=True, cwd=str(dsh_work), env=env, **_subproc_kwargs(),
        )
        print(f"[DRY-RUN] dsh_work={dsh_work} dump_config_rc={chk.returncode}", flush=True)
        return chk.returncode

    base_url, model, api_key = _resolve_api_config(api_arg, model_arg)
    if not api_key:
        print("❌ 未找到可用的 TIER2_API_KEY / client/config.json 凭据", file=sys.stderr)
        return 2
    env["TIER2_API_KEY"] = api_key
    if base_url:
        env["LECTURE_DSH_BASE_URL"] = base_url
    if model:
        env["LECTURE_DSH_MODEL"] = model

    # 读取已有会话状态，支持跨进程自动断点续写同一会话
    session_id = ""
    if state_path.is_file():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
            if st.get("session_id") and st.get("status") != "completed":
                session_id = str(st["session_id"])
                print(f"  ♻️ 检测到未完成 DSH 会话，自动断点续写：{session_id}", flush=True)
        except Exception:
            pass

    t_start = time.monotonic()
    last_rc = 1
    attempts = 0
    max_attempts = 1 + max(0, max_resumes)

    while attempts < max_attempts:
        attempts += 1
        remaining = max(60, int(timeout_s - (time.monotonic() - t_start)))
        task_text = RESUME_TASK if session_id else INITIAL_TASK
        cmd = build_dsh_command(dsh_bin, patch_file, task_text, session_id=session_id)
        ev_file = dsh_work / f"dsh_events_attempt{attempts}.ndjson"
        err_file = dsh_work / f"dsh_stderr_attempt{attempts}.log"

        print(f"  🚀 DSH Agent 第 {attempts}/{max_attempts} 轮执行（timeout={remaining}s, resume={'YES' if session_id else 'NO'}）…", flush=True)
        try:
            with ev_file.open("w", encoding="utf-8") as fout, err_file.open("w", encoding="utf-8") as ferr:
                proc = subprocess.run(
                    cmd, stdout=fout, stderr=ferr, cwd=str(dsh_work), env=env, timeout=remaining, **_subproc_kwargs(),
                )
            last_rc = proc.returncode
        except subprocess.TimeoutExpired:
            last_rc = 124
            print(f"  ⚠️ DSH Agent 第 {attempts} 轮达到超时上限（{remaining}s）", file=sys.stderr, flush=True)

        new_sid, reason_kind = extract_session_id_and_reason(ev_file)
        if new_sid:
            session_id = new_sid

        state_doc = {
            "session_id": session_id,
            "attempts": attempts,
            "last_rc": last_rc,
            "last_reason": reason_kind,
            "status": "in_progress",
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        state_path.write_text(json.dumps(state_doc, ensure_ascii=False, indent=2), encoding="utf-8")

        out_cand = dsh_work / "output/notes.tex"
        if last_rc == 0 and out_cand.is_file() and out_cand.stat().st_size > 200:
            break
        if time.monotonic() - t_start >= timeout_s:
            print("  ⚠️ 已达到整讲总超时上限，停止续写", file=sys.stderr, flush=True)
            break
        if last_rc != 0 and err_file.is_file():
            err_preview = err_file.read_text(encoding="utf-8", errors="ignore").strip()
            if err_preview:
                print(f"  ⚠️ DSH stderr：{err_preview[:240]}", file=sys.stderr, flush=True)
            if any(tok in err_preview for tok in ("dsh: AUTH:", "dsh: INVALID_REQUEST:")):
                print("  ❌ 检测到鉴权或参数错误，停止无意义续写", file=sys.stderr, flush=True)
                break
        if not session_id:
            print("  ⚠️ 未获取到可恢复的 session_id，无法断点续写", file=sys.stderr, flush=True)
            break
        print(f"  🔄 触发同一会话自动断点续写（reason={reason_kind or 'exit_' + str(last_rc)}, session={session_id}）…", flush=True)

    elapsed = round(time.monotonic() - t_start, 1)
    tele = parse_zstd_telemetry(dsh_home)
    tele.update({
        "session_id": session_id,
        "attempts": attempts,
        "exit_code": last_rc,
        "elapsed_s": elapsed,
    })

    out_cand = dsh_work / "output/notes.tex"
    if not out_cand.is_file() or out_cand.stat().st_size <= 200:
        (dsh_work / "dsh_telemetry.json").write_text(json.dumps(tele, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"❌ DSH 未能产出有效的 output/notes.tex（attempts={attempts}, rc={last_rc}）", file=sys.stderr)
        return 1

    # 原子写入目标 notes.tex（自动重写 ../source/ 相对路径 + 注入联动阅读时间戳）
    rewritten = rewrite_tex_for_lecture_dir(out_cand.read_text(encoding="utf-8"))
    rewritten, ts_count = inject_linked_timestamps(rewritten, lecture_dir, mark_mode=mark_mode)
    tele["linked_timestamps"] = ts_count
    tmp_tex = out_tex.with_suffix(".tex.tmp")
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    tmp_tex.write_text(rewritten, encoding="utf-8")
    tmp_tex.replace(out_tex)

    # 若 DSH 已产出 PDF 且指定了 pdf_dir，保留一份备份记录
    dsh_pdf = dsh_work / "output/notes.pdf"
    tele["dsh_pdf_exists"] = dsh_pdf.is_file()
    if pdf_dir and dsh_pdf.is_file():
        pdf_dir.mkdir(parents=True, exist_ok=True)

    state_doc = {
        "session_id": session_id,
        "attempts": attempts,
        "last_rc": 0,
        "status": "completed",
        "elapsed_s": elapsed,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    state_path.write_text(json.dumps(state_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (dsh_work / "dsh_telemetry.json").write_text(json.dumps(tele, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"  ✅ DSH 写稿完成：{out_tex}（{len(rewritten)} 字，时间戳 {ts_count} 处，{elapsed}s，calls={tele['llm_calls']}，"
        f"compacts={tele['compaction_count']}，est_cost=¥{tele['estimated_cost_cny']:.4f}）",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Lecture2Tex 第⑥步原生 DSH Agent 讲义生成器")
    ap.add_argument("workdir", help="讲次目录（含 fuse.json）")
    ap.add_argument("--out", default="", help="输出 notes.tex 路径（默认 <workdir>/notes.tex）")
    ap.add_argument("--pdf-dir", default="", help="PDF 输出目录（默认 <workdir>/build）")
    ap.add_argument("--api", default="", help="OpenAI 兼容 API base_url（或 shared）")
    ap.add_argument("--model", default="", help="模型 ID")
    ap.add_argument("--mark-mode", default="copy", choices=("copy", "link"), help="句级联动时间戳模式")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S, help="单讲最长运行时间（秒，默认 1800）")
    ap.add_argument("--max-resumes", type=int, default=DEFAULT_MAX_RESUMES, help="同一会话自动断点续写最大次数")
    ap.add_argument("--dry-run", action="store_true", help="仅校验工作目录与 DSH 补丁配置，不发起模型调用")
    args = ap.parse_args()

    wd = pathlib.Path(args.workdir).resolve()
    out_tex = pathlib.Path(args.out).resolve() if args.out else (wd / "notes.tex")
    pdf_dir = pathlib.Path(args.pdf_dir).resolve() if args.pdf_dir else (wd / "build")
    return run_dsh_writer(
        wd,
        out_tex,
        pdf_dir=pdf_dir,
        api_arg=args.api,
        model_arg=args.model,
        mark_mode=args.mark_mode,
        timeout_s=args.timeout,
        max_resumes=args.max_resumes,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())
