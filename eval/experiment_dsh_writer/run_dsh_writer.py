#!/usr/bin/env python3
"""run_dsh_writer.py —— 通过 Python subprocess 调用 DSH headless 执行讲义生成实验。

支持：
- --dry-run：仅校验工作目录、DSH 配置补丁与命令行，不发起任何付费模型调用
- --group C|D|E|F：选择实验组指令
- --session-id <id>：断点恢复已有 DSH 会话
- --json：实时解析 NDJSON 运行事件并统计模型调用、Token、压缩次数、工具调用与费用
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import prepare_workspace as PW  # noqa: E402


def parse_ndjson_telemetry(events_path: pathlib.Path) -> dict[str, Any]:
    """从 DSH --json 输出的 NDJSON 事件流提取完整运行指标。"""
    metrics: dict[str, Any] = {
        "llm_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "cache_read_tokens": 0,
        "compaction_count": 0,
        "tool_calls": 0,
        "tool_by_name": {},
        "file_reads": 0,
        "repeated_file_reads": 0,
        "session_id": None,
        "turn_end_reason": None,
        "estimated_cost_cny": 0.0,
    }
    if not events_path.is_file():
        return metrics

    seen_reads: set[str] = set()
    for ln in events_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        try:
            ev = json.loads(ln)
        except json.JSONDecodeError:
            continue
        etype = str(ev.get("type") or "")
        data = ev.get("data") or {}
        if ev.get("sessionId") and not metrics["session_id"]:
            metrics["session_id"] = ev["sessionId"]

        if etype == "assistant/message":
            metrics["llm_calls"] += 1
            usage = (data.get("message") or {}).get("usage") or data.get("usage") or {}
            metrics["input_tokens"] += int(usage.get("inputTokens") or usage.get("prompt_tokens") or 0)
            metrics["output_tokens"] += int(usage.get("outputTokens") or usage.get("completion_tokens") or 0)
            metrics["reasoning_tokens"] += int(usage.get("reasoningTokens") or usage.get("reasoning_tokens") or 0)
            metrics["cache_read_tokens"] += int(usage.get("cacheReadTokens") or 0)
        elif "compact" in etype.lower():
            metrics["compaction_count"] += 1
        elif etype in ("tool/call", "tool/start"):
            metrics["tool_calls"] += 1
            tname = str(data.get("name") or data.get("toolName") or "unknown")
            metrics["tool_by_name"][tname] = metrics["tool_by_name"].get(tname, 0) + 1
            if "read" in tname.lower():
                metrics["file_reads"] += 1
                fpath = str((data.get("arguments") or {}).get("path") or "")
                if fpath:
                    if fpath in seen_reads:
                        metrics["repeated_file_reads"] += 1
                    seen_reads.add(fpath)
        elif etype == "turn/end":
            metrics["turn_end_reason"] = data.get("reason")

    metrics["estimated_cost_cny"] = round(
        (metrics["input_tokens"] * 1.0 + (metrics["output_tokens"] + metrics["reasoning_tokens"]) * 4.0) / 1e6,
        5,
    )
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="DSH 原生 Agent 讲义生成实验入口")
    ap.add_argument("--lecture", default=str(ROOT / "data/数学分析（I）-王振富/2026-12-09"))
    ap.add_argument("--workdir", default=str(ROOT / "data/test/dsh_writer_shufen_1209_D"))
    ap.add_argument("--group", choices=("C", "D", "E", "F"), default="D")
    ap.add_argument("--session-id", default="", help="断点恢复已有 DSH Session ID")
    ap.add_argument("--timeout", type=int, default=1200, help="单讲最大超时秒数")
    ap.add_argument("--max-cost", type=float, default=1.60, help="单组硬费用上限（元），超限自动终止")
    ap.add_argument("--dry-run", action="store_true", help="仅准备目录并校验 DSH 配置，不发起付费模型调用")
    args = ap.parse_args()

    work_dir = pathlib.Path(args.workdir).resolve()
    if not args.session_id:
        PW.prepare(pathlib.Path(args.lecture).resolve(), work_dir, group=args.group)

    dsh_bin = shutil.which("dsh")
    if not dsh_bin:
        print("ERROR: dsh executable not found in PATH", file=sys.stderr)
        return 2

    dsh_home = work_dir / ".dsh_home"
    dsh_home.mkdir(parents=True, exist_ok=True)
    patch_file = HERE / "dsh_patch.yml"
    task_text = PW.C_GROUP_TASK if args.group == "C" else PW.D_GROUP_TASK

    cmd = [
        dsh_bin,
        "--profile", "headless",
        "--patch", str(patch_file),
        "--json",
        "--permission-mode", "workspace-write",
        "--approval-policy", "never",
    ]
    if args.session_id:
        cmd += ["--session-id", args.session_id]
    cmd.append(task_text)

    env = os.environ.copy()
    env["DSH_HOME"] = str(dsh_home)
    env["PATH"] = f"{pathlib.Path.home() / 'bin'}:{env.get('PATH', '')}"

    if args.dry_run:
        # 零付费验证：用 --dump-config 检查 patch YAML 合法性
        check_cmd = [dsh_bin, "--profile", "headless", "--patch", str(patch_file), "--dump-config"]
        r = subprocess.run(check_cmd, capture_output=True, text=True, cwd=str(work_dir), env=env)
        print(f"[DRY-RUN] work_dir={work_dir}")
        print(f"[DRY-RUN] dsh_bin={dsh_bin}")
        print(f"[DRY-RUN] dump-config exit={r.returncode} (stdout_lines={len(r.stdout.splitlines())})")
        if r.returncode != 0:
            print(r.stderr[-800:], file=sys.stderr)
            return r.returncode
        print("[DRY-RUN] Ready command:", " ".join(cmd[:-1]) + " <TASK_PROMPT>")
        return 0

    # 正式运行才从 client/config.json 内存加载凭据（绝不打印）
    cfg = json.loads((ROOT / "client/config.json").read_text(encoding="utf-8"))
    llm = cfg["llm"]
    env["TIER2_API_KEY"] = llm["api_key"]
    env["LECTURE_DSH_BASE_URL"] = llm["base_url"]
    env["LECTURE_DSH_MODEL"] = llm["model"]

    events_path = work_dir / "dsh_events.ndjson"
    stderr_path = work_dir / "dsh_stderr.log"
    t0 = time.monotonic()
    cost_capped = False
    running_in, running_out, running_reas = 0, 0, 0
    with events_path.open("w", encoding="utf-8") as fout, stderr_path.open("w", encoding="utf-8") as ferr:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=ferr, cwd=str(work_dir), env=env, text=True, bufsize=1
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            fout.write(line)
            fout.flush()
            s = line.strip()
            if s.startswith("{"):
                try:
                    ev = json.loads(s)
                    if ev.get("type") == "assistant/message":
                        usage = ((ev.get("data") or {}).get("message") or {}).get("usage") or (ev.get("data") or {}).get("usage") or {}
                        running_in += int(usage.get("inputTokens") or usage.get("prompt_tokens") or 0)
                        running_out += int(usage.get("outputTokens") or usage.get("completion_tokens") or 0)
                        running_reas += int(usage.get("reasoningTokens") or usage.get("reasoning_tokens") or 0)
                        cur_cost = (running_in * 1.0 + (running_out + running_reas) * 4.0) / 1e6
                        print(f"  [DSH {args.group}] step cost=¥{cur_cost:.4f} (in={running_in} out={running_out} reas={running_reas})", flush=True)
                        if cur_cost >= args.max_cost:
                            print(f"  [DSH {args.group}] HARD COST CAP ¥{args.max_cost:.2f} reached, terminating.", flush=True)
                            cost_capped = True
                            proc.terminate()
                            break
                except Exception:
                    pass
            if time.monotonic() - t0 > args.timeout:
                print(f"  [DSH {args.group}] TIMEOUT {args.timeout}s reached, terminating.", flush=True)
                proc.terminate()
                break
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    elapsed = round(time.monotonic() - t0, 1)
    tele = parse_ndjson_telemetry(events_path)
    tele["exit_code"] = proc.returncode
    tele["cost_capped"] = cost_capped
    tele["elapsed_s"] = elapsed
    tele["notes_tex_exists"] = (work_dir / "output/notes.tex").is_file()
    tele["pdf_exists"] = any((work_dir / "output").glob("*.pdf")) or any(work_dir.glob("*.pdf"))
    # 若生成了 output/notes.tex，使用生产后处理管线生成最终渲染后的 final_notes.tex（不覆盖原 raw）
    raw_tex_p = work_dir / "output/notes.tex"
    if raw_tex_p.is_file():
        try:
            sys.path.insert(0, str(ROOT / "steps/06_dsh_writer"))
            import dsh_writer as DW  # noqa: E402, PLC0415
            final_tex, post_rep = DW.finalize_dsh_tex(
                raw_tex_p.read_text(encoding="utf-8"),
                pathlib.Path(args.lecture).resolve(),
                work_dir,
            )
            (work_dir / "output/final_notes.tex").write_text(final_tex, encoding="utf-8")
            tele["figure_report"] = post_rep["figure_report"]
            tele["linked_timestamps"] = post_rep["linked_timestamps"]
        except Exception as exc:
            tele["finalize_error"] = str(exc)
    (work_dir / "dsh_telemetry.json").write_text(json.dumps(tele, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(tele, ensure_ascii=False, indent=2))
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
