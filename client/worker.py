# -*- coding: utf-8 -*-
"""独立流水线 Worker：从 SQLite 队列领任务并执行，与 API Server 分进程。

启动：`python client/worker.py`。
第一版部署一个 Worker、一个讲义任务执行槽位（GPU 串行）；OCR 内部的并发沿用 run.sh。

职责：
- 领取（claim_next 短事务 + 租约）→ 执行 → 写状态/事件 → finish；
- 心跳线程每 5s 续租 + 查取消请求（server 只写 cancel_requested，Worker 自己停）；
- 启动时 recover_orphans：自己上轮没跑完的、别的 Worker 租约过期的 running 任务
  标记 interrupted（等 retry 开新 attempt），绝不带病续跑。
"""
from __future__ import annotations

import json
import os
import threading
import time
import traceback
from pathlib import Path

if __package__ in (None, ""):
    sys_path = str(Path(__file__).resolve().parent)
    if sys_path not in __import__("sys").path:
        __import__("sys").path.insert(0, sys_path)

from app import config as cfgmod
from app import pipeline, store, transcribe
from app import summarize, summary_pdf
from app.utils import build_srt, build_txt, fmt_dur

WORKER_ID = f"worker-{time.strftime('%m%d-%H%M%S')}-{time.time_ns() % 100000:05d}"


class Cancelled(Exception):
    pass


class Execution:
    """一次 attempt 的执行上下文：DB 回调适配 + 取消事件 + 心跳。"""

    def __init__(self, conn, job: dict, worker_id: str | None = None,
                 db_path: str | Path | None = None):
        self.conn = conn
        self.job = job
        self.jid = job["id"]
        self.worker_id = worker_id or WORKER_ID
        self.attempt = int(job["attempt"])
        self.current_stage: str | None = None
        self._max_progress: float = 0.0
        # SQLite 连接不是线程安全的；心跳线程单独开一条连接，主线程与分块并发线程共用锁。
        self._db_lock = threading.Lock()
        self.hb_conn = store.connect(db_path)
        self.cancel_event = threading.Event()
        self.dead = threading.Event()      # 心跳失败：本次执行已不属于我
        self._stop = threading.Event()

    # ---- 回调，供 pipeline / transcribe / summarize 使用 -------------------
    def log(self, msg: str, type_: str = "log"):
        with self._db_lock:
            store.append_event(self.conn, self.jid, self.attempt, "log",
                               {"type": type_, "msg": str(msg)})
        print(f"[{self.jid[:6]}] {msg}", flush=True)

    def live(self, data: dict):
        with self._db_lock:
            store.append_event(self.conn, self.jid, self.attempt, "live", data)

    def on_stage(self, step: int, label: str):
        # ⑥b（内容校验/局部纠错）在 run.sh 里也印 6/7，这里换成 6b/7 免得和 ⑥ 撞车
        kind = pipeline.review_kind(label)
        key = f"6b/7 {pipeline.review_stage_label(kind)}" if kind else f"{step}/7 {label}"
        with self._db_lock:
            if self.current_stage and self.current_stage != key:
                store.end_stage(self.conn, self.jid, self.attempt, self.current_stage)
                self.current_stage = None
            store.begin_stage(self.conn, self.jid, self.attempt, key)
            self.current_stage = key
            prog = max(self._max_progress, pipeline.stage_progress(step, label=label))
            self._max_progress = prog
            store.append_event(self.conn, self.jid, self.attempt, "stage",
                               {"step": step, "label": label, "progress": prog,
                                **({"review": kind} if kind else {})})
        self.beat(stage=f"pipeline {step}/7",
                  progress=prog,
                  pipeline_step=key)

    def beat(self, stage=None, progress=None, eta=None, pipeline_step=None) -> None:
        """续租 + 刷新进度；发现执行已不属于本次 attempt 就 raise Cancelled。"""
        with self._db_lock:
            ok = store.heartbeat(self.conn, self.jid, self.attempt, self.worker_id,
                                 stage=stage, progress=progress, eta=eta,
                                 pipeline_step=pipeline_step)
            if not ok:
                self.dead.set()
            if store.cancel_requested(self.conn, self.jid, self.attempt, self.worker_id):
                self.cancel_event.set()
        if self.dead.is_set():
            raise Cancelled("执行已移交或被标记中断")

    # ---- 心跳线程 ----------------------------------------------------------
    def start_heartbeat(self):
        def loop():
            while not self._stop.wait(store.LEASE_HEARTBEAT):
                try:
                    ok = store.heartbeat(self.hb_conn, self.jid, self.attempt,
                                         self.worker_id)
                    if not ok:
                        self.dead.set()
                    if store.cancel_requested(self.hb_conn, self.jid,
                                              self.attempt, self.worker_id):
                        self.cancel_event.set()
                except Exception as e:      # 网络盘抖动等：下一轮再试
                    print(f"[heartbeat] {e}", flush=True)
                if self.dead.is_set() or self.cancel_event.is_set():
                    return
        t = threading.Thread(target=loop, daemon=True, name=f"hb-{self.jid}")
        t.start()
        return t

    def stop_heartbeat(self, t: threading.Thread | None):
        self._stop.set()
        if t:
            t.join(timeout=2)
        try:
            self.hb_conn.close()
        except Exception:
            pass

    # ---- 状态推进 ----------------------------------------------------------
    def stage(self, name: str, progress: float = 0.0):
        self.beat(stage=name, progress=progress)


def execute(conn, job: dict, worker_id: str | None = None,
            db_path: str | Path | None = None) -> tuple[str, str]:
    """执行一次 attempt，返回 (终态, error)。终态 ∈ succeeded/failed/cancelled。"""
    ex = Execution(conn, job, worker_id, db_path)
    params = store.params_of(job)
    hb = ex.start_heartbeat()
    try:
        status, err = _exec_notes(ex, job, params)
        return status, err
    except Cancelled:
        if ex.dead.is_set():
            return "interrupted", "执行中断（心跳丢失/任务被移交）"
        return "cancelled", "已取消"
    except Exception as e:
        ex.log(f"出错: {e}", "error")
        ex.log(traceback.format_exc(limit=6), "error")
        if ex.cancel_event.is_set():
            return "cancelled", "已取消"
        if ex.dead.is_set():
            return "interrupted", "执行中断（心跳丢失/任务被移交）"
        return "failed", str(e) or e.__class__.__name__
    finally:
        if ex.current_stage:
            store.end_stage(conn, ex.jid, ex.attempt, ex.current_stage,
                            "ok" if 'status' in locals() and status == "succeeded" else "error")
        ex.stop_heartbeat(hb)


# ---------------------------------------------------------------- 讲义流水线 --
def _exec_notes(ex: Execution, job: dict, params: dict) -> tuple[str, str]:
    cfg = cfgmod.load()
    work = cfgmod.project_path(params["work_dir"]) if params.get("work_dir") else (cfgmod.outputs_dir(cfg) / job["id"] / "work")
    media = str(cfgmod.project_path(job["media_path"]))
    work.mkdir(parents=True, exist_ok=True)
    backend = params.get("backend") or "local"
    audio_only = params.get("input_source") == "audio"
    ex.stage("pipeline", 0.0)
    ex.log(f"任务开始：{job['media_path']}（backend={backend}）")

    pdf = pipeline.resolve_result_file(work, "notes.pdf")
    if pdf.exists():
        ex.log(f"讲义已存在，跳过主流水线：{pdf}")
    else:
        skip = pipeline.reuse_skip(work, media, params)
        # 根据 (step, label) 准确推算已完成步骤（兼容两轮 OCR: 1→3a→2'→3b）；持久化清单供 retry 续跑。
        def on_stage(step: int, label: str):
            done = pipeline.completed_before_stage(step, label, work)
            pipeline.record_stage(work, media, params, done)
            ex.on_stage(step, label)
        options = {"skip": skip}
        if audio_only:
            options["audio_only"] = True
        if params.get("ignore_review_block"):
            options["unblocked_review"] = True
            if (work / "notes.tex").is_file() and (work / "notes.tex").stat().st_size > 20:
                # 已有 notes.tex 且用户选择忽略剩余校验争议/手工微调后直接编 PDF
                options["skip"] = "1,2,3,4,5,6,7,9"
        base_job_name = str(params.get("title") or job.get("title") or Path(media).stem).strip()
        if audio_only and base_job_name and "语音" not in base_job_name:
            base_job_name = f"{base_job_name}（仅语音）"
        prev_job_env = os.environ.get("LECTURE_API_JOB")
        os.environ["LECTURE_API_JOB"] = base_job_name[:120]
        try:
            pdf = pipeline.run_notes(media, work, backend,
                                     ex.cancel_event, ex.log, on_stage, **options)
        finally:
            if prev_job_env is None:
                os.environ.pop("LECTURE_API_JOB", None)
            else:
                os.environ["LECTURE_API_JOB"] = prev_job_env
        pipeline.record_stage(work, media, params, 7)
    ex.log(f"讲义已生成：{pdf}")
    if audio_only:
        pipeline.export_transcript(work)
    elif params.get("summarize"):
        transcript = pipeline.transcript_from_asr(work)
        if transcript is not None:
            ex.log("复用讲义流水线转写生成总结")
        else:
            ex.log("流水线没有可用的 asr.json，改用 Qwen3-ASR 转写", "warn")
        return _exec_summary(ex, job, params, transcript=transcript)
    ex.beat(stage="done", progress=1.0)
    return "succeeded", ""


# ------------------------------------------------------------ 转写 + 总结 --
def _exec_summary(ex: Execution, job: dict, params: dict,
                  transcript: dict | None = None) -> tuple[str, str]:
    cfg = cfgmod.load()
    asr_cfg = cfg["asr"]
    llm_cfg = cfgmod.llm_settings(cfg)
    raw_provider = str((cfg.get("llm") or {}).get("provider", "auto")).strip().lower()
    if raw_provider == "auto" and pipeline.is_local_url(llm_cfg.get("base_url", "")):
        if not pipeline._llm_healthy(llm_cfg.get("base_url", "")):
            fb = summarize.repo_api_llm_cfg(llm_cfg)
            if fb is not None:
                llm_cfg = fb
                ex.log(f"未配置客户端云端密钥且本地大模型未运行，自动复用仓库文本模型（{llm_cfg.get('model')}）")
    out = cfgmod.project_path(params["work_dir"]) if params.get("work_dir") else (Path(cfgmod.outputs_dir(cfg)) / job["id"])
    out.mkdir(parents=True, exist_ok=True)
    lang = params.get("language") or "auto"
    style = params.get("style") or "course"
    extra = (params.get("extra_request") or "").strip()
    if extra:
        ex.log(f"用户附加要求：{extra[:80]}")

    wav = out / "audio.wav"
    tj = out / "transcript.json"
    if transcript is None and not (tj.exists() and tj.stat().st_size > 2):
        # 优先复用输出目录或视频所在讲次目录已有的 asr.json，避免重复转写
        media_dir = cfgmod.project_path(job["media_path"]).parent
        for cand_dir in (out, media_dir):
            reused = pipeline.transcript_from_asr(cand_dir)
            if reused is not None:
                transcript = reused
                ex.log(f"复用已有转写 {cand_dir / 'asr.json'}，跳过重复转写")
                break
    if transcript is not None:
        tj.write_text(json.dumps(transcript, ensure_ascii=False, indent=1), "utf-8")
    elif tj.exists() and tj.stat().st_size > 2:
        ex.log("transcript.json 已存在，跳过转写（断点续传）")
        transcript = json.loads(tj.read_text(encoding="utf-8"))
    else:
        if not (wav.exists() and wav.stat().st_size > 44):
            ex.stage("extracting")
            transcribe.extract_audio(str(cfgmod.project_path(job["media_path"])), wav, on_log=ex.log)
        ex.beat(stage="extracting", progress=1.0)
        ex.stage("transcribing", 0.0)
        transcript = transcribe.transcribe(wav, asr_cfg, lang, cancel=ex.cancel_event,
                                           on_log=ex.log, on_live=ex.live)
        tj.write_text(json.dumps(transcript, ensure_ascii=False, indent=1), "utf-8")
    (out / "transcript.srt").write_text(build_srt(transcript["segments"]), "utf-8")
    (out / "transcript.txt").write_text(build_txt(transcript["segments"]), "utf-8")
    ex.log(f"已生成 transcript.srt / transcript.txt（时长 {fmt_dur(transcript.get('duration') or 0)}）")
    if ex.cancel_event.is_set():
        raise Cancelled("已取消")
    transcribe.require_speech(transcript)
    # 3) 总结
    ex.beat(stage="summarizing", progress=0.0, eta=0.0)
    blocks = out / "blocks"
    prog = {"p": 0.0, "t": time.time()}

    def on_prog_sum(p):
        p = max(0.0, min(p, 1.0))
        ex.beat(progress=p)
        now_t = time.time()
        dp = p - prog["p"]
        if dp >= 0.02 and p < 1.0:
            ex.beat(eta=(1 - p) / max(dp / max(now_t - prog["t"], 1e-9), 1e-9))
            prog["p"], prog["t"] = p, now_t

    stop_llm = lambda: None  # noqa: E731
    if pipeline.is_local_url(llm_cfg.get("base_url", "")):
        stop_llm = pipeline.ensure_local_llm(llm_cfg["base_url"], out / "logs", ex.log)
    try:
        summary, _ = summarize.summarize_transcript(
            transcript["segments"], params.get("title") or "视频",
            transcript.get("duration") or 0.0, style, llm_cfg, blocks,
            cancel=ex.cancel_event, on_log=ex.log, on_progress=on_prog_sum,
            extra_request=extra)
    finally:
        stop_llm()
    (out / "summary.md").write_text(summary, "utf-8")
    ex.log("总结已写入 summary.md")
    style_names = {"course": "课程笔记", "meeting": "会议纪要",
                   "general": "内容总结", "lecture_tech": "技术讲座"}
    summary_pdf.build_summary_pdf(
        summary,
        out,
        title=params.get("title") or "课堂纯语音总结",
        model=str(llm_cfg.get("_resolved_model") or llm_cfg.get("model") or ""),
        duration_text=fmt_dur(transcript.get("duration") or 0.0),
        style_label=style_names.get(style, ""),
        on_log=ex.log,
    )
    ex.beat(stage="done", progress=1.0)
    return "succeeded", ""


# ------------------------------------------------------------------ 主循环 --
def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Lecture2Tex 任务 Worker（独立进程）")
    ap.add_argument("--db", default=None, help=f"队列数据库路径（默认 {store.db_path()}）")
    ap.add_argument("--worker-id", default=WORKER_ID)
    ap.add_argument("--poll", type=float, default=2.0, help="无任务时的轮询间隔（秒）")
    ap.add_argument("--once", action="store_true", help="只领一个任务，测试/单次执行用")
    args = ap.parse_args(argv)

    conn = store.connect(args.db)
    touched = store.recover_orphans(conn, args.worker_id)
    if touched:
        print(f"[worker] 恢复检查：{len(touched)} 个中断任务 -> {touched}", flush=True)
    print(f"[worker] {args.worker_id} 就绪（db={args.db or store.db_path()}）", flush=True)

    try:
        while True:
            job = store.claim_next(conn, args.worker_id)
            if job is None:
                time.sleep(args.poll)
                continue
            print(f"[worker] 领取 {job['id']}（attempt {job['attempt']}，"
                  f"mode={store.params_of(job).get('mode', 'summary')}）", flush=True)
            status, err = execute(conn, job, args.worker_id, args.db)
            ok = store.finish(conn, job["id"], int(job["attempt"]), args.worker_id,
                              status, err,
                              error_code={"succeeded": "", "cancelled": "cancelled",
                                          }.get(status, "error"))
            if not ok:
                # attempt/worker 不匹配（被 retry 抢先开了新一轮）：放弃写入
                print(f"[worker] {job['id']} 结果被移交，放弃写入 {status}", flush=True)
            print(f"[worker] {job['id']} -> {status} {('：' + err) if err else ''}",
                  flush=True)
            if args.once:
                break
    except KeyboardInterrupt:
        print("[worker] 退出", flush=True)
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
