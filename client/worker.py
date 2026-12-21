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

import inspect
import re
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

from app import cloud_sync
from app import config as cfgmod
from app import pipeline, pku_sync, store, transcribe
from app import summarize, summary_pdf
from app.utils import build_srt, build_txt, fmt_dur


def _maybe_auto_publish_cloud(work: Path, params: dict, ex) -> None:
    """学生端补齐本课已绑定的讲义，受信发布机沿用单讲发布。"""
    try:
        endpoint = os.environ.get("L2T_GENERATED_HUB_URL", "").strip()
        token = os.environ.get("L2T_GENERATED_HUB_TOKEN", "").strip()
        service_publish = bool(endpoint and token)
        cfg = ({"cloud_hub": {"enabled": True, "base_url": endpoint, "admin_token": token}}
               if service_publish else cfgmod.load())
        cs = cloud_sync.cloud_settings(cfg, use_public_gateway=not service_publish)
        if not service_publish and not (cs["enabled"] and cs["auto_publish"] and (cs["student"] or cs["admin_token"])):
            return
    except Exception:
        return

    if work.name == cfgmod.AUDIO_NOTES_DIR:
        work = work.parent
    local_course = str(params.get("course") or params.get("category") or "").strip()
    if not local_course and work.parent.name and work.parent.name != "data":
        local_course = work.parent.name
    if not local_course:
        return

    pku_course_id = ""
    raw_name = ""
    term = ""
    meta_p = work / "pku_meta.json"
    if meta_p.is_file():
        try:
            m = json.loads(meta_p.read_text(encoding="utf-8", errors="replace"))
            pku_course_id = str(m.get("pku_course_id") or "").strip()
        except Exception:
            pass
    if not pku_course_id:
        idx = pku_sync.load_index()
        for cid, meta in (idx.get("courses") or {}).items():
            if (meta or {}).get("local_course") == local_course or (meta or {}).get("clean_name") == local_course:
                pku_course_id = cid
                raw_name = str((meta or {}).get("raw_name") or "")
                term = str((meta or {}).get("term") or "")
                break
    elif pku_course_id:
        rec = pku_sync.load_course_record(pku_course_id)
        raw_name = str(rec.get("raw_name") or "")
        term = str(rec.get("term") or "")

    def _run(retry=True):
        try:
            res = cloud_sync.publish_course(
                cfg,
                pku_course_id=pku_course_id or local_course,
                clean_name=local_course,
                local_course=local_course,
                raw_name=raw_name,
                term=term,
                generated_lecture_dir=work,
                include_tex=cs["student"],
                service_publish=service_publish,
            )
            if cs["student"]:
                if not res.get("total_lectures"):
                    raise RuntimeError("本讲未绑定实录或找不到可发布的 PDF")
                if res.get("failed_tex"):
                    raise RuntimeError("讲义源码上传失败")
                if res.get("candidate_lectures") or res.get("conflicting_lectures"):
                    ex.log("本讲存在其他云端版本，未覆盖", "warn")
                    return
                ex.log(f"课程归档完成，新增 {res['uploaded_lectures']} 讲，已有 {res['existing_lectures']} 讲，"
                       f"补传 TeX {res.get('uploaded_tex', 0)} 份，待重试 {res.get('failed_tex', 0)} 份，"
                       f"候选版本 {res.get('candidate_lectures', 0)} 讲，版本冲突未发布 {res.get('conflicting_lectures', 0)} 讲")
            elif res.get("conflicting_lectures") or res.get("candidate_lectures"):
                ex.log("本讲与云端 PDF 版本不同，未覆盖已发布版本")
            elif res.get("existing_lectures"):
                ex.log("云端已有本讲讲义，已跳过自动发布")
            else:
                ex.log("本讲讲义已自动发布")
        except Exception as exc:
            if cs["student"] and retry:
                ex.log("云端同步未完成，自动重试一次", "warn")
                time.sleep(2)
                return _run(False)
            ex.log(f"本地 PDF 已保留，自动发布未完成（{type(exc).__name__}），下次同步重试", "warn")
            print(f"[cloud_sync] 自动发布失败（{local_course}）：{exc}", flush=True)

    ex.log(f"正在检查本讲是否需要自动发布：{local_course}")
    if cs["student"]:
        _run()
    else:
        threading.Thread(target=_run, daemon=True).start()

WORKER_ID = f"worker-{time.strftime('%m%d-%H%M%S')}-{time.time_ns() % 100000:05d}"


class Cancelled(Exception):
    pass


class GpuSlotGate:
    """单 GPU 槽位门控：GPU 阶段（①②④）严格串行，进入纯云端阶段（⑤⑥⑥b⑦）立即释放给下一讲并行。"""

    def __init__(self, on_release=None) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._holder: str | None = None
        self._on_release = on_release

    @property
    def is_free(self) -> bool:
        with self._lock:
            return self._holder is None

    def acquire(self, job_id: str, cancel_event: threading.Event | None = None) -> bool:
        with self._cond:
            while self._holder is not None and self._holder != job_id:
                if cancel_event is not None and cancel_event.is_set():
                    return False
                self._cond.wait(timeout=0.5)
            if cancel_event is not None and cancel_event.is_set():
                return False
            self._holder = job_id
            return True

    def release(self, job_id: str) -> bool:
        released = False
        with self._cond:
            if self._holder == job_id:
                self._holder = None
                self._cond.notify_all()
                released = True
        if released and self._on_release is not None:
            self._on_release()
        return released


def _skip_needs_gpu(skip: str, audio_only: bool, backend: str) -> bool:
    """判断本次流水线是否需要占用本地 GPU 槽位。"""
    if backend != "api":
        return True
    skipped = {int(x) for x in str(skip or "").split(",") if x.strip().isdigit()}
    if audio_only:
        return 2 not in skipped
    return not ({1, 2, 4} <= skipped)


_ENV_JOB_LOCK = threading.Lock()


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
        self.capture_log = None
        self.capture_since = time.time()
        # SQLite 连接不是线程安全的；心跳线程单独开一条连接，主线程与分块并发线程共用锁。
        self._db_lock = threading.Lock()
        self.hb_conn = store.connect(db_path)
        self.cancel_event = threading.Event()
        self.dead = threading.Event()      # 心跳失败：本次执行已不属于我
        self._stop = threading.Event()

    # ---- 回调，供 pipeline / transcribe / summarize 使用 -------------------
    def log(self, msg: str, type_: str = "log"):
        if str(msg).lstrip().startswith("BOARD_PROGRESS "):
            return  # 采集日志尾部的机器进度行不重复展示
        with self._db_lock:
            store.append_event(self.conn, self.jid, self.attempt, "log",
                               {"type": type_, "msg": str(msg)})
        if str(msg).startswith("准备组件 · "):
            self.beat(stage="install", pipeline_step=str(msg))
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
    def capture_update(self):
        """只读本次采集的日志尾部，避免重试时沿用旧进度。"""
        stage = self.current_stage or ""
        if self.capture_log and stage.startswith("2/7 ASR"):
            # Qwen 完成逐块解码后还要加载对齐器，保留这一阶段最后 20%。
            try:
                path = self.capture_log.with_name("asr.log")
                if path.stat().st_mtime < self.capture_since:
                    return {}
                with path.open("rb") as stream:
                    stream.seek(max(0, stream.seek(0, 2) - 8192))
                    lines = stream.read().decode("utf8", "ignore").splitlines()
                for line in reversed(lines):
                    match = re.fullmatch(r"\s*转写 (\d+)/(\d+) 块", line)
                    if match:
                        done, total = map(int, match.groups())
                        if not 0 < done <= total:
                            return {}
                        progress = pipeline.stage_progress(2, within=0.8*done/total, label=stage)
                        self._max_progress = max(self._max_progress, progress)
                        detail = "时间戳对齐中" if done == total else f"{done}/{total} 块"
                        return {"progress": self._max_progress, "pipeline_step": f"{stage} · {detail}"}
            except OSError:
                pass
            return {}
        if not self.capture_log or not stage.startswith("1/7 整板采集"):
            return {}
        try:
            with self.capture_log.open("rb") as stream:
                stream.seek(max(0, stream.seek(0, 2) - 8192))
                lines = stream.read().splitlines()
            for line in reversed(lines):
                if not line.startswith(b"BOARD_PROGRESS "):
                    continue
                stamp, points, label = json.loads(line.split(b" ", 1)[1])
                if stamp < self.capture_since or not 0 <= points <= 30:
                    return {}
                prog = pipeline.stage_progress(1, within=points / 30)
                self._max_progress = max(self._max_progress, prog)
                return {"progress": self._max_progress,
                        "pipeline_step": f"{self.current_stage} · {label}"}
        except (OSError, ValueError, TypeError):
            pass
        return {}

    def start_heartbeat(self):
        def loop():
            while not self._stop.wait(store.LEASE_HEARTBEAT):
                try:
                    with self._db_lock:
                        ok = store.heartbeat(self.hb_conn, self.jid, self.attempt,
                                             self.worker_id, **self.capture_update())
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
            db_path: str | Path | None = None,
            gpu_gate: GpuSlotGate | None = None) -> tuple[str, str]:
    """执行一次 attempt，返回 (终态, error)。终态 ∈ succeeded/failed/cancelled。"""
    ex = Execution(conn, job, worker_id, db_path)
    params = store.params_of(job)
    hb = ex.start_heartbeat()
    try:
        from app.generation_lease import coordinate
        with coordinate(ex, params) as reused:
            if ex.cancel_event.is_set():
                raise Cancelled("已取消")
            if reused:
                ex.log("已下载并校验本讲共享 PDF，跳过重复生成")
                ex.beat(stage="done", progress=1.0)
                status, err = "succeeded", ""
            else:
                status, err = _exec_notes(ex, job, params, gpu_gate=gpu_gate)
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
def _exec_notes(ex: Execution, job: dict, params: dict,
                gpu_gate: GpuSlotGate | None = None) -> tuple[str, str]:
    cfg = cfgmod.load()
    work = cfgmod.project_path(params["work_dir"]) if params.get("work_dir") else (cfgmod.outputs_dir(cfg) / job["id"] / "work")
    media = str(cfgmod.project_path(job["media_path"]))
    work.mkdir(parents=True, exist_ok=True)
    backend = params.get("backend") or "local"
    audio_only = params.get("input_source") == "audio"
    ex.capture_log = work / "logs" / "wholeboard_capture.log"
    ex.stage("pipeline", 0.0)
    ex.log(f"任务开始：{job['media_path']}（backend={backend}）")

    pdf = pipeline.resolve_result_file(work, "notes.pdf")
    from app.vault import writing_failed
    resume_review = params.get("review_edited") or params.get("ignore_review_block")
    if (pdf.exists() and not resume_review and not writing_failed(work)
            and not (work / ".publication-pending").exists()
            and pipeline.read_review(work).get("state") not in ("errors", "annotated")):
        ex.log(f"讲义已存在，跳过主流水线：{pdf}")
    else:
        skip = pipeline.reuse_skip(work, media, params)
        options = {"skip": skip}
        if audio_only:
            options["audio_only"] = True
        if resume_review and not writing_failed(work):
            if not (work / "notes.tex").is_file():
                raise pipeline.PipelineError("找不到待校验的讲义原稿")
            options["skip"] = "1,2,3,4,5,7"
            if params.get("ignore_review_block"):
                options["unblocked_review"] = True

        needs_gpu = _skip_needs_gpu(str(options.get("skip") or ""), audio_only, backend)
        if gpu_gate is not None and needs_gpu:
            if not gpu_gate.is_free:
                ex.log("等待上一讲完成 GPU 阶段 …")
            if not gpu_gate.acquire(ex.jid, ex.cancel_event):
                raise Cancelled("已取消")

        # 根据 (step, label) 准确推算已完成步骤（兼容两轮 OCR: 1→3a→2'→3b）；持久化清单供 retry 续跑。
        compiling = False

        def on_stage(step: int, label: str):
            nonlocal compiling
            compiling = step == 7
            done = pipeline.completed_before_stage(step, label, work)
            pipeline.record_stage(work, media, params, done)
            ex.on_stage(step, label)
            # 云端 API 模式下，进入 ⑤ 互证后本地 GPU 阶段（①②④）已全部完成，提前释放 GPU 槽给下一讲并行
            if gpu_gate is not None and backend == "api" and step >= 5:
                if gpu_gate.release(ex.jid):
                    ex.log("GPU 阶段已完成，释放 GPU 槽位供下一讲并行预处理")

        base_job_name = str(params.get("title") or job.get("title") or Path(media).stem).strip()
        if audio_only and base_job_name and "语音" not in base_job_name:
            base_job_name = f"{base_job_name}（仅语音）"
        target_fn = getattr(pipeline.run_notes, "side_effect", None)
        if not callable(target_fn):
            target_fn = pipeline.run_notes
        run_sig = inspect.signature(target_fn).parameters
        pass_job_kw = "job_name" in run_sig or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in run_sig.values()
        )
        if "usage_job_id" in run_sig:
            options["usage_job_id"] = job["id"]
        if "requested_at" in run_sig:
            # 手动续跑从本轮开始计时，旧任务不能继承过期的审校窗口。
            created = float(job.get("created_at") or time.time())
            try:
                requested = float(params.get("requested_at", created))
            except (ValueError, TypeError):
                requested = created
            options["requested_at"] = (time.time() if int(job.get("attempt") or 1) > 1
                                       else requested if 0 < requested <= created else created)
        if pass_job_kw:
            options["job_name"] = base_job_name[:120]

        def _invoke_run(run_opts: dict) -> Path:
            if pass_job_kw:
                return pipeline.run_notes(media, work, backend,
                                          ex.cancel_event, ex.log, on_stage, **run_opts)
            with _ENV_JOB_LOCK:
                prev_job_env = os.environ.get("LECTURE_API_JOB")
                os.environ["LECTURE_API_JOB"] = base_job_name[:120]
                try:
                    return pipeline.run_notes(media, work, backend,
                                              ex.cancel_event, ex.log, on_stage, **run_opts)
                finally:
                    if prev_job_env is None:
                        os.environ.pop("LECTURE_API_JOB", None)
                    else:
                        os.environ["LECTURE_API_JOB"] = prev_job_env

        max_review_retries = max(0, int(os.environ.get("WEBUI_REVIEW_AUTO_RETRY", "2") or "2"))
        review_retry = 0
        try:
            while True:
                try:
                    pdf = _invoke_run(options)
                    break
                except pipeline.PipelineError:
                    # ⑦ 的失败不能因报告仍有疑点而误判成审校中断或重新扣费。
                    if compiling or writing_failed(work):
                        raise
                    # 若在 ⑥b 内容校验被拦截且 notes.tex 已存在，刷新 manifest 哈希（兼容局部补丁已更新 TeX）
                    # 并自动从断点续跑 ⑥b+⑦（不重跑 ①–⑥，最多重试 max_review_retries 轮）。
                    if ex.cancel_event.is_set() or params.get("ignore_review_block"):
                        raise
                    if not (work / "notes.tex").is_file():
                        raise
                    rev = pipeline.read_review(work)
                    if rev.get("status") == "errors" and rev.get("repair_rounds", 0) >= 3 and not rev.get("stale"):
                        pipeline.record_stage(work, media, params, 6)
                        reason = "内容校验暂停：三轮纠错后仍有共识问题。请手动修订、重试或选择标红编译。"
                        ex.log(reason, "warn")
                        return "interrupted", reason
                    if not rev.get("blocking"):
                        raise
                    pipeline.record_stage(work, media, params, 6)
                    if review_retry >= max_review_retries:
                        raise
                    review_retry += 1
                    if gpu_gate is not None:
                        gpu_gate.release(ex.jid)
                    ex.log(
                        f"⑥b 内容校验拦截（剩 {rev.get('errors', 0)} 条共识问题），"
                        f"自动从断点续跑第 {review_retry}/{max_review_retries} 轮（仅重跑 ⑥b 校验/局部纠错 + ⑦ 编译）"
                    )
                    options = dict(options)
                    options["skip"] = "1,2,3,4,5,7"
        finally:
            if gpu_gate is not None:
                gpu_gate.release(ex.jid)
        pipeline.record_stage(work, media, params, 7)
    ex.log(f"讲义已生成：{pdf}")
    _maybe_auto_publish_cloud(work, params, ex)
    if params.get("edition") and not audio_only:
        from app.editions import export_personal
        export_personal(work, params["edition"], ex.log)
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
    default_conc = max(1, int(os.environ.get("WEBUI_WORKER_CONCURRENCY", "2") or "2"))
    ap = argparse.ArgumentParser(description="Lecture2Tex 任务 Worker（独立进程）")
    ap.add_argument("--db", default=None, help=f"队列数据库路径（默认 {store.db_path()}）")
    ap.add_argument("--worker-id", default=WORKER_ID)
    ap.add_argument("--poll", type=float, default=2.0, help="无任务时的轮询间隔（秒）")
    ap.add_argument("--concurrency", type=int, default=default_conc,
                    help="最大流水重叠任务数（默认 2：1 路 GPU + 1 路云端 API 并行）")
    ap.add_argument("--once", action="store_true", help="只领一个任务，测试/单次执行用")
    args = ap.parse_args(argv)
    if cfgmod.hosted_service():
        ap.error("讲义须在本机生成，公开阅读服务不能启动生成 Worker")
    max_conc = 1 if args.once else max(1, int(args.concurrency))

    conn = store.connect(args.db)
    touched = store.recover_orphans(conn, args.worker_id)
    if touched:
        print(f"[worker] 恢复检查：{len(touched)} 个中断任务 -> {touched}", flush=True)
    print(f"[worker] {args.worker_id} 就绪（db={args.db or store.db_path()}，流水槽={max_conc}）",
          flush=True)

    # 快速重启时旧进程的最后一次续租可能仍有效，启动检查后还需复查。
    next_recovery = time.monotonic() + store.LEASE_SECONDS

    def check_expired():
        nonlocal next_recovery
        if time.monotonic() >= next_recovery:
            store.recover_orphans(conn, args.worker_id, startup=False)
            next_recovery = time.monotonic() + store.LEASE_SECONDS

    if max_conc == 1:
        try:
            while True:
                check_expired()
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

    wakeup = threading.Event()
    gpu_gate = GpuSlotGate(on_release=wakeup.set)
    active: list[threading.Thread] = []

    def _run_in_thread(job: dict):
        jconn = store.connect(args.db)
        try:
            status, err = execute(jconn, job, args.worker_id, args.db, gpu_gate=gpu_gate)
            ok = store.finish(jconn, job["id"], int(job["attempt"]), args.worker_id,
                              status, err,
                              error_code={"succeeded": "", "cancelled": "cancelled",
                                          }.get(status, "error"))
            if not ok:
                print(f"[worker] {job['id']} 结果被移交，放弃写入 {status}", flush=True)
            print(f"[worker] {job['id']} -> {status} {('：' + err) if err else ''}",
                  flush=True)
        finally:
            gpu_gate.release(job["id"])
            jconn.close()
            wakeup.set()

    try:
        while True:
            check_expired()
            active = [t for t in active if t.is_alive()]
            can_claim = len(active) < max_conc and (len(active) == 0 or gpu_gate.is_free)
            if can_claim:
                job = store.claim_next(conn, args.worker_id)
                if job is not None:
                    # 同步预占 GPU 槽，避免主循环在子线程尚未执行 acquire 前连续领走多个任务
                    params = store.params_of(job)
                    if params.get("mode") == "notes" and gpu_gate.is_free:
                        gpu_gate.acquire(job["id"])
                    print(f"[worker] 领取 {job['id']}（attempt {job['attempt']}，"
                          f"mode={params.get('mode', 'summary')}，"
                          f"并发={len(active) + 1}/{max_conc}）", flush=True)
                    t = threading.Thread(target=_run_in_thread, args=(job,),
                                         daemon=True, name=f"job-{job['id'][:10]}")
                    active.append(t)
                    t.start()
                    continue
            wakeup.wait(timeout=args.poll)
            wakeup.clear()
    except KeyboardInterrupt:
        print("[worker] 退出", flush=True)
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
