# -*- coding: utf-8 -*-
"""任务管理：后台线程执行 转写→总结 管线，支持取消与断点续传。"""
from __future__ import annotations

import json
import os
import threading
import time
import traceback
import uuid
from pathlib import Path

from . import config as cfgmod
from . import cloud_sync, pipeline, store, summarize, summary_pdf, transcribe
from .utils import build_srt, build_txt, fmt_dur

STAGES = ["queued", "extracting", "transcribing", "pipeline", "summarizing", "done"]
STAGE_LABEL = {
    "queued": "排队中", "extracting": "抽取音频", "transcribing": "本地转写",
    "pipeline": "生成讲义", "summarizing": "大模型总结", "done": "完成", "error": "出错",
    "cancelled": "已取消",
}

# 断点续传判断依赖的中间产物
_F = ["audio.wav", "transcript.json", "transcript.srt", "transcript.txt",
      "summary.md", "summary.tex", "summary.pdf"]
#: mode=notes（高密度讲义）任务额外的产物：名字 → work/ 下的相对路径
NOTES_FILES = pipeline.RESULT_FILES


_PIPELINE_LOCK = threading.Lock()


class Job:
    def __init__(self, jid: str, media_path: str, params: dict, out_dir: Path):
        self.id = jid
        self.media_path = media_path
        self.title = params.get("title") or Path(media_path).stem
        self.category = (params.get("category") or "").strip()
        self.params = params
        self.out_dir = out_dir
        self.status = "queued"          # queued/running/done/error/cancelled
        self.stage = "queued"
        self.progress = 0.0             # 0..1（当前阶段内）
        self.eta = 0.0                  # 预计剩余秒数（转写/总结阶段动态更新）
        self.error = ""
        self.events: list[dict] = []
        self.ev_lock = threading.Lock()
        self.cancel_event = threading.Event()
        self.created = time.time()
        self.started = 0.0
        self.finished = 0.0
        self.thread: threading.Thread | None = None
        self.pipeline_step = ""         # 高密度讲义任务：当前在主流水线的第几步

    def to_dict(self, brief=False):
        d = {
            "id": self.id, "title": self.title, "category": self.category,
            "media_path": cfgmod.project_reference(self.media_path),
            "status": self.status, "stage": self.stage, "stage_label": STAGE_LABEL.get(self.stage, self.stage),
            "progress": round(self.progress, 4),
            "eta": round(self.eta) if self.status == "running" and self.eta > 0 else 0, "error": self.error,
            "created": self.created, "started": self.started, "finished": self.finished,
            "params": {k: v for k, v in self.params.items() if k != "title"},
            "out_dir": cfgmod.project_reference(self.out_dir),
        }
        if not brief:
            names = ("transcript.txt", "transcript.srt") if self.is_audio_notes() else _F
            if self.params.get("mode") == "notes":
                names = [*names, *NOTES_FILES]
            d["files"] = {name: self.result_path(name).is_file() for name in names}
        d["pipeline_step"] = self.pipeline_step
        return d

    def is_audio_notes(self) -> bool:
        return self.params.get("mode") == "notes" and self.params.get("input_source") == "audio"

    def lecture_work_dir(self) -> Path:
        work = self.params.get("work_dir") if self.is_audio_notes() else None
        return cfgmod.project_path(work) if work else self.out_dir / "work"

    def result_path(self, name: str) -> Path | None:
        """结果文件名 → 路径；不在白名单里返回 None。"""
        if self.is_audio_notes():
            if name in ("transcript.txt", "transcript.srt"):
                return self.lecture_work_dir() / name
        elif name in _F:
            return self.out_dir / name
        if name in NOTES_FILES:
            return pipeline.resolve_result_file(self.lecture_work_dir(), name)
        return None

    def log(self, msg: str, type_: str = "log"):
        line = {"t": time.time(), "type": type_, "msg": msg}
        with self.ev_lock:
            self.events.append(line)
            if len(self.events) > 800:
                del self.events[:200]
        print(f"[job {self.id[:6]}] {msg}", flush=True)

    def live(self, data: dict):
        """ASR 实时状态事件（不写 stdout 日志，仅推送前端）。"""
        if data.get("remain") is not None:
            try:
                self.eta = max(0.0, float(data["remain"]))
            except (TypeError, ValueError):
                pass
        line = {"t": time.time(), "type": "live", **data}
        with self.ev_lock:
            self.events.append(line)
            if len(self.events) > 800:
                del self.events[:200]

    def events_after(self, idx: int):
        with self.ev_lock:
            return self.events[idx:], len(self.events)


class JobManager:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.jobs: dict[str, Job] = {}
        self.order: list[str] = []
        self._lock = threading.Lock()
        self._state_path = cfgmod.outputs_dir(cfg) / "tasks.json"
        self._load_state()

    # ------------------------------------------------ 持久化（仅记录列表）--
    def _load_state(self):
        if not self._state_path.exists():
            return
        try:
            items = json.loads(self._state_path.read_text(encoding="utf-8"))
            for it in items:
                j = Job(it["id"], str(cfgmod.project_path(it["media_path"])),
                        it.get("params", {}), cfgmod.project_path(it["out_dir"]))
                j.created = it.get("created", time.time())
                if it.get("status") in ("running", "queued"):
                    j.status = "error"
                    j.stage = "error"
                    j.error = "服务重启导致任务中断，可点击“继续”从断点恢复"
                elif it.get("status"):
                    j.status = it["status"]
                    j.stage = it.get("stage", "done")
                    j.error = it.get("error", "")
                j.finished = it.get("finished", 0)
                # 旧版 tasks.json 无 started 字段：已完成的任务用创建时间近似（任务创建后即启动）
                j.started = it.get("started") or (
                    it.get("created", 0) if it.get("finished") else 0)
                self.jobs[j.id] = j
                self.order.append(j.id)
            # 统一按创建时间倒序（新任务在前），避免 tasks.json 写读顺序翻转
            self.order.sort(key=lambda jid: self.jobs[jid].created, reverse=True)
        except Exception as e:
            print(f"[jobs] 读取 tasks.json 失败: {e}")

    def persist(self):
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            items = []
            for jid in reversed(self.order):
                j = self.jobs[jid]
                items.append({
                    "id": j.id, "media_path": cfgmod.project_reference(j.media_path), "params": j.params,
                    "out_dir": cfgmod.project_reference(j.out_dir), "status": j.status, "stage": j.stage,
                    "error": j.error, "created": j.created, "started": j.started,
                    "finished": j.finished,
                })
            self._state_path.write_text(json.dumps(items, ensure_ascii=False, indent=1), "utf-8")
        except Exception as e:
            print(f"[jobs] 写 tasks.json 失败: {e}")

    # -------------------------------------------------------- 创建/查询 --
    def set_meta(self, jid: str, title: str | None = None, category: str | None = None) -> Job | None:
        """重命名/设置分类；入参为 None 表示不修改。同步进 params 以持久化。"""
        j = self.jobs.get(jid)
        if not j:
            return None
        if title is not None:
            t = title.strip()
            if t:
                j.title = t
                j.params["title"] = t
        if category is not None:
            c = category.strip()[:20]   # 分类名限 20 字符
            j.category = c
            j.params["category"] = c
        self.persist()
        return j

    def create(self, media_path: str, params: dict) -> Job:
        jid = time.strftime("%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:5]
        out_dir = cfgmod.outputs_dir(self.cfg) / jid
        params = dict(params)
        params.setdefault("title", Path(media_path).stem)
        j = Job(jid, media_path, params, out_dir)
        with self._lock:
            self.jobs[jid] = j
            self.order.insert(0, jid)   # 新任务置顶（order 恒为最新在前）
        j.thread = threading.Thread(target=self._run, args=(j,), daemon=True,
                                    name=f"job-{jid}")
        j.thread.start()
        self.persist()
        return j

    def shutdown(self, timeout: float = 60.0) -> None:
        """服务退出前取消在跑的任务：讲义流水线是独立进程组，不取消会在后台接着占 GPU。"""
        running = [j for j in self.jobs.values() if j.status in ("queued", "running")]
        for j in running:
            j.cancel_event.set()
        for j in running:
            if j.thread is not None:
                j.thread.join(timeout=timeout)

    def get(self, jid: str) -> Job | None:
        return self.jobs.get(jid)

    def list(self) -> list[dict]:
        # self.order 恒定按创建时间倒序（新任务在前），此处不再翻转
        return [self.jobs[j].to_dict(brief=True) for j in self.order if j in self.jobs]

    # ---------------------------------------------------- 取消/继续/删除 --
    def cancel(self, jid: str) -> bool:
        j = self.jobs.get(jid)
        if j and j.status in ("queued", "running"):
            j.cancel_event.set()
            j.log("收到取消请求 …")
            return True
        return False

    def resume(self, jid: str, params: dict | None = None) -> bool:
        """从断点继续（重新跑管线，已有中间产物自动跳过）。
        done 的任务也可重新总结：转写/分块摘要走缓存，仅重新生成最终总结。
        params 可携带 style / extra_request / language 覆盖原设置；
        风格或附加要求变化时清空分块摘要缓存（其提示词依赖这两者）。"""
        j = self.jobs.get(jid)
        if j and j.status in ("error", "cancelled", "done"):
            if j.is_audio_notes() and j.status == "done":
                return False
            if j.params.get("mode") == "summary":
                j.params = store.audio_notes_params(j.params)
                params = None
            if params:
                old_style = j.params.get("style")
                old_extra = (j.params.get("extra_request") or "").strip()
                for k in ("language", "style", "extra_request"):
                    if params.get(k) is not None:
                        j.params[k] = str(params[k]).strip()
                new_style = j.params.get("style")
                new_extra = (j.params.get("extra_request") or "").strip()
                if (j.out_dir / "blocks").exists() and (old_style != new_style or old_extra != new_extra):
                    import shutil
                    shutil.rmtree(j.out_dir / "blocks", ignore_errors=True)
                    j.log("总结设置已更改：分块摘要缓存已失效，将按新要求重新分块总结")
                if (j.params.get("extra_request") or "").strip():
                    j.log(f"重新总结，附加要求：{j.params['extra_request'].strip()[:80]}"
                          + ("…" if len(j.params["extra_request"].strip()) > 80 else ""))
            j.status = "queued"
            j.stage = "queued"
            j.error = ""
            j.finished = 0.0
            j.cancel_event = threading.Event()
            j.thread = threading.Thread(target=self._run, args=(j,), daemon=True)
            j.thread.start()
            self.persist()
            return True
        return False

    def delete(self, jid: str) -> bool:
        j = self.jobs.get(jid)
        if not j:
            return False
        if j.status in ("queued", "running"):
            j.cancel_event.set()
        import shutil
        try:
            if j.out_dir.exists() and j.out_dir.name == jid:
                shutil.rmtree(j.out_dir)
        except Exception as e:
            j.log(f"清理目录失败: {e}")
        with self._lock:
            self.jobs.pop(jid, None)
            if jid in self.order:
                self.order.remove(jid)
        self.persist()
        return True

    # ------------------------------------------------------------ 管线 --
    def _run(self, j: Job):
        cfg = cfgmod.load()  # 每任务开始时取最新配置（key 可在运行中被更新）
        if j.params.get("mode") == "summary":
            j.params = store.audio_notes_params(j.params)
        notes_mode = j.params.get("mode") == "notes"
        audio_only = j.is_audio_notes()
        asr_cfg = cfg["asr"]
        llm_cfg = cfgmod.llm_settings(cfg)
        lang = j.params.get("language") or "auto"
        style = j.params.get("style") or "course"
        extra = (j.params.get("extra_request") or "").strip()
        if extra:
            j.log(f"用户附加要求：{extra[:80]}{'…' if len(extra) > 80 else ''}")

        def set_stage(stage: str, progress=0.0):
            j.stage = stage
            j.progress = progress

        try:
            j.status = "running"
            j.started = time.time()
            j.log(f"任务开始：{j.media_path}")
            if not Path(j.media_path).exists():
                raise FileNotFoundError(f"文件不存在: {j.media_path}")

            transcript = None
            if notes_mode:
                # 0) 高密度讲义：跑主流水线（采集→ASR→OCR→提图→互证→写稿→PDF）
                set_stage("pipeline", 0.0)
                j.pipeline_step = ""

                def on_stage(step, label):
                    kind = pipeline.review_kind(label)
                    # ⑥b 单独写文案：run.sh 里它也印 6/7，直接拼会和 ⑥ 写稿混在一起
                    j.pipeline_step = (f"{step}/7 {label}" if not kind
                                       else f"6b/7 {pipeline.review_stage_label(kind)}")
                    j.progress = pipeline.stage_progress(step, label=label)

                work = j.lecture_work_dir()
                pdf = pipeline.resolve_result_file(work, "notes.pdf")
                from .vault import writing_failed
                if pdf.exists() and not writing_failed(work) and not (work / ".publication-pending").exists():
                    # 「重新总结」：讲义已经出过，不再整条重跑（一次要几十分钟）
                    j.log(f"讲义已存在，跳过主流水线：{pdf}")
                else:
                    # 一次只跑一条流水线：① 的检测模型、Qwen3-ASR、llama-server 都要显存
                    if not _PIPELINE_LOCK.acquire(blocking=False):
                        j.log("等前一个讲义任务跑完 …")
                        while not _PIPELINE_LOCK.acquire(timeout=1.0):
                            if j.cancel_event.is_set():
                                raise transcribe.CancelledError("已取消")
                    try:
                        keep = bool(j.params.get("summarize")) and pipeline.is_local_url(
                            llm_cfg.get("base_url", "")) and llm_cfg["base_url"].rstrip("/") == \
                            pipeline.LOCAL_LLM_URL
                        options = {"keep_llm": keep}
                        if audio_only:
                            options["audio_only"] = True
                        # 断点续跑：按已记录的完成阶段算 SKIP（与 Worker 同一套规则）。
                        # ⑥b 被拦下的任务重试时复用 notes.tex，只重跑校验/补丁+编译。
                        media = Path(j.media_path)
                        params = dict(j.params)
                        skip = pipeline.reuse_skip(work, media, params)
                        if skip:
                            options["skip"] = skip
                            j.log(f"从断点继续（SKIP={skip}）")

                        def on_stage_run(step, label, _on_stage=on_stage):
                            _on_stage(step, label)
                            done = pipeline.completed_before_stage(step, label, work)
                            pipeline.record_stage(work, media, params, done)
                        base_job_name = str(j.title or Path(j.media_path).stem).strip()
                        if audio_only and base_job_name and "语音" not in base_job_name:
                            base_job_name = f"{base_job_name}（仅语音）"
                        prev_job_env = os.environ.get("LECTURE_API_JOB")
                        os.environ["LECTURE_API_JOB"] = base_job_name[:120]
                        try:
                            pdf = pipeline.run_notes(j.media_path, work,
                                                     j.params.get("backend") or "local",
                                                     j.cancel_event, j.log,
                                                     on_stage_run, **options)
                        finally:
                            if prev_job_env is None:
                                os.environ.pop("LECTURE_API_JOB", None)
                            else:
                                os.environ["LECTURE_API_JOB"] = prev_job_env
                        pipeline.record_stage(work, media, params, 7)
                    finally:
                        _PIPELINE_LOCK.release()
                    j.log(f"讲义已生成：{pdf}")
                if not j.cancel_event.is_set():
                    cloud_sync.auto_publish_notes(work, pdf, on_log=j.log)
                j.progress = 1.0
                if audio_only:
                    pipeline.export_transcript(work)
                if j.params.get("edition") and not audio_only:
                    from .editions import export_personal
                    export_personal(work, j.params["edition"], j.log)
                if audio_only or not j.params.get("summarize"):
                    j.status, j.stage, j.progress = "done", "done", 1.0
                    j.finished = time.time()
                    j.log(f"任务完成，总耗时 {fmt_dur(j.finished - j.started)}", "done")
                    return
                # 总结直接用流水线的转写（Qwen3-ASR + 板书上下文）
                transcript = pipeline.transcript_from_asr(j.out_dir / "work")
                if transcript is None:
                    j.log("流水线没有可用的 asr.json，改用 Qwen3-ASR 转写", "warn")

            # 1) 抽音频 ------------------------------------------------------
            wav = j.out_dir / "audio.wav"
            tj = j.out_dir / "transcript.json"
            if transcript is None and not (tj.exists() and tj.stat().st_size > 2):
                for cand_dir in (j.out_dir, Path(j.media_path).parent):
                    reused = pipeline.transcript_from_asr(cand_dir)
                    if reused is not None:
                        transcript = reused
                        j.log(f"复用已有转写 {cand_dir / 'asr.json'}，跳过重复转写")
                        break
            if transcript is not None:
                tj.write_text(json.dumps(transcript, ensure_ascii=False, indent=1), "utf-8")
            elif not (tj.exists() and tj.stat().st_size > 2):
                if wav.exists() and wav.stat().st_size > 44:
                    j.log("audio.wav 已存在，跳过抽取（断点续传）")
                else:
                    set_stage("extracting")
                    transcribe.extract_audio(j.media_path, wav, on_log=j.log)

            # 2) 本地转写 ----------------------------------------------------
            if transcript is not None:
                pass
            elif tj.exists() and tj.stat().st_size > 2:
                j.log("transcript.json 已存在，跳过转写（断点续传）")
                transcript = json.loads(tj.read_text(encoding="utf-8"))
            else:
                set_stage("transcribing", 0.0)

                transcript = transcribe.transcribe(
                    wav, asr_cfg, lang, cancel=j.cancel_event, on_log=j.log, on_live=j.live)
                tj.write_text(json.dumps(transcript, ensure_ascii=False, indent=1), "utf-8")

            # 副产物：srt / txt
            (j.out_dir / "transcript.srt").write_text(build_srt(transcript["segments"]), "utf-8")
            (j.out_dir / "transcript.txt").write_text(build_txt(transcript["segments"]), "utf-8")
            j.log(f"已生成 transcript.srt / transcript.txt（语言 {transcript.get('language')}，"
                  f"时长 {fmt_dur(transcript.get('duration') or 0)}）")

            if j.cancel_event.is_set():
                raise transcribe.CancelledError("已取消")

            if j.params.get("mode") != "notes":
                transcribe.require_speech(transcript)

            # 3) GLM 总结 ----------------------------------------------------
            j.eta = 0.0  # 转写结束，切到总结阶段的估算
            set_stage("summarizing", 0.0)
            blocks_dir = j.out_dir / "blocks"

            prog_state = {"last_p": 0.0, "last_t": time.time()}

            def on_prog(p):  # 0.85 map + 0.15 reduce
                p = max(0.0, min(p, 1.0))
                j.progress = p
                # 按进度增量速率估算剩余时间
                now = time.time()
                dp = p - prog_state["last_p"]
                if dp >= 0.02 and p < 1.0:
                    rate = dp / max(now - prog_state["last_t"], 1e-6)
                    j.eta = max(0.0, (1.0 - p) / max(rate, 1e-9))
                    prog_state["last_p"], prog_state["last_t"] = p, now

            stop_llm = lambda: None  # noqa: E731
            raw_provider = str((cfg.get("llm") or {}).get("provider", "auto")).strip().lower()
            if raw_provider == "auto" and pipeline.is_local_url(llm_cfg.get("base_url", "")):
                if not pipeline._llm_healthy(llm_cfg.get("base_url", "")):
                    fb = summarize.repo_api_llm_cfg(llm_cfg)
                    if fb is not None:
                        llm_cfg = fb
                        j.log(f"未配置客户端云端密钥且本地大模型未运行，自动复用仓库文本模型（{llm_cfg.get('model')}）")
            if pipeline.is_local_url(llm_cfg.get("base_url", "")):
                stop_llm = pipeline.ensure_local_llm(llm_cfg["base_url"], j.out_dir / "logs", j.log)
            try:
                summary, _blocks = summarize.summarize_transcript(
                    transcript["segments"], j.title, transcript.get("duration") or 0.0,
                    style, llm_cfg, blocks_dir, cancel=j.cancel_event,
                    on_log=j.log, on_progress=on_prog, extra_request=extra)
            finally:
                stop_llm()
            (j.out_dir / "summary.md").write_text(summary, "utf-8")
            j.log("总结已写入 summary.md")
            style_names = {"course": "课程笔记", "meeting": "会议纪要",
                           "general": "内容总结", "lecture_tech": "技术讲座"}
            summary_pdf.build_summary_pdf(
                summary,
                j.out_dir,
                title=j.title or "课堂纯语音总结",
                model=str(llm_cfg.get("_resolved_model") or llm_cfg.get("model") or ""),
                duration_text=fmt_dur(transcript.get("duration") or 0.0),
                style_label=style_names.get(style, ""),
                on_log=j.log,
            )

            # 4) 完成 --------------------------------------------------------
            j.status, j.stage, j.progress = "done", "done", 1.0
            j.eta = 0.0
            j.finished = time.time()
            j.log(f"任务完成，总耗时 {fmt_dur(j.finished - j.started)}", "done")
        except transcribe.CancelledError:
            j.status, j.stage, j.error = "cancelled", "cancelled", "已取消"
            j.finished = time.time()
            j.eta = 0.0
            j.log("任务已取消", "warn")
        except Exception as e:
            j.status, j.stage = "error", "error"
            j.error = str(e) or e.__class__.__name__
            j.finished = time.time()
            j.eta = 0.0
            j.log(f"出错: {j.error}", "error")
            j.log(traceback.format_exc(limit=6), "error")
        finally:
            pipeline.release_idle()      # 接管的 llama-server 在任务结束时一定关掉
            self.persist()
