"""云端成品的阅读索引与共享提醒，仅按 PDF 内容摘要关联。"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
import threading
import urllib.request
from pathlib import Path

from . import cloud_sync, config, lecture_alerts, pku_sync, transcribe, vault

_LOCKS = [threading.Lock() for _ in range(32)]
_ASR = threading.Lock()


def _file(digest, kind):
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("无效的 PDF 摘要")
    return config.runtime_dir() / "study" / digest[:2] / f"{digest}.{kind}.json"


def index_pdf(pdf, digest):
    """从 PDF 自带的精确时间注释提取各页起点，不推测无标记的页面。"""
    target = _file(digest, "pages")
    if target.exists():
        return
    pages = []
    for page in pdf:
        links = [item["uri"] for item in page.get_links() if item.get("uri")]
        if not links:
            links = re.findall(r"\[\d{1,3}:\d\d(?::\d\d)?\]", page.get_text())
        for uri in links:
            match = re.search(r"(?<!\d)(?:(\d{1,2}):)?(\d{1,3}):([0-5]\d)(?!\d)", uri or "")
            if match:
                h, m, s = match.groups()
                pages.append([page.number + 1, int(h or 0)*3600 + int(m)*60 + int(s)])
                break
    cloud_sync._atomic_write_json(target, {"pages": pages})


def enrich_catalog(courses):
    enriched = {}
    for cid, course in courses.items():
        if not course.get("lectures"):
            enriched[cid] = course
            continue
        rows = {}
        for key, row in (course.get("lectures") or {}).items():
            digest = row.get("sha256") or ""
            extra = {}
            if re.fullmatch("[0-9a-f]{64}", digest):
                for kind in ("pages", "alerts"):
                    path = _file(digest, kind)
                    if path.is_file():
                        extra.update(vault._load_json(path))
            rows[key] = {**row, **extra}
        enriched[cid] = {**course, "lectures": rows}
    return enriched


def receive_alerts(handler, cfg, digest):
    handler.close_connection = True
    length = handler.headers.get("Content-Length", "")
    if not re.fullmatch("[0-9]{1,5}", length) or not 0 < int(length) <= 16384:
        return handler._json({"error": "提醒大小无效"}, 413)
    courses = cloud_sync.fetch_catalog(cfg).get("courses") or {}
    if not any(row.get("sha256") == digest for course in courses.values()
               for row in (course.get("lectures") or {}).values()):
        return handler._json({"error": "云端讲义不存在"}, 404)
    body = handler._body()
    if not isinstance(body, dict) or not isinstance(body.get("alerts"), list):
        return handler._json({"error": "提醒格式错误"}, 400)
    alerts = lecture_alerts._normalize_alerts(body["alerts"])
    if body["alerts"] and not alerts:
        return handler._json({"error": "提醒内容无效"}, 400)
    target = _file(digest, "alerts")
    with _LOCKS[hash(digest) % len(_LOCKS)]:
        if not target.exists() or (alerts and not vault._load_json(target).get("alerts")):
            cloud_sync._atomic_write_json(target, {"alerts": alerts})
    handler._json({"ok": True})


def prepare(cfg, cid, vid):
    from . import pku_downloader
    with _LOCKS[hash(cid) % len(_LOCKS)]:
        view = pku_sync.build_course_view(cid)
        video = next((v for v in view["videos"] if v["video_id"] == vid), None)
        if not video:
            raise ValueError("实录已变化，请刷新课程")
        cloud = video.get("cloud_lecture") or {}
        local = video.get("local_lecture") or {}
        folder = vault.resolve_lecture_dir(local["id"]) if local else None
        if not cloud and not local.get("has_pdf"):
            raise ValueError("没有匹配的讲义")
        if not folder:
            course = vault.sanitize_course_name(view["local_course"])
            folder, _ = pku_downloader._allocate_lecture_dir(
                course, vid, course_id=cid, date=video["date"], title=video["title"])
        meta = vault._load_json(folder / "pku_meta.json")
        if not meta.get("video_id") and meta.get("pku_course_id", cid) == cid:
            pku_sync.persist_import(folder, {"pku_course_id": cid, "video_id": vid,
                                          "title": video["title"], "date": video["date"]})
        if cloud and (not local.get("has_pdf") or local.get("cloud_copy")):
            digest = cloud["sha256"]
            cached = folder / "cloud.pdf"
            if not cached.exists() or cloud_sync._sha256_file(cached) != digest:
                result = cloud_sync.pull_lecture_pdf(cfg, view["cloud_note"]["remote_course_id"],
                                                     cloud["lecture_key"])
                tmp = folder / ".cloud.pdf.part"
                shutil.copyfile(result["path"], tmp)
                if cloud_sync._sha256_file(tmp) != digest:
                    raise ValueError("云端讲义版本已更新，请刷新后重试")
                tmp.replace(cached)
            cloud_sync._atomic_write_json(folder / "cloud_index.json",
                                          {"sha256": digest, "pages": cloud.get("pages", [])})
        lid = folder.relative_to(vault.vault_root()).as_posix().replace("/", "__")
        alerts = lecture_alerts.get_cached_alerts(folder)
        if alerts is None and "alerts" in cloud and (
                not local.get("has_pdf") or local.get("cloud_copy")):
            alerts = cloud["alerts"]
        return {"id": lid, "course": folder.parent.name, "has_video": bool(vault._find_video(folder)),
                "has_asr": bool(lecture_alerts._load_asr_segments(folder / "asr.json")),
                "alerts": alerts}


def distill(folder, title, cfg, force):
    with _LOCKS[hash(folder) % len(_LOCKS)]:
        cached = lecture_alerts.get_cached_alerts(folder)
        if cached is not None and not force:
            return cached
        source = folder / "asr.json"
        if not source.is_file() or not lecture_alerts._load_asr_segments(source):
            video = vault._find_video(folder)
            if not video:
                raise ValueError("请先下载对应视频")
            with _ASR, tempfile.TemporaryDirectory() as tmp:
                wav = Path(tmp) / "audio.wav"
                transcribe.extract_audio(str(video), wav)
                transcript = transcribe.transcribe(wav, cfg.get("asr") or {}, "auto")
                transcribe.require_speech(transcript)
                cloud_sync._atomic_write_json(source, transcript)
        alerts = lecture_alerts.distill_lecture_alerts(folder, lecture_title=title, cfg=cfg, force=True)
        pdf = vault._find_pdf(folder)
        if pdf and config.gateway_url() and not config.hosted_service():
            digest = cloud_sync._sha256_file(pdf)
            url = config.gateway_url() + "/api/cloud/study/" + digest
            req = urllib.request.Request(url, data=json.dumps({"alerts": alerts}).encode(),
                                         headers={"Content-Type": "application/json"}, method="PUT")
            try:
                with cloud_sync._http_open(req, timeout=12) as response:
                    response.read()
            except OSError:
                print("[cloud] 课堂提醒已保存在本机，云端同步失败", flush=True)
        return alerts
