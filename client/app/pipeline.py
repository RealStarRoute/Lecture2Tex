# -*- coding: utf-8 -*-
"""讲义任务。macOS 和 Windows 用 run_pipeline.py，Linux 用 run.sh。

run.sh 要求视频放在工作目录里（`./run.sh <工作目录> <视频文件名>`），这里给每个任务建
`outputs/<任务id>/work/`，把视频软链进去（不复制几个 GB 的文件）；run.sh 的标准输出逐行
转成任务日志，`═══ N/7 … ═══` 这种阶段行换算成进度。产物：

    work/build/notes.pdf   成稿
    work/notes.tex         TeX 源（含可点击时间戳）
    work/asr.json          转写（Qwen3-ASR，带板书上下文），可直接拿去做总结
"""
from __future__ import annotations

import hashlib
import json
import ntpath
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from . import ondemand
from . import config as cfgmod
from . import usage as usagemod
from .lecture_pdf import find_notes_pdf
from .utils import build_srt, build_txt

#: 仓库根目录（client/ 的上一级）
REPO = Path(__file__).resolve().parent.parent.parent
RUN_SH = REPO / "run.sh"
RUN_PY = REPO / "run_pipeline.py"

_STAGE_RE = re.compile(r"═══\s*(\d)/7\s*(.*?)\s*═══")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
#: run.sh ⑥b 收尾打印 `  内容校验状态：<state>（报告 …）`
_REVIEW_STATE_RE = re.compile(r"内容校验状态[：:]\s*([A-Za-z_]+)")

#: 各步在整条流水线里大致占的时间（data/2 实测量级），用于把「第 N 步」换算成总进度
#: ⑥ 写稿之后还要过 ⑥b（校验/局部纠错）才编译，所以 ⑥ 只占 0.14，剩下的
#: 0.025 由 _REVIEW_WEIGHT 留给 ⑥b，⑦ 从 0.965 起（进度只能单调向前）
_STEP_WEIGHT = {1: 0.30, 2: 0.15, 3: 0.20, 4: 0.08, 5: 0.07, 6: 0.14, 7: 0.03}
_REVIEW_WEIGHT = 0.025
# 两轮 OCR（API + Qwen3-ASR）实际执行序：1 → 3a(首轮) → 2'(ASR) → 3b(终稿) → 4 → 5 → 6 → 7
_TWOPASS_OFFSET = {
    "ocr_pass1": (0.30, 0.08),
    "asr_ctx":   (0.38, 0.15),
    "ocr_final": (0.53, 0.12),
}
#: ⑥b 的两个阶段（run.sh 用 `say "6/7 …"` 打印）：夹在 ⑥ 写稿（止于 0.94）与 ⑦ 编译（始于 0.965）之间
_REVIEW_OFFSET = {
    "内容校验": (0.940, 0.014),
    "局部纠错": (0.954, 0.011),
}

RESULT_FILES = {
    "notes.pdf": "build/notes.pdf",
    "notes.tex": "notes.tex",
    # ⑥b 内容校验报告：确认错误仍会阻止编译，所以有报告不等于成功；
    # 这里只是让结果区能查看/下载报告，不改动成功判定（仍看 notes.pdf）。
    "content_review.md": "content_review.md",
    "content_review.json": "content_review.json",
}

def resolve_result_file(work: Path, name: str) -> Path:
    """将结果键名映射为磁盘路径；notes.pdf 优先返回按日期命名的 build/YYYY-MM-DD*.pdf。"""
    if name == "notes.pdf":
        found = find_notes_pdf(work)
        if found is not None:
            return found
    return work / RESULT_FILES[name]

REVIEW_JSON = "content_review.json"
REVIEW_MD = "content_review.md"


class PipelineError(RuntimeError):
    pass


# ── ⑥b 内容校验报告（只读，不重算结论；判定仍以 run.sh/06b 为准）──────────
#: run.sh 尾部会打印 `内容校验状态：<state>（报告 …）`；这里只做翻译，不改判定
#: run.sh 尾部 `内容校验状态：<state>` 的取值（REVIEW_STATE），下同；客户端只翻译不改判
REVIEW_STATE_LABEL = {
    "pass": "校验通过（未发现共识问题）",
    "reused": "复用已通过的校验报告",
    "patched": "已局部纠错，复查通过后提交",
    "annotated": "已标红生成 PDF（仍有待确认疑点）",
    # 下面这些只说「校验本身怎样」，不推断磁盘上有没有 PDF：
    # CONTENT_REVIEW=0 时有过共识问题也照样编译，由任务状态说明结果。
    "errors": "仍有共识问题（未通过校验）",
    "errors_after_patch": "局部纠错后仍有共识问题",
    "errors_no_rewrite": "只出报告，未自动改稿（仍有共识问题）",
    "patch_refused": "局部纠错被拒，讲义原稿未改动",
    "patch_failed": "局部纠错未能完成",
    "unverified": "未完成模型评审（报告已如实标注未覆盖）",
    "unverified_after_patch": "补丁后复查未完成（未覆盖）",
    "unavailable": "评审端点不可用（报告已如实标注未覆盖）",
    "partial": "评审不完整（有分块没评完，未覆盖）",
    "not_reviewed": "未做模型评审（未覆盖，不算已检查）",
    "failed": "内容校验自身失败",
    "no_notes": "没有可校验的讲义",
    "missing": "本次没有校验报告",
    "unreadable": "校验报告不可读",
    "stale": "旧校验报告（与当前讲义不一致）",
    "skipped": "本次未执行内容校验",
}
#: 默认会阻断编译（run.sh 非 0 退出）的状态；CONTENT_REVIEW=0 降级时不阻断。
#: 注意：这里只表示「默认会拦」，绝不据此断言磁盘上有没有 PDF。
REVIEW_BLOCKING = {
    "errors", "errors_after_patch", "errors_no_rewrite", "patch_refused",
    "patch_failed", "unverified_after_patch", "failed",
}
#: 报告存在也不代表通过：这些状态只说明「没检查完」，绝不显示成成功
REVIEW_UNCOVERED = {"not_reviewed", "unavailable", "partial", "unverified",
                    "unverified_after_patch"}


def _as_dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _as_list(value) -> list:
    return value if isinstance(value, list) else []


def _as_int(value) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return 0


def _short_sha(path: Path) -> str:
    try:
        return _sha256(path)
    except OSError:
        return ""


def read_review(work: Path) -> dict:
    """读取并归纳 ``work/content_review.json``，供任务详情展示。

    **只读**：不改报告、不改成功判定（成功仍看 notes.pdf）。报告与当前 notes.tex
    对不上（旧报告 / 旧任务）时返回 ``state=stale``，UI 不得把它当成这次的结论。
    """
    out: dict = {"state": "missing", "label": REVIEW_STATE_LABEL["missing"],
                 "blocking": False, "stale": False,
                 "annotated": False, "annotated_count": 0,
                 "has_json": False, "has_markdown": False, "committed": False,
                 "partial_commit": False,
                 "errors": 0, "pending": 0, "attempts": 0, "generated_at": "",
                 "scope": "", "covered_lines": 0, "lecture_lines": 0,
                 "reason": "", "review_status": "", "status": ""}
    path = Path(work) / REVIEW_JSON
    out["has_json"] = path.is_file()
    out["has_markdown"] = (Path(work) / REVIEW_MD).is_file()
    if not out["has_json"]:
        return out
    try:
        doc = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        doc = None
    if not isinstance(doc, dict):
        out.update({"state": "unreadable",
                    "label": REVIEW_STATE_LABEL["unreadable"]})
        return out

    # 报告可能被手工改过/版本不符：每个字段都按「不像就当没有」处理，
    # 绝不让畸形 JSON 把任务详情打崩（coverage 是列表、covered_lines 是字符串等）。
    status = str(doc.get("status") or "").strip()
    cov = _as_dict(doc.get("coverage"))
    review_cov = _as_dict(cov.get("review"))
    scope = _as_dict(cov.get("scope"))
    patch = _as_dict(doc.get("patch"))
    notes = _as_dict(doc.get("notes"))
    out.update({
        "repair_rounds": len(_as_list(doc.get("repair_rounds"))),
        "status": status,
        "review_status": str(review_cov.get("status") or "").strip(),
        "scope": str(scope.get("kind") or "").strip(),
        "covered_lines": _as_int(scope.get("covered_lines")),
        "lecture_lines": _as_int(scope.get("lecture_lines")),
        "committed": patch.get("committed") is True,
        "partial_commit": patch.get("partial_commit") is True,
        "errors": len(_as_list(doc.get("confirmed_errors"))),
        "pending": len(_as_list(doc.get("pending"))),
        "attempts": _as_int(doc.get("attempt_count")),
        "generated_at": str(doc.get("generated_at") or ""),
        "reason": str(patch.get("commit_reason") or "")[:400],
    })
    # 报告是否属于**当前**这份 notes.tex：哈希对不上就是旧报告（换稿/续跑前那次）。
    # 没有 notes.tex（还没写稿）也没有可对比的哈希 → 不当成这次的结论。
    current_sha = _short_sha(Path(work) / "notes.tex")
    recorded = str(notes.get("sha256") or "")
    if not current_sha or recorded != current_sha:
        out.update({"state": "stale", "label": REVIEW_STATE_LABEL["stale"],
                    "blocking": False, "stale": True})
        return out
    if status == "pass":
        # 报告说 pass 但评审没完整跑完（缺分块/端点抖动）→ 只能算未覆盖
        state = "pass" if out["review_status"] in ("", "ok") else "partial"
    elif status in ("errors",) + tuple(REVIEW_UNCOVERED):
        state = status
    elif status:
        state = "failed"
    else:
        state = "unreadable"

    ann_path = Path(work) / ".review_annotated.json"
    if state == "errors" and ann_path.is_file():
        try:
            ann_doc = json.loads(ann_path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            ann_doc = None
        if isinstance(ann_doc, dict) and ann_doc.get("notes_sha256") == current_sha:
            ann_cnt = _as_int(ann_doc.get("count"))
            if ann_cnt > 0:
                state = "annotated"
                out["annotated"] = True
                out["annotated_count"] = ann_cnt

    out.update({"state": state,
                "label": REVIEW_STATE_LABEL.get(state, REVIEW_STATE_LABEL["failed"]),
                "blocking": state in REVIEW_BLOCKING})
    return out


def review_error_message(work: Path, state: str = "", rc: int | None = None) -> str:
    """⑥b 阻断时的可读错误：说明卡在哪一步、报告在哪、哪些东西没被覆盖。

    只拼说明，不改判定 —— 是否失败仍由 run.sh 的退出码决定。``state`` 是 run.sh
    打印的 REVIEW_STATE（优先），没有时退回报告自身的 status。
    """
    rep = read_review(work)
    st = (state or "").strip()
    if st in REVIEW_STATE_LABEL:
        label = REVIEW_STATE_LABEL[st]
    else:
        st = rep["state"]
        label = rep["label"] or "内容校验未通过"
    lines = [f"内容校验未通过：{label}"]
    if rc not in (None, 0):
        lines.append(f"（流水线退出码 {rc}）")
    if not rep["has_json"]:
        lines.append("没有找到 content_review.json，详见 logs/content_review.log。")
    else:
        bits = []
        if rep["errors"]:
            bits.append(f"共识问题 {rep['errors']} 条")
        if rep["pending"]:
            bits.append(f"待复核 {rep['pending']} 条")
        if rep["attempts"]:
            bits.append(f"尝试 {rep['attempts']} 次")
        if rep["scope"] == "changed_regions":
            bits.append(f"复查只覆盖改动区域 "
                        f"{rep['covered_lines']}/{rep['lecture_lines']} 行")
        if bits:
            lines.append("；".join(bits) + "。")
        if rep["reason"]:
            lines.append(f"局部纠错：{rep['reason']}。")
        if rep["stale"]:
            lines.append("报告与当前讲义不一致，不能当作本次结论；重试会重新校验。")
        if rep["has_markdown"]:
            lines.append("报告见 content_review.md（任务详情「内容校验报告」可查看）。")
        else:
            lines.append("报告见 content_review.json。")
    # 只承诺能兑现的事：TeX 在不在看磁盘，不看报告怎么说
    if (Path(work) / "notes.tex").is_file():
        lines.append("讲义 TeX 已保留，重试会复用它，只重跑校验/补丁和编译。")
    else:
        lines.append(f"详见 {Path(work) / 'logs'}。")
    return " ".join(lines)


def native_windows_python() -> Path | None:
    """返回可用的 Windows 原生 scinote Python；非 Windows 返回 None。"""
    if os.name != "nt":
        return None
    if ondemand.enabled():
        engine = REPO / "python/python.exe"
        return engine if engine.is_file() else REPO / "desktop/python/python.exe"
    cands: list[Path] = []
    env_py = os.environ.get("L2T_PYTHON", "").strip()
    if env_py:
        cands.append(Path(env_py))
    cands.extend([
        Path(r"D:\venvs\scinote\Scripts\python.exe"),
        Path.home() / "venvs" / "scinote" / "Scripts" / "python.exe",
    ])
    for c in cands:
        if c.is_file():
            return c
    return None


def _native_tools_env(repo_root: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["LECTURE_CLOUD_PUBLISH_IN_CLIENT"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    tools_bin = repo_root / "tools" / "bin"
    if tools_bin.is_dir():
        old_path = env.get("PATH", "")
        if str(tools_bin) not in old_path.split(os.pathsep):
            env["PATH"] = f"{tools_bin}{os.pathsep}{old_path}" if old_path else str(tools_bin)
        tec = tools_bin / ("tectonic.exe" if os.name == "nt" else "tectonic")
        if tec.is_file() and not env.get("TECTONIC"):
            env["TECTONIC"] = str(tec)
    return env


def build_tex_compile_cmd(
    script: Path, tex_path: Path, out_dir: Path, repo_root: Path,
) -> tuple[list[str] | None, dict[str, str], str]:
    """构造本地 TeX→PDF 编译命令：Windows 仅使用原生 Python + tectonic.exe。"""
    script = ondemand.prepare_tex_script(script)
    env = _native_tools_env(repo_root)
    if os.name == "nt":
        native_py = native_windows_python()
        tec_bin = repo_root / "tools" / "bin" / "tectonic.exe"
        has_tectonic = tec_bin.is_file() or bool(shutil.which("tectonic", path=env.get("PATH")))
        if native_py is not None and has_tectonic:
            return [str(native_py), "-u", str(script), str(tex_path), "--outdir", str(out_dir)], env, ""
        return None, env, "未检测到原生 Windows Python（D:\\venvs\\scinote）或 tectonic.exe，无法编译 PDF"
    if sys.platform == "darwin":
        return [sys.executable, "-u", str(script), str(tex_path), "--outdir", str(out_dir)], env, ""
    py = str(Path.home() / "venvs" / "scinote" / "bin" / "python")
    if not Path(py).is_file():
        py = shutil.which("python3") or "python3"
    return [py, "-u", str(script), str(tex_path), "--outdir", str(out_dir)], env, ""


def available(backend: str | None = None) -> tuple[bool, str]:
    if sys.platform == "darwin":
        if backend is not None and backend != "api":
            return False, "Mac 版生成讲义需要云端 API，请选择云端处理。"
        if not cfgmod.gateway_url():
            return False, "未配置记学服务入口，请从 Mac 客户端启动。"
        if ondemand.mac_enabled():
            return True, "首次生成时自动准备本机组件"
        if not RUN_PY.is_file():
            return False, "缺少 run_pipeline.py，请重新安装记学 Mac 客户端。"
        return True, str(RUN_PY)
    if os.name == "nt":
        native_py = native_windows_python()
        if native_py is not None and RUN_PY.is_file():
            return True, str(RUN_PY)
        if not RUN_PY.is_file():
            return False, f"找不到原生主流水线 {RUN_PY}，请从完整 Lecture2TeX 仓库启动客户端"
        return False, "高密度讲义需要 Windows 原生 Python 环境（D:\\venvs\\scinote）"
    if not RUN_SH.is_file():
        return False, f"找不到主流水线 {RUN_SH}，请从完整 Lecture2TeX 仓库启动客户端"
    return True, str(RUN_SH)


def review_kind(label: str) -> str | None:
    """⑥b 的 label → ``verify``（内容校验）/ ``patch``（局部纠错）；不是 ⑥b 返回 None。

    run.sh 用 ``say "6/7 内容校验（分块多路独立评审）"`` 与
    ``say "6/7 按报告做局部纠错（只改错误所在的最小单元）"``，两者都夹在 ⑥ 写稿和
    ⑦ 编译之间。只认这两个关键词，别的 6/7 标签一律按 ⑥ 处理。
    """
    if "局部纠错" in label or "局部补丁" in label:
        return "patch"
    if "内容校验" in label:
        return "verify"
    return None


def review_stage_label(kind: str) -> str:
    """⑥b 在界面上显示的阶段文案（不带 6/7，避免和 ⑥ JSON→TeX 混在一起）。"""
    return "内容校验" if kind == "verify" else "局部纠错"


def stage_progress(step: int, within: float = 0.0, label: str = "") -> float:
    w = max(0.0, min(within, 1.0))
    if step == 3 and "首轮" in label:
        base, span = _TWOPASS_OFFSET["ocr_pass1"]
        return min(1.0, base + span * w)
    if step == 2 and "板书上下文" in label:
        base, span = _TWOPASS_OFFSET["asr_ctx"]
        return min(1.0, base + span * w)
    if step == 3 and "终稿" in label:
        base, span = _TWOPASS_OFFSET["ocr_final"]
        return min(1.0, base + span * w)
    kind = review_kind(label) if step == 6 else None
    if kind:
        base, span = _REVIEW_OFFSET["局部纠错" if kind == "patch" else "内容校验"]
        return min(1.0, base + span * w)
    done = sum(v for k, v in _STEP_WEIGHT.items() if k < step)
    if step > 6:
        done += _REVIEW_WEIGHT          # ⑥b 那一小段：⑦ 只能从它之后开始
    return min(1.0, done + _STEP_WEIGHT.get(step, 0.0) * w)



def completed_before_stage(step: int, label: str = "", work: Path | None = None) -> int:
    """根据当前进入的 (step, label) 准确推算已完成且可安全复用的连续步骤数。

    两轮 OCR 下 `3/7 首轮` 跑在 `2/7 ASR` 之前，此时仅第 1 步完成，绝不能把
    completed 记成 2（否则 ASR 中途失败后 retry 会误带 SKIP=1,2 跳过 ASR）。
    """
    if step <= 1:
        return 0
    if step == 3 and "首轮" in label:
        return 1
    if step == 2:
        return 1
    # ⑥b（内容校验/局部纠错）跑在 ⑥ 写稿之后：TeX 已经生成，重试只需从校验开始，
    # 即 SKIP=1,2,3,4,5,7（跳过写稿，保留 TeX，重跑校验/补丁和编译）
    if step == 6 and review_kind(label):
        return 6
    prev = step - 1
    if (work is not None and prev >= 2
            and (work / "boards.json").is_file()
            and not (work / "asr.json").is_file()):
        return 1
    return prev


def _link_video(media: Path, work: Path) -> str:
    """把视频放进工作目录：软链 → 硬链 → 复制（Windows 盘上软链可能建不了）。"""
    work.mkdir(parents=True, exist_ok=True)
    dst = work / media.name
    if dst.exists() or dst.is_symlink():
        return media.name
    try:
        os.symlink(media, dst)
    except OSError:
        try:
            os.link(media, dst)
        except OSError:
            shutil.copy2(media, dst)
    return media.name


_LLM_PID_RE = re.compile(r"llama-server 就绪（PID (\d+)）")


MANIFEST_NAME = ".pipeline_manifest.json"
#: 每个阶段完成后需要校验的稳定产物（JSON/TeX，不含大目录图片）
_STAGE_ARTIFACTS = {
    1: ("boards.json",),
    2: ("asr.json",),
    3: ("ocr.json",),
    4: ("pictures.json",),
    5: ("fuse.json",),
    # 保持原有语义：只要 notes.tex 在，⑥ 就算完成（旧 manifest 也兼容）。
    # 内容校验是否通过由 run.sh 每次强制检查，不靠 manifest 记账。
    6: ("notes.tex",),
    7: ("notes.tex", "build/notes.pdf"),
}


def _media_fp(media: Path | str | None) -> dict | None:
    if not media:
        return None
    p = Path(media)
    try:
        st = p.stat()
    except OSError:
        return None
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _artifact_hashes(work: Path, completed: int) -> dict[str, str]:
    out: dict[str, str] = {}
    for step in range(1, completed + 1):
        for rel in _required_artifacts(work, step):
            p = work / rel
            if p.is_file():
                out[rel] = _sha256(p)
    return out


def _required_artifacts(work: Path, step: int) -> tuple[str, ...]:
    if step == 7:
        return ("notes.tex", resolve_result_file(work, "notes.pdf").relative_to(work).as_posix())
    if step in (3, 4):
        try:
            boards = json.loads((work / "boards.json").read_text(encoding="utf-8"))
            if boards.get("boards") == []:
                return ()
        except (OSError, ValueError, AttributeError):
            pass
    return _STAGE_ARTIFACTS[step]


def _manifest_matches(manifest: dict, media: Path | str | None,
                      params: dict | None, work: Path | None = None) -> bool:
    if not isinstance(manifest, dict) or _media_fp(media) != manifest.get("video"):
        return False
    old = manifest.get("params") or {}
    p = params or {}
    for k in ("mode", "backend", "input_source"):
        if old.get(k) != p.get(k):
            return False
    if work is not None:
        try:
            completed = int(manifest.get("completed_steps") or 0)
            hashes = manifest.get("hashes")
            if not 0 <= completed <= len(_STAGE_ARTIFACTS) or not isinstance(hashes, dict):
                return False
            for step in range(1, completed + 1):
                for rel in _required_artifacts(work, step):
                    if rel not in hashes:
                        return False
                    p = work / rel
                    if not p.is_file():
                        return False
                    if _sha256(p) != hashes[rel]:
                        # ⑥b 局部纠错按区提交补丁后会更新 notes.tex；只要前 5 步产物哈希一致且存在校验报告，
                        # 视为 notes.tex 已正常演进，不应推翻前面 6 步重跑整板采集。
                        if step == 6 and rel == "notes.tex" and (work / REVIEW_JSON).is_file():
                            continue
                        return False
        except (OSError, TypeError, ValueError):
            return False
    return True


def record_stage(work: Path, media: Path | str | None, params: dict | None,
                 completed_steps: int) -> None:
    """阶段清单：进入下一步前，把上一步标记为已完成。

    manifest 只在同一视频 + 同一 backend/mode 下复用；参数一变就整条重跑。
    """
    try:
        work.mkdir(parents=True, exist_ok=True)
        old = {}
        path = work / MANIFEST_NAME
        if path.is_file():
            try:
                old = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                old = {}
        previous = int(old.get("completed_steps") or 0) if _manifest_matches(old, media, params, work) else 0
        target = min(max(previous, completed_steps), len(_STAGE_ARTIFACTS))
        completed = 0
        for step in range(1, target + 1):
            if any(not (work / rel).is_file() for rel in _required_artifacts(work, step)):
                break
            completed = step
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps({
            "video": _media_fp(media),
            "params": {k: (params or {}).get(k) for k in ("mode", "backend", "input_source")},
            "completed_steps": completed,
            "hashes": _artifact_hashes(work, completed),
            "updated": time.time(),
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        temp.replace(path)
    except OSError:
        pass


def _skip_for_completed(n: int) -> str | None:
    # run.sh 的外部 SKIP：1 采集、2 ASR、3 OCR、4 提图、5 互证、7 TeX、8 PDF
    if n >= 6:
        return "1,2,3,4,5,7"       # TeX 已完成，只编译
    if n == 5:
        return "1,2,3,4,5"         # 互证已完成，只跑 TeX + PDF
    if n == 4:
        return "1,2,3,4"           # 提图已完成，只跑互证 + TeX + PDF
    if n == 3:
        return "1,2,3"             # OCR 已完成，只跑提图及之后
    if n == 2:
        return "1,2"               # ASR 已完成，只跑 OCR 及之后
    if n >= 1:
        return "1"                 # 采集已完成，只跑 ASR 及之后
    return None


def reuse_skip(work: Path, media: Path | str | None = None,
                params: dict | None = None) -> str | None:
    """按阶段清单决定 SKIP；没有可信清单时只允许「TeX 已存在 → 只编译」。"""
    from .vault import writing_failed
    if (work/"asr.json").is_file():
        try:
            transcript = json.loads((work/"asr.json").read_text("utf8"))
            if isinstance(transcript, dict) and transcript.get("segments") == []:
                return None
        except (ValueError, OSError):
            return None
    failed = writing_failed(work)
    path = work / MANIFEST_NAME
    if path.is_file():
        try:
            m = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            m = {}
        if m:
            if not isinstance(m, dict) or type(m.get("completed_steps")) is not int:
                return None
            if not 0 <= m["completed_steps"] <= len(_STAGE_ARTIFACTS):
                return None
            # PDF 总会重新编译，旧版按 notes.pdf 存档而实物按日期命名。
            # 只核验本次实际打算跳过的步骤，缺稿时仍须逐一核对 1–5 的指纹。
            # A width-only failure does not invalidate a complete, fingerprinted manuscript.
            # Never use the relaxed post-review hash match for this recovery path.
            if failed and (work / "build/.quality-failed").is_file() and m["completed_steps"] >= 6:
                try:
                    audit = json.loads((work / "build/pdf_check.json").read_text("utf8"))
                    if (isinstance(audit, dict) and audit.get("severe_overfull_hboxes")
                            and not any(audit.get(k) for k in ("missing_figures", "unresolved_placeholders",
                                "duplicate_figures", "wrapped_structure_commands", "blank_pages", "unexpected_summaries"))
                            and not writing_failed(work, include_layout=False)
                            and isinstance(m.get("hashes"), dict)
                            and m["hashes"].get("notes.tex") == _sha256(work / "notes.tex")):
                        failed = False
                except (OSError, ValueError):
                    pass
            limit = 5 if failed or not (work / "notes.tex").is_file() else 6
            m["completed_steps"] = min(limit, m["completed_steps"])
            if _manifest_matches(m, media, params, work):
                return _skip_for_completed(int(m.get("completed_steps") or 0))
            return None                    # 指纹/哈希不匹配：整条重跑，不猜
    if not failed and (work / "notes.tex").is_file():
        return "1,2,3,4,5,7"
    return None



def _wsl_unc(path: str) -> tuple[str, str] | None:
    drive, tail = ntpath.splitdrive(path)
    parts = drive.replace("\\", "/").strip("/").split("/")
    if len(parts) == 2 and parts[0].lower() in ("wsl.localhost", "wsl$"):
        return parts[1], tail.replace("\\", "/") or "/"
    return None


def _wsl_prefix(repo: Path) -> list[str]:
    if ondemand.enabled():
        raise PipelineError("单文件版只使用 Windows 本地组件，请重试以修复缺失组件")
    repo_unc = _wsl_unc(str(repo))
    distro = repo_unc[0] if repo_unc else os.environ.get("LECTURE_PIPELINE_WSL_DISTRO", "").strip()
    return ["wsl.exe", *(["-d", distro] if distro else []), "--exec"]


def _wsl_path(path: Path, prefix: list[str]) -> str:
    unc = _wsl_unc(str(path))
    if unc:
        if "-d" not in prefix or prefix[2].casefold() != unc[0].casefold():
            raise PipelineError("讲义仓库、输入视频和输出目录必须能由同一个 WSL 发行版访问")
        return unc[1]
    raw = str(path)
    # 标准 Windows 盘符路径（含中文目录如「高等代数」及尚未落盘的 .usage_*.jsonl）
    # 直接转为 /mnt/<drive>/...，避免 wslpath -a 因目标文件不存在或中文编码报错。
    if len(raw) >= 3 and raw[0].isalpha() and raw[1] == ":" and raw[2] in ("\\", "/"):
        return f"/mnt/{raw[0].lower()}/{raw[3:].replace(chr(92), '/')}"
    try:
        result = subprocess.run([*prefix, "wslpath", "-a", "-u", raw],
                                capture_output=True, timeout=15, check=True)
        return result.stdout.decode("utf-8").rstrip("\r\n")
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise PipelineError(f"无法在 WSL 中访问路径：{path}") from exc


def _wsl_unavailable(prefix: list[str]) -> bool:
    try:
        probe = subprocess.run([*prefix, "/bin/true"], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=15,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired):
        return True
    return probe.returncode != 0


def _wsl_environment(env: dict[str, str]) -> None:
    # WSL 默认只继承 WSLENV 中声明的 Windows 变量。保留调用者的其他声明。
    names = ("L2T_IGNORE_REVIEW", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "NO_PROXY", "SKIP", "START_LLM", "ASR_BATCH", "GENTLE_MODE", "SCAN_WORKERS", "FFMPEG_THREADS",
             "LECTURE_API_JOB", "LECTURE_USAGE_DB", "LECTURE_CLOUD_PUBLISH_IN_CLIENT",
             "LECTURE_API_USAGE_LOG", "LECTURE_USAGE_SKIP_SQLITE",
             "DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL", "DEEPSEEK_BATCH_MODEL",
             "L2T_GATEWAY_URL")
    entries = [entry for entry in env.get("WSLENV", "").split(":")
               if entry and entry.split("/")[0] not in names]
    entries.extend(name + "/u" for name in names if name in env)
    env["WSLENV"] = ":".join(entries)


def _usage_receipt(work, run_id, rows):
    """同一队列任务从断点继续时累计各次调用。不写请求内容、错误详情或地址。"""
    if not run_id:
        return
    target = work / "logs" / "generation_usage.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    doc = {"job_id": run_id, "stages": {}, "calls": 0, "unpriced": 0, "estimated_cny": 0}
    if target.is_file():
        try:
            old = json.loads(target.read_text("utf8"))
        except ValueError:
            old = None
        if usagemod.is_generation_receipt(old) and old["job_id"] == run_id:
            doc = old
    # 旧版收据只记次数和费用。续跑保留其费用，但不能把历史 token 缺失写成零消耗。
    for unit in (doc, *doc["stages"].values()):
        unit.setdefault("missing_token_calls", unit["calls"] if "prompt_tokens" not in unit else 0)
        for key in ("prompt_tokens", "completion_tokens", "cached_tokens", "errors"):
            unit.setdefault(key, 0)
    for row in rows:
        count = int(row.get("call_count") or 1)
        amount = row.get("cost_cny")
        stage = doc["stages"].setdefault(row.get("stage") or "其他",
                                         {"calls": 0, "unpriced": 0, "estimated_cny": 0})
        model = str(row.get("model") or "")
        if model and re.fullmatch(r"[\w./+ -]{1,120}", model) and model not in stage.setdefault("models", []):
            stage["models"].append(model)
        for unit in (doc, stage):
            unit["calls"] += count
            # 远端写稿批次按 call_count 记录次数，返回的 token 和费用已是批次合计。
            for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
                unit[key] = unit.get(key, 0) + int(row.get(key) or 0)
            missing = not (row.get("prompt_tokens") or row.get("completion_tokens"))
            unit["missing_token_calls"] = unit.get("missing_token_calls", 0) + (count if missing else 0)
            unit["errors"] = unit.get("errors", 0) + (count if row.get("status") == "error" else 0)
            if amount is None:
                unit["unpriced"] += count
            else:
                unit["estimated_cny"] = round(unit["estimated_cny"] + amount, 6)
    tmp = target.with_suffix("." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), "utf8")
    tmp.replace(target)
    return doc


def report_usage(work, run_id, rows, on_log):
    """追加本阶段的用量并报告累计值。写收据失败不影响讲义交付。"""
    try:
        receipt = _usage_receipt(work, run_id, rows)
    except Exception:
        on_log("用量汇总未写入，请核对用量看板")
        return
    if receipt:
        try:
            report = usagemod.receipt_report(work, receipt)
            on_log(usagemod.receipt_summary(report))
            usagemod.write_receipt_reports(work, report)
        except Exception:
            on_log("成本报告未完整刷新，请以 logs/generation_usage.json 为准")


def _drain_usage_log(path: Path | None, offset: int = 0, *, default_job: str = "", rows=None) -> int:
    """增量读取 WSL 子进程写入的 JSONL 用量日志并入库到宿主机 usage.sqlite3。"""
    if path is None or not path.is_file():
        return offset
    try:
        with path.open("rb") as fh:
            fh.seek(offset)
            chunk = fh.read()
    except OSError:
        return offset
    if not chunk:
        return offset
    nl = chunk.rfind(b"\n")
    if nl < 0:
        return offset
    complete = chunk[:nl + 1]
    new_offset = offset + nl + 1
    for raw in complete.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            item = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            item = None
        if not isinstance(item, dict):
            if rows is not None:
                rows.append({})
            continue
        ts = item.get("created_at")
        if ts is None:
            ts = item.get("time", item.get("ts"))
        if item.get("source") == "dsh_remote" and not isinstance(item.get("usage"), dict):
            item["usage"] = dict(prompt_tokens=item.get("prompt_tokens"),
                                 completion_tokens=item.get("completion_tokens"),
                                 prompt_cache_hit_tokens=item.get("cached_tokens"),
                                 estimated_cost_cny=item.get("cost_cny"), call_count=item.get("calls"))
        row = usagemod.record(
            base_url=str(item.get("base_url") or ""),
            model=str(item.get("model") or ""),
            usage=item.get("usage") if isinstance(item.get("usage"), dict) else {},
            job=str(item.get("job") or default_job or ""),
            stage=str(item.get("stage") or ""),
            latency_ms=item.get("latency_ms"),
            status=str(item.get("status") or "ok"),
            http_status=item.get("http_status"),
            error=str(item.get("error") or ""),
            created_at=ts,
            has_api_key=bool(item.get("has_api_key")),
        )
        if rows is not None and not (row is None and usagemod.should_skip_local(
                str(item.get("base_url") or ""), has_api_key=bool(item.get("has_api_key")))):
            rows.append(row if isinstance(row, dict) else {})
    return new_offset



def run_notes(media_path: str, work: Path, backend: str, cancel, on_log, on_stage,
              keep_llm: bool = False, skip: str | None = None, *, audio_only: bool = False,
              job_name: str | None = None, unblocked_review: bool = False,
              requested_at: float | None = None, usage_job_id: str | None = None,
              resume_failed_compile: bool = False, force_review: bool = False) -> Path:
    """运行讲义流水线并返回成稿 PDF 路径。Mac 版优先离线转写。

    on_stage(step:int, label:str) 在进入每一步时回调。取消时给整个进程组发 SIGINT，
    run.sh 的 trap 会关掉它自己拉起的 llama-server。
    """
    ok, why = available(backend)
    if not ok:
        raise PipelineError(why)
    media = Path(media_path).resolve()
    requested_at = requested_at or time.time()
    components = "audio" if audio_only and ondemand.mac_enabled() else "generate"
    generation_env = ondemand.ensure(components, lambda msg: on_log("准备组件 · " + msg), cancel)
    macos = sys.platform == "darwin"
    env = _native_tools_env(REPO) if macos else dict(os.environ)
    env["LECTURE_CLOUD_PUBLISH_IN_CLIENT"] = "1"
    if macos:
        env.pop("JIXUE_SENSE_DIR", None)
        # 桌面任务只走受管网关，避免终端里的调试端点、开发密钥和跳步选项覆盖本次选择。
        for key in ("DSH_REMOTE_URL", "DSH_WORKER_TOKEN", "TIER2_API", "TIER2_API_KEY",
                    "ASR_API_BASE_URL", "ASR_API_KEY", "IMAGE_API_BASE_URL", "IMAGE_API_KEY",
                    "OPENAI_API_KEY", "OPENAI_BASE_URL", "SKIP", "AUDIO_ONLY"):
            env.pop(key, None)
        env.update(PY=sys.executable, ASR_PY=sys.executable, L2T_CPU_ONLY="1",
                   BOARDSCAN_NVDEC="0", ASR_BACKEND="api", ASR_MODE="filetrans",
                   WRITER_BACKEND="dsh_remote")
    if skip:
        env["SKIP"] = skip

    # 兼容旧客户端启动器留下的 CUDA 路径，防止与独立 ASR 环境冲突。
    if "VIDSUM_ORIG_LD_LIBRARY_PATH" in env:
        orig = env.pop("VIDSUM_ORIG_LD_LIBRARY_PATH")
        if orig:
            env["LD_LIBRARY_PATH"] = orig
        else:
            env.pop("LD_LIBRARY_PATH", None)
    windows = os.name == "nt"
    cfg = cfgmod.load()
    if backend == "api":
        source = cfgmod.notes_api_source(cfg)
        if source is None:
            raise PipelineError("请在客户端设置中填写 API 地址、模型和密钥，然后重试讲义任务")
        if source == "settings":
            llm = cfgmod.llm_settings(cfg)
            env.update(DEEPSEEK_API_KEY=llm["api_key"].strip(),
                       DEEPSEEK_BASE_URL=llm["base_url"].strip(),
                       DEEPSEEK_MODEL=llm["model"].strip())
    usage_jsonl: Path | None = None
    use_win_native = False
    run_root = REPO
    if windows:
        native_py = native_windows_python()
        work_resolved = work.resolve()
        (work_resolved / "logs").mkdir(parents=True, exist_ok=True)
        if native_py is None or not RUN_PY.is_file():
            raise PipelineError("未检测到 Windows 原生 Python（D:\\venvs\\scinote）或 run_pipeline.py，无法启动讲义流水线")
        use_win_native = True
        env.update(_native_tools_env(REPO))
        env.update(generation_env)
        # Filetrans 只影响语音来源。无独显学生端同样并行写章、验收局部修补。
        filetrans = (generation_env.get("ASR_BACKEND") == "api"
                     and generation_env.get("ASR_MODE") == "filetrans")
        if (backend == "api" and not audio_only and (generation_env.get("ASR_BACKEND") == "local" or filetrans)
                and cfgmod.gateway_url() == cfgmod.STUDENT_GATEWAY):
            if env.setdefault("L2T_GPU_ECONOMY", "1") == "1":
                # 终稿同时有 4 路提图，每台设备的模型并发合计不超过 12。
                if not filetrans and "OCR_WORKERS" not in env:
                    # 首轮没有并行提图，可以利用空闲请求槽。显式设置的低并发始终优先。
                    env.setdefault("OCR_PASS1_WORKERS", "10")
                    env.setdefault("OCR_SOLO_WORKERS", "10")
                env.setdefault("OCR_WORKERS", "6" if filetrans else "8")
        cmd = [str(native_py), "-u", str(RUN_PY), str(work_resolved), str(media)]
    elif macos:
        # 传绝对路径，不复制视频。保留 POSIX 独立进程组，取消任务时可一并停止子进程。
        if ondemand.mac_enabled():
            env.update(generation_env)
            if backend == "api" and not audio_only and cfgmod.gateway_url() == cfgmod.STUDENT_GATEWAY:
                env.setdefault("OCR_WORKERS", "6")
                env["L2T_GPU_ECONOMY"] = "1"
            run_root = Path(generation_env["JIXUE_ENGINE"])
        cmd = [sys.executable, "-u", str(run_root / "run_pipeline.py"), str(work.resolve()), str(media), "--TEXapi"]
    else:
        name = _link_video(media, work)
        cmd = ["bash", str(RUN_SH), str(work), name]
    # 启动器或工具环境里的旧任务名不能覆盖当前队列任务。
    if job_name and str(job_name).strip():
        env["LECTURE_API_JOB"] = str(job_name).strip()[:120]
    if windows or macos:
        # 两端均由宿主进程统一入库。Mac 引擎独立展开，不能依赖其中的用户配置目录。
        log_dir = work.resolve() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        usage_jsonl = log_dir / f".usage_{uuid.uuid4().hex[:8]}.jsonl"
        env["LECTURE_API_USAGE_LOG"] = str(usage_jsonl)
        env["LECTURE_USAGE_SKIP_SQLITE"] = "1"
        # 子进程退出后才能收齐实际调用。个人版导出后继续更新同一份报告。
        env["L2T_CLIENT_COST_RECEIPT"] = "1" if usage_job_id else "0"
        env.pop("LECTURE_USAGE_DB", None)
    cmd.append("--OCRlocal" if backend == "local" else "--OCRapi")
    if audio_only:
        cmd.append("--audio-only")
    if backend == "local":
        env.setdefault("START_LLM", "1")
        if keep_llm and not windows:
            # 后面紧接着用本地模型做总结：别让 run.sh 关掉 ⑥ 的 llama-server，省一次
            # 8B 模型加载（~30 s）；接管后由 release_idle() 关，失败/取消时这里直接关
            env["KEEP_LLM"] = "1"
    if cfgmod.gateway_url() == cfgmod.STUDENT_GATEWAY:
        # Never let inherited developer review endpoints override the managed student gateway.
        if backend == "api" and not cfgmod.hosted_service():
            env.pop("TIER2_API", None)
            env.pop("TIER2_API_KEY", None)
        cert = str(cfgmod.GATEWAY_CERT)
        env["SSL_CERT_FILE"] = cert
        env["REQUESTS_CA_BUNDLE"] = cert
        env["NO_PROXY"] = ",".join(filter(None, [env.get("NO_PROXY"), "10.129.246.27"]))
    # 仅本次用户操作有效，不从启动环境继承放行。
    env["L2T_IGNORE_REVIEW"] = "1" if unblocked_review else "0"
    # 主动复审和普通断点续跑使用相同的 SKIP，必须显式传递本次队列任务的意图。
    env["L2T_REVIEW_JOB_ID"] = str(usage_job_id or "")
    env["L2T_FORCE_REVIEW"] = "1" if force_review else "0"
    env["L2T_RESUME_FAILED_COMPILE"] = "1" if (
        resume_failed_compile and usage_job_id and not force_review and not unblocked_review
    ) else "0"
    # 学生端保留纠错与报告，评审结论不作为本地 PDF 的交付条件。
    env["L2T_AUTO_PDF"] = "1"
    env["L2T_PDF_DEADLINE"] = str(requested_at + 2400)
    mode_tag = "通过 Windows 原生运行主流水线" if use_win_native else "运行主流水线"
    if macos:
        asr_label = "本地转写优先" if env.get("JIXUE_SENSE_DIR") else "云端转写"
        mode_tag = f"Mac 本机编译 PDF，{asr_label}，云端写稿和校验"
    on_log(mode_tag + (f"（SKIP={skip}，复用已有阶段）" if skip else "") + ": "
           + " ".join(cmd[1:]))
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if windows and env.get("GENTLE_MODE", "1") != "0":
        creationflags |= getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x4000)
    try:
        proc = subprocess.Popen(cmd, cwd=str(run_root), env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1,
                                encoding="utf-8", errors="replace",
                                start_new_session=not windows,
                                creationflags=creationflags)
    except OSError as exc:
        raise PipelineError(f"无法启动讲义流水线：{exc}") from exc
    usage_lock = threading.Lock()
    usage_rows = []
    usage_state = {"offset": 0}
    default_job_label = env.get("LECTURE_API_JOB", "")

    def sync_usage():
        if usage_jsonl is None:
            return
        with usage_lock:
            usage_state["offset"] = _drain_usage_log(
                usage_jsonl, usage_state["offset"], default_job=default_job_label, rows=usage_rows,
            )

    def stop_group(sig):
        if use_win_native:
            try:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.terminate()
                except Exception:
                    pass
        else:
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass

    def watch():
        # 流水线一步可以几分钟不出声（日志写进 work/logs/），不能等下一行输出才看取消；
        # 同时在 Windows 模式下每秒把子进程写出的 API 用量 JSONL 增量同步进宿主机看板库。
        while proc.poll() is None:
            if cancel.wait(1.0):
                if proc.poll() is None:
                    on_log("取消：通知流水线退出（会关掉它拉起的 llama-server）…")
                    stop_group(signal.SIGINT)
                    try:
                        proc.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        stop_group(9)
                return
            sync_usage()

    llm_pid = 0
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    last_stage = ""
    review_state = ""
    recent_lines: list[str] = []
    try:
        for raw in proc.stdout:
            line = _ANSI_RE.sub("", raw.replace("\0", "").rstrip("\n"))
            if not line.strip():
                continue
            recent_lines.append(line.strip())
            if len(recent_lines) > 12:
                recent_lines.pop(0)
            m = _STAGE_RE.search(line)
            if m:
                last_stage = f"{m.group(1)}/7 {m.group(2)}"
                if m.group(1) == "6" and resolve_result_file(work, "notes.pdf").exists():
                    (work / ".publication-pending").touch()
                sync_usage()
                on_stage(int(m.group(1)), m.group(2))
            m = _REVIEW_STATE_RE.search(line)
            if m:
                review_state = m.group(1)
            m = _LLM_PID_RE.search(line)
            if m:
                llm_pid = int(m.group(1))
            on_log(line)
        rc = proc.wait()
        watcher.join(timeout=5)
    finally:
        sync_usage()
        # 关掉 stdout 管道句柄：正常结束时循环已经读到 EOF，句柄却还开着（长跑的
        # Worker 会一直累积未释放 fd，也刷 ResourceWarning）。只在进程确实结束后
        # 才关 —— 进程还活着时关闭管道会让它吃 SIGPIPE，改变取消/终止语义。
        if proc.stdout is not None and proc.poll() is not None:
            try:
                proc.stdout.close()
            except (OSError, ValueError):
                pass
        if usage_jsonl is not None:
            report_usage(work, usage_job_id, usage_rows, on_log)
            try:
                usage_jsonl.unlink(missing_ok=True)
            except OSError:
                pass
    if not windows and llm_pid and env.get("KEEP_LLM") == "1":
        if cancel.is_set() or rc != 0:
            _kill_pid(llm_pid)
        else:
            adopt_llm(llm_pid)
    if cancel.is_set():
        from .transcribe import CancelledError
        raise CancelledError("已取消")
    pdf = resolve_result_file(work, "notes.pdf")
    if rc in (-signal.SIGTERM, 128 + signal.SIGTERM) or (windows and rc == signal.SIGTERM):
        raise PipelineError(f"讲义流水线被系统终止（SIGTERM），可从已完成阶段继续。日志：{work}/logs/")
    if rc in (-9, 137) or (windows and rc == 9):
        raise PipelineError(f"讲义流水线进程被强制停止（SIGKILL），请检查内存用量后重试。日志：{work}/logs/")
    if rc != 0:
        pending = work / ".writing-incomplete"
        if pending.exists() and last_stage.startswith("6"):
            raise PipelineError(pending.read_text("utf8") + "，详见 " + str(work / "logs"))
        stage = f"（{last_stage}）" if last_stage else ""
        # ⑥b 阻断：别只丢一个退出码，把状态/报告位置/为什么没覆盖讲清楚。
        # 判据必须看「这次实际停在哪」：run.sh 在 CONTENT_REVIEW=0 降级时也会先打印
        # `内容校验状态：errors` 再继续编译，那种情况下的非零退出是 ⑦ 编译失败，
        # 不能算到内容校验头上。所以：
        #   1) 最后进入的是 ⑦ → 一律按编译失败（哪怕状态词是阻断的）；
        #   2) 状态词是阻断的，或最后停在 ⑥b → 按内容校验失败；
        #   3) 其余（更早阶段失败、目录里残留上一轮报告）→ 保持原始退出码说明。
        last_step = 0
        if last_stage:
            head = last_stage.split("/", 1)[0].strip()
            last_step = int(head) if head.isdigit() else 0
        failed_in_review = bool(review_kind(last_stage.partition(" ")[2] if last_stage else ""))
        if last_step < 7 and (review_state in REVIEW_BLOCKING
                              or (not review_state and failed_in_review)):
            raise PipelineError(review_error_message(work, review_state, rc))
        if last_step == 7:
            quality = next((ln for ln in reversed(recent_lines) if "PDF 质检未通过" in ln), "")
            if quality:
                reason = next((ln.lstrip("- ") for ln in recent_lines if "严重横向越界" in ln), quality)
                raise PipelineError(f"PDF 已编译，但排版质检未通过，未发布。{reason}。"
                                    f"请查看 {work / 'build' / 'pdf_check.json'}")
        detail = ""
        for ln in reversed(recent_lines):
            if any(k in ln for k in ("Error", "Exception", "失败", "❌", "校准失败", "找不到", "Traceback")):
                detail = f"（{ln[:160]}）"
                break
        raise PipelineError(f"主流水线退出码 {rc}{stage}{detail}，日志目录：{work}/logs/")
    if not pdf.exists():
        raise PipelineError(f"流水线跑完但没有生成 PDF，详见 {work}/logs/tex_to_pdf.log")
    (work / ".publication-pending").unlink(missing_ok=True)
    return pdf


def transcript_from_asr(work: Path) -> dict | None:
    """把流水线的 asr.json 转成 VidSum 的转写格式（segments: start/end/text）。"""
    import json
    p = work / "asr.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    segs = [{"start": round(float(s["start"]), 3), "end": round(float(s["end"]), 3),
             "text": str(s.get("text", "")).strip()}
            for s in d.get("segments") or [] if str(s.get("text", "")).strip()]
    if not segs:
        return None
    return {"language": d.get("language") or "zh",
            "duration": d.get("duration") or segs[-1]["end"], "segments": segs}


def export_transcript(work: Path) -> None:
    """把主流程已有转写导出为工作台的文本和字幕。"""
    transcript = transcript_from_asr(work)
    if transcript is not None:
        segments = transcript["segments"]
        (work / "transcript.txt").write_text(build_txt(segments), encoding="utf-8")
        (work / "transcript.srt").write_text(build_srt(segments), encoding="utf-8")


# ───────────────────────────────────────────── 本地大模型（总结离线跑）
#: 与 run.sh 的 _ensure_llm 同一套参数（改那边时同步这里）
LLM_HOME = Path(os.environ.get("LLM_HOME", str(Path.home() / "llm")))
LLM_CMD = ["./bin13/llama-b11382/llama-server", "-m", "models/Qwen3-8B-Q4_K_M.gguf",
           "--host", "127.0.0.1", "--port", "8080", "-ngl", "99", "-c", "24576", "-np", "1",
           "-ctk", "q8_0", "-ctv", "q8_0", "-t", "8", "--jinja", "-a", "qwen3-8b"]
LOCAL_LLM_URL = "http://127.0.0.1:8080/v1"


def is_local_url(url: str) -> bool:
    from urllib.parse import urlparse
    return (urlparse(url or "").hostname or "") in ("127.0.0.1", "localhost", "::1")


def _llm_healthy(base_url: str) -> bool:
    import urllib.request
    from urllib.parse import urlparse
    u = urlparse(base_url)
    try:
        with urllib.request.urlopen(f"{u.scheme}://{u.netloc}/health", timeout=2) as r:
            return b"ok" in r.read()
    except Exception:
        return False


_llm_lock = threading.Lock()
_llm_users = 0
_llm_stop = None          # 我们拉起的那个 llama-server 的 stop()；别人开的服务为 None


def _kill_pid(pid: int) -> None:
    import time
    try:
        os.kill(pid, signal.SIGTERM)
        for _ in range(40):
            os.kill(pid, 0)
            time.sleep(0.5)
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def adopt_llm(pid: int) -> None:
    """接管 run.sh（KEEP_LLM=1）留下的 llama-server：之后由我们按引用计数关。"""
    global _llm_stop
    with _llm_lock:
        if _llm_stop is None:
            _llm_stop = lambda: _kill_pid(pid)  # noqa: E731


def release_idle() -> None:
    """没人在用时关掉我们拉起/接管的 llama-server（任务结束时调用，幂等）。"""
    global _llm_stop
    with _llm_lock:
        if _llm_users == 0 and _llm_stop is not None:
            _llm_stop()
            _llm_stop = None


def ensure_local_llm(base_url: str, log_dir: Path, on_log):
    """本地端点没在跑就拉起仓库约定的 llama-server；返回 release()。

    几个任务同时总结时共用一个服务：引用计数归零才关，而且只关自己拉起的那个。
    """
    global _llm_users, _llm_stop
    with _llm_lock:
        if _llm_users == 0 and not _llm_healthy(base_url):
            _llm_stop = _start_local_llm(base_url, log_dir, on_log)
        _llm_users += 1

    def release():
        global _llm_users, _llm_stop
        with _llm_lock:
            _llm_users -= 1
            if _llm_users == 0 and _llm_stop is not None:
                _llm_stop()
                _llm_stop = None
    return release


def _start_local_llm(base_url: str, log_dir: Path, on_log):
    exe = LLM_HOME / LLM_CMD[0]
    if base_url.rstrip("/") != LOCAL_LLM_URL or not exe.exists():
        raise PipelineError(f"本地大模型 {base_url} 没有响应；请先启动它（或在设置中改用云端 API）")
    import time
    log_dir.mkdir(parents=True, exist_ok=True)
    on_log("拉起本地 llama-server（Qwen3-8B）…")
    log = open(log_dir / "llama-server.log", "w")
    proc = subprocess.Popen(LLM_CMD, cwd=str(LLM_HOME), stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)

    def stop():
        if proc.poll() is None:
            on_log("关闭本次拉起的 llama-server")
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
        log.close()

    for _ in range(120):
        if _llm_healthy(base_url):
            on_log("llama-server 已就绪")
            return stop
        if proc.poll() is not None:
            break
        time.sleep(1)
    stop()
    raise PipelineError(f"llama-server 没起来，见 {log_dir / 'llama-server.log'}")
