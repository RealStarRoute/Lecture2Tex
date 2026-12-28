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
import threading
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "steps/06_json_to_tex"))
import json_to_tex as J2T  # noqa: E402
from table_safety import repair_tabular_columns  # noqa: E402
from tex_preamble import render_preamble  # noqa: E402

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import figure_selection as FS  # noqa: E402

DEFAULT_TIMEOUT_S = 1800
DEFAULT_MAX_RESUMES = 3

INITIAL_TASK = (
    "按 AGENTS.md 执行。无需探查目录或生成处理脚本。先读 workspace/evidence/index.txt、workspace/candidate_figures.json 和模板，"
    "按批读取 workspace/evidence/batchNN.txt，每批只读一次，必要时回查 source/ 原文和原图。"
    "将连续证据包按教学逻辑合并为章节。各章文件名从 01.tex 起，首行 % packets: 1-3 标记该章覆盖的包号区间（闭区间），之后只写正文。"
    "最后执行 python3 workspace/assemble.py 自动核查覆盖、拼稿；不要自行重写拼稿脚本，不试编译或重读全文。"
    "专注于数学内容生成、证据查阅、插图判断和 TeX 写作，在 workspace/ 中维护大纲和数学约定，进度由拼稿工具生成，"
    "保留必要的数学推理、Python/SymPy 公式核实和原始板书查看。"
    "关于插图：必须先查看 workspace/candidate_figures.json，并用 read_image 查看候选图片的真实视觉内容"
    "（候选图 >= 5 张时先看 workspace/thumbnails/ 中的缩略图集，不确定时再看原图），"
    "由图确定角度、空间位置、受力方向、装置连接、函数趋势的题目保留完整题图；排除装饰、重复、截断图和孤立公式。"
    "删旁白、课外扩展、复述和单独过渡句。短式随文，连续计算串成等式链，仅重点和长式居中。"
    "题干只写一次，保留全部小问、知识点、条件、每步推导依据、不同解法和验算。"
    "将全部候选图的取舍决策写入 workspace/selected_figures.json，正文中仅用 %%FIGk%% 占位符插入选中图片，"
    "严禁自行编写 \\includegraphics、\\begin{figure} 或 \\begin{minipage}；"
    "workspace/reference_crops.json 仅供 read_image 核对板书与公式，严禁作为插图嵌入，但不得丢弃其中的重要数学内容。"
    "关于结构：严禁生成任何分节小结、章节总结、全讲小结、课程总结、知识点汇总、核心结论回顾或重复性概括段落，"
    "完成每节最后一个定义、定理、证明、例题或教师讲授内容后自然结束。"
    "关于收尾：组装完整的 output/notes.tex 并确认 TeX 完整后及时结束；严禁反复调用 pdftotext/pdfinfo 逐页检查版面，"
    "严禁为消除普通 Overfull/Underfull 警告反复修改讲义，仅在遇到真正编译错误时定向修复（正式 PDF 编译与基础排版检查由后续程序统一执行）。"
)

RESUME_TASK = (
    "请从当前断点继续完成剩余讲义生成任务：运行 python3 workspace/assemble.py --status 查看缺包，核对大纲、符号与选图，最后运行 python3 workspace/assemble.py，"
    "不要重复生成已完成章节，每次写 1~2 节到 workspace/sections/，保留必要的数学推理与公式核实。"
    "继续严格遵守：必须用 read_image 查看候选图并在 workspace/selected_figures.json 记录全部候选图去向，正文中仅用 %%FIGk%% 占位符（严禁手写 \\includegraphics/\\begin{figure}/\\begin{minipage}）；"
    "严禁生成任何分节小结、全讲小结、知识点汇总或重复性概括段落。"
    "全部完成后组装完整的 output/notes.tex 并确认完整后及时结束；严禁反复调用 pdftotext/pdfinfo 逐页检查版面或为普通 Overfull/Underfull 警告反复改稿。"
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


def build_evidence_packets(source: pathlib.Path, workspace: pathlib.Path) -> None:
    """Preserve every fused block in order. Always leave original evidence available."""
    sections = json.loads((source / "fuse.json").read_text(encoding="utf-8")).get("sections", [])
    folder = workspace / "evidence"
    folder.mkdir(exist_ok=True)
    batches, group, size = [], [], 0
    index = ["按原顺序逐包阅读。每行依次为块号、秒、类型、来源、正文。标题为自动提取，仅作定位。"]
    for number, section in enumerate(sections, 1):
        blocks = section.get("blocks") or []
        rows = []
        for i, block in enumerate(blocks, 1):
            src = block.get("src") or block.get("sources", [])
            text = block.get("text", "")
            if block.get("kind") == "figure" or not text:
                text = json.dumps(block, ensure_ascii=False, separators=(",", ":"))
            rows.append(f"{i}\t{block.get('t', '?')}\t{block.get('kind', '?')}\t{src}\t{text}")
        name = f"{number:03d}.txt"
        boards = section.get("boards", [])
        header = (f"第{number}包 {section.get('title', '')} "
                  f"{section.get('t_start', '?')}–{section.get('t_end', '?')}秒")
        packet = "\n".join([header, f"板书 {boards}", *rows])+"\n"
        (folder / name).write_text(packet, encoding="utf-8")
        if group and size + len(packet) > 6200:
            batches.append(group)
            group, size = [], 0
        group.append(packet)
        size += len(packet)
        index.append(f"batch{len(batches)+1:02d} {name} {header.replace(chr(10),' ').replace(chr(13),' ')} 共{len(rows)}块，公式{sum(b.get('kind') == 'formula' for b in blocks)}")
    if group:
        batches.append(group)
    for i, batch in enumerate(batches, 1):
        (folder / f"batch{i:02d}.txt").write_text("\n".join(batch), encoding="utf-8")
    (folder / "index.txt").write_text("\n".join(index)+"\n", encoding="utf-8")


class DraftTimeline:
    """Measure observed drafting milestones without retaining filenames, prompts or commands."""
    def __init__(self, root):
        self.root = root
        self.seen = set()
        self.events = []
        self.stop = threading.Event()

    def sample(self):
        try:
            paths = list((self.root / "workspace/sections").glob("*"))
            paths.extend(self.root / path for path in ("workspace/outline.md", "output/notes.tex"))
            for p in paths:
                if p in self.seen or not p.is_file() or not p.stat().st_size:
                    continue
                self.seen.add(p)
                stage = "section" if p.parent.name == "sections" else p.stem
                self.events.append({"stage": stage, "elapsed_s": round(time.monotonic()-self.start, 2)})
        except OSError:
            pass  # Atomic file replacements must not interrupt generation.

    def watch(self):
        while not self.stop.wait(1):
            self.sample()

    def __enter__(self):
        self.start = time.monotonic()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.sample()


def prepare_dsh_workspace(
    lecture_dir: pathlib.Path,
    dsh_work: pathlib.Path,
    *,
    include_agent_files: bool = True,
    require_agent_files: bool = False,
) -> pathlib.Path:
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

    build_evidence_packets(src_out, ws_out)
    # 始终更新模板与 AGENTS.md（含联动阅读时间戳宏 TS_MACROS）
    preamble = render_preamble(
        title=J2T._esc_text(lecture_dir.name),
        author="",
        provenance="Lecture2Tex DSH Agent",
        ts_macros=J2T.TS_MACROS,
        extra_lines=(r"\graphicspath{{../source/pictures/}{../source/}}",),
    )
    (tpl_out / "preamble.tex").write_text(preamble, encoding="utf-8")
    if include_agent_files:
        for src_name, dst_path in (
            ("AGENTS.md", dsh_work / "AGENTS.md"),
            ("assemble_sections.py", ws_out / "assemble.py"),
        ):
            src_path = HERE / src_name
            if src_path.is_file():
                shutil.copy2(src_path, dst_path)
            elif require_agent_files:
                raise FileNotFoundError(f"找不到 DSH 工作区所需文件：{src_path}")

    # 复用④⑤阶段结果分离「正式候选教学插图」与「辅助板书证据」，并按数量自动生成缩略图集
    candidates, ref_crops = FS.collect_candidate_figures(lecture_dir)
    thumb_sheets = FS.build_thumbnail_sheets(candidates, lecture_dir, ws_out / "thumbnails")
    cand_doc = {
        "total": len(candidates),
        "inspection_strategy": (
            "skip" if len(candidates) == 0
            else "individual" if len(candidates) <= 4
            else "thumbnail_sheets_then_zoom"
        ),
        "thumbnail_sheets": [f"workspace/thumbnails/{s}" for s in thumb_sheets],
        "figures": candidates,
    }
    (ws_out / "candidate_figures.json").write_text(
        json.dumps(cand_doc, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (ws_out / "reference_crops.json").write_text(
        json.dumps({"total": len(ref_crops), "note": "仅供 read_image 核对公式/板书，严禁嵌入讲义正文", "crops": ref_crops}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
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


def _recover_stalled_tail(marked, raw, speech, clock, mode):
    """Retry a collapsed final chapter only with two independent slide times.

    Re-align the unmodified prose after each slide within its own audio window.
    Accept only timestamp changes and only when the next section actually stalls.
    """
    if mode != "copy":
        return marked
    def seconds(label):
        total = 0
        for value in label.split(":"):
            total = 60*total + int(value)
        return total

    clock_re = r"(?:\d+:)?[0-5]?\d:[0-5]\d"
    stamp = re.compile(r"\\tsmarkcopy\{("+clock_re+r")\}")
    slide = re.compile(r"\\tstamp\{("+clock_re+r")\}\{图 · \1 · figure:fig\\?_\d+\}")
    section = re.compile(r"(?m)^\\section\*?\{")
    # Do not infer time from a single illustration or from a repeated panel.
    def boundaries(text):
        last = list(section.finditer(text))
        if not last:
            return []
        found = []
        for match in slide.finditer(text, last[-1].start()):
            t = seconds(match[1])
            if found and found[-1][0] == t:
                found.pop()
            found.append((t, match.end()))
        out = []
        for i,(t, start) in enumerate(found):
            end = found[i+1][1] if i+1<len(found) else len(text)
            heading = re.search(r"(?m)^\\subsection\*?\{", text[start:end])
            if heading:
                out.append((t, start+heading.start()))
        return out

    bounds = boundaries(marked)
    if len(bounds)<2 or any(b[0]-a[0]<90 for a,b in zip(bounds,bounds[1:])):
        return marked
    if not speech or not 20 <= speech[-1]["start"]-bounds[-1][0] <= 600:
        return marked
    previous = [seconds(x) for x in stamp.findall(marked[:bounds[0][1]])]
    if len(previous)<10 or previous[-1]-previous[-10]>10:
        return marked
    original = boundaries(raw)
    if [t for t,_ in original] != [t for t,_ in bounds]:
        return marked
    revised = [marked[:bounds[0][1]]]
    for i,(t,start) in enumerate(bounds):
        stop = bounds[i+1][1] if i+1<len(bounds) else len(marked)
        upper = bounds[i+1][0] if i+1<len(bounds) else speech[-1]["start"]+1
        segment = marked[start:stop]
        times = [seconds(x) for x in stamp.findall(segment)]
        if len(times)<3 or times[-1] > t-90:
            return marked
        window = [s for s in speech if t <= s["start"] < upper]
        if len(window)<3 or window[0]["start"]-t>30:
            return marked
        chunk = raw[original[i][1]:original[i+1][1] if i+1<len(original) else None]
        fresh = J2T.add_sentence_marks(chunk, {"label":"dsh","speech":window}, clock=clock,mode=mode)
        if stamp.sub("",fresh) != stamp.sub("",segment):
            return marked
        revised.append(fresh)
    # A worked example before the first slide may be stuck as well. Its
    # question isn't spoken prose for the aligner. Locate it only when two
    # distinct count+classifier pairs recur in a unique short window.
    def example_start(body, end):
        headings = list(re.finditer(r"(?m)^\\subsection\*?\{",body[:end]))
        if not headings:
            return None
        start = headings[-1].start()
        intro = body[start:end]
        problem = re.search(r"\\begin\{example\}(.{1,900}?)\\end\{example\}",intro,re.S)
        if not problem:
            return None
        pairs = re.findall(r"\\\(([2-9])\\\)\s*([排张个行列次枚组颗根页种台份])",problem[1])
        if len(set(pairs))<2:
            return None
        table = str.maketrans("二三四五六七八九两","234567892")
        cues = {d+u for d,u in pairs}
        matches = []
        for j,row in enumerate(speech):
            if not previous[-1]+20 <= row["start"] < bounds[0][0]-30:
                continue
            def used(s):
                return set(re.findall(r"(?<![0-9十百千万点.])[2-9][排张个行列次枚组颗根页种台份]",s.translate(table))) & cues
            found = used(row["text"])
            if not found:
                continue
            for other in speech[j+1:j+4]:
                if other["start"]-row["start"]<=20:
                    found.update(used(other["text"]))
            if len(found)>=2:
                matches.append(row["start"])
        if not matches or matches[-1]-matches[0]>20:
            return None
        return start,matches[0]

    raw_example = example_start(raw,original[0][1])
    marked_example = example_start(marked,bounds[0][1])
    if raw_example and marked_example and raw_example[1]==marked_example[1]:
        pos,lo = marked_example
        prefix = marked[pos:bounds[0][1]]
        times = [seconds(x) for x in stamp.findall(prefix)]
        if times and max(times)-min(times)<=10:
            window = [s for s in speech if lo<=s["start"]<bounds[0][0]]
            piece = raw[raw_example[0]:original[0][1]]
            fresh = J2T.add_sentence_marks(piece, {"label":"dsh","speech":window}, clock=clock,mode=mode)
            if stamp.sub("",fresh)==stamp.sub("",prefix):
                revised[0] = marked[:pos]+fresh
    return "".join(revised)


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

    # 跳过文档开头前置结构块（\maketitle / \tableofcontents / \thispagestyle / \newpage 等），
    # 确保时间戳严格从首个教学章节或实际正文开始注入，绝不误包裹文档结构命令。
    m_first_sec = re.search(r"(?m)^\s*\\(?:part|chapter|section|subsection)\*?\{", body)
    if m_first_sec:
        front_matter = body[:m_first_sec.start()]
        teaching_body = body[m_first_sec.start():]
    else:
        front_matter = ""
        teaching_body = body

    marked_teaching = J2T.add_sentence_marks(
        teaching_body,
        {"label": "dsh", "speech": speech_rows},
        clock=_fmt_clock,
        mode=mark_mode,
    )
    marked_teaching = _recover_stalled_tail(marked_teaching, teaching_body, speech_rows, _fmt_clock, mark_mode)
    marked_body = front_matter + marked_teaching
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


def _ensure_tikz_package(tex: str) -> tuple[str, bool]:
    """若渲染后的正文包含 tikzpicture 且导言区尚未加载 tikz，则自动补入 \\usepackage{tikz}。"""
    if r"\begin{tikzpicture}" not in tex:
        return tex, False
    m_beg = re.search(r"\\begin\{document\}", tex)
    if not m_beg:
        return tex, False
    preamble = tex[:m_beg.start()]
    if re.search(r"\\usepackage(?:\[[^\]]*\])?\{[^}]*\btikz\b", preamble):
        return tex, False
    return preamble.rstrip() + "\n\\usepackage{tikz}\n" + tex[m_beg.start():], True


_BRIEF_WORDS = (
    ("由此可以得到", "由此得"), ("由上面的推导可知", "故"),
    ("根据上述分析可知", "故"), ("由此可以看出", "可见"),
    ("将其代入上式可以得到", "代回上式得"), ("把两点坐标分别代入轨迹方程", "两点代入轨迹方程"),
    ("在这种情况下", "此时"), ("在此条件下", "此时"),
    ("分别代入上述公式", "分别代入"), ("写成如下形式", "写为"),
    ("可以表示为", "可写为"), ("可以写成", "可写为"),
    ("对时间求导得两个方向的速度分量", "对时间求导"),
    ("的物理意义是", "的含义是"), ("把各时间元内的路程元叠加，得到", "积分得"),
    ("计算，代入上下限得", "代入上下限得"), ("这就是所求的积分形式。", ""),
    ("这就是我们所要证明的结论。", ""), ("这也是本题所要求的结果。", ""),
    ("将上面两式联立起来", "联立两式"), ("将以上各式代入并整理", "代入整理"),
    ("在前面已经得到", "前已得"), ("两种方法最终都归结为同一个积分。", "两法积分相同。"),
)


def _tight_prose(line):
    # Leave quotations, formula contents and labels byte-identical.
    if any(c in line for c in "？?“”「」%$") or re.search(
            r"\\(?:begin|end|item|(?:sub)*section|paragraph|label|text|verb|newcommand|def)\b",line):
        return line
    parts = re.split(r"(\\\(.*?\\\)|\\\[.*?\\\])", line)
    for i in range(0,len(parts),2):
        if any(c in parts[i] for c in "\\{}"):
            continue
        for old,new in _BRIEF_WORDS:
            parts[i] = parts[i].replace(old,new)
    return "".join(parts)


def concise_lecture(tex: str) -> str:
    """Only shorten presentation cues, before generating reading anchors."""
    head, sep, body = tex.partition(r"\begin{document}")
    if not sep:
        return tex
    # Do not rewrite examples, proofs, quoted speech, comments or formula lines.
    depth = 0
    lines = body.splitlines(keepends=True)
    cue = re.compile(r"^([ \t]*)(?:在这里需要特别指出的是，|值得注意的是，|需要强调的是，|我们可以看到，|从上面的推导可以看出，|也就是说，|课堂上老师指出，|在这里我们可以看到，)+(?=[一-鿿])")
    # Whole, bounded sentences only. Never remove an explanation attached to a cue.
    aside = re.compile(
        r"(?:^|(?<=。))(?:"
        r"(?:这一|这个|该)(?:知识点|部分)(?:目前|暂时)?不要求(?:大家)?掌握"
        r"(?:，只需(?:要)?(?:了解|知道)(?:存在|有)?这样(?:一种|的)?(?:直观)?(?:理解方式|看法|理解))?"
        r"|(?:这[一里]|以上|下面)(?:点|部分|内容)?(?:我们)?(?:就)?不再(?:重复|赘述|展开)(?:了|讨论|介绍)?"
        r"|(?:好[了的]，)?(?:接下来|下面)(?:就)?(?:让)?我们(?:再)?(?:来看|看一下|进入)(?:下一个问题|下一部分|下一道题)"
        r")。")
    for i, line in enumerate(lines):
        visible = re.split(r"(?<!\\)%", line)[0]
        if not depth and not any(c in line for c in "？?“”「」"):
            if visible == line:
                lines[i] = _tight_prose(cue.sub(r"\1", aside.sub("", line)))
        depth = max(0, depth + len(re.findall(r"\\(?:begin\{|\[|\()", visible))
                    - len(re.findall(r"\\(?:end\{|\]|\))", visible)))
    body = "".join(lines)
    active = re.sub(r"(?m)(?<!\\)%.*", "", body)
    sections = len(re.findall(r"\\section\s*\{", active))
    subs = len(re.findall(r"\\subsection\s*\{", active))
    if (sections or subs) and r"\tableofcontents" not in active:
        level = 2 if sections < 2 or sections + subs <= 14 else 1
        toc = (r"\begingroup\setcounter{tocdepth}{" + str(level)
               + r"}\small\tableofcontents\endgroup\medskip" + "\n")
        title = re.search(r"(?m)^[ \t]*\\maketitle\b", body)
        pos = title.end() if title else 0
        body = body[:pos] + "\n" + toc + body[pos:]
    if "% jixue:dense" not in head:
        head += "\n% jixue:dense\n"
    return head + sep + body


def separate_heading_prose(tex: str, *, fragment=False) -> str:
    """将行内标题和紧随的正文分成两个可定位的源行，不在 TeX 中另起一段。"""
    pre, start, rest = tex.partition(r"\begin{document}")
    if fragment and not start:
        pre, rest = "", tex
    if (not fragment and not start) or re.search(r"\\begin\{(?:verbatim\*?|Verbatim|lstlisting|minted)\}",rest):
        return tex
    body, stop, tail = rest.partition(r"\end{document}")
    # 只认首行可完整解析的标题。保留 \label 的绑定、原本独占一行的标题和注释。
    heading = re.compile(
        r"(?m)^([ \t]*\\(?:paragraph|(?:sub){0,2}section)\*?[ \t]*"
        r"\{(?:[^{}%\r\n\\]|\\[^\r\n]|\{[^{}%\r\n]*\})+\}"
        r"(?:[ \t]*\\label\{[A-Za-z0-9:_.-]+\})?)[ \t]*"
        r"(?=(?:[一-鿿A-Za-z0-9]|\\(?:tsmarkcopy|tsmark|textbf|emph)\{)[^\r\n]{5,})")
    return pre + start + heading.sub(r"\1\n", body) + stop + tail


def finalize_dsh_tex(
    raw_tex: str,
    lecture_dir: pathlib.Path,
    dsh_work: pathlib.Path,
    *,
    mark_mode: str = "copy",
) -> tuple[str, dict[str, Any]]:
    """统一执行 DSH 成稿的无损后处理与原有⑥阶段排版复用：

    顺序：路径重写 → table_safety → figure_selection/figure_render(append_unused=False) + figure_numbering
         → tikz 宏包补齐 → 联动阅读时间戳注入。
    """
    tex = concise_lecture(rewrite_tex_for_lecture_dir(raw_tex))
    tex = repair_tabular_columns(tex)

    candidates, _ = FS.collect_candidate_figures(lecture_dir)
    selected_path = dsh_work / "workspace/selected_figures.json"
    tex, fig_report = FS.render_dsh_figures_in_tex(tex, candidates, selected_path, lecture_dir)

    tex, tikz_injected = _ensure_tikz_package(tex)
    tex, ts_count = inject_linked_timestamps(tex, lecture_dir, mark_mode=mark_mode)
    tex = separate_heading_prose(tex)

    report = {
        "figure_report": fig_report,
        "tikz_package_injected": tikz_injected,
        "linked_timestamps": ts_count,
    }
    return tex, report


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
        "turns": [],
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
            turn = {"call": tele["llm_calls"], "tools": [], "context": i_t+c_t, "output": o_t,
                    "compactions": tele["compaction_count"]}
            tele["turns"].append(turn)
            for blk in ((data.get("message") or {}).get("content") or []):
                if isinstance(blk, dict) and blk.get("type") == "tool-call":
                    tele["tool_calls"] += 1
                    tn = str(blk.get("name") or "unknown")
                    turn["tools"].append(tn)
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

    prepare_start = time.monotonic()
    dsh_work = prepare_dsh_workspace(lecture_dir, lecture_dir / "dsh_work", require_agent_files=True)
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
    timings = []
    last_rc = 1
    attempts = 0
    max_attempts = 1 + max(0, max_resumes)
    feedback_note = ""

    finalized = None
    chapter_stats = None
    if (lecture_dir/"chapter_request.json").is_file():
        from chapter_writer import schedule
        chapter_stats = schedule(sys.modules[__name__], lecture_dir, dsh_work,
                                 lambda task: build_dsh_command(dsh_bin, patch_file, task),
                                 env, timeout_s, max_resumes)
        attempts = chapter_stats["attempts"]
        last_rc = 0
    while chapter_stats is None and attempts < max_attempts:
        finalized = None  # A resumed writer may change both TeX and figure choices.
        attempts += 1
        remaining = max(60, int(timeout_s - (time.monotonic() - t_start)))
        task_text = (RESUME_TASK + feedback_note) if session_id else INITIAL_TASK
        feedback_note = ""
        cmd = build_dsh_command(dsh_bin, patch_file, task_text, session_id=session_id)
        ev_file = dsh_work / f"dsh_events_attempt{attempts}.ndjson"
        err_file = dsh_work / f"dsh_stderr_attempt{attempts}.log"

        print(f"  🚀 DSH Agent 第 {attempts}/{max_attempts} 轮执行（timeout={remaining}s, resume={'YES' if session_id else 'NO'}）…", flush=True)
        try:
            with DraftTimeline(dsh_work) as timeline, ev_file.open("w", encoding="utf-8") as fout, err_file.open("w", encoding="utf-8") as ferr:
                proc = subprocess.run(
                    cmd, stdout=fout, stderr=ferr, cwd=str(dsh_work), env=env, timeout=remaining, **_subproc_kwargs(),
                )
            last_rc = proc.returncode
        except subprocess.TimeoutExpired:
            last_rc = 124
            print(f"  ⚠️ DSH Agent 第 {attempts} 轮达到超时上限（{remaining}s）", file=sys.stderr, flush=True)

        timings.append({"attempt": attempts, "elapsed_s": round(time.monotonic()-timeline.start, 2),
                        "milestones": timeline.events})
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
            # 组装前检查：若存在已选中但正文中遗漏占位符、或引用了未知占位符，在还有续写额度时反馈给 DSH 修正
            if attempts < max_attempts and session_id:
                try:
                    preflight_start = time.monotonic()
                    checked_tex, chk_rep = finalize_dsh_tex(
                        out_cand.read_text(encoding="utf-8"),
                        lecture_dir,
                        dsh_work,
                        mark_mode=mark_mode,
                    )
                    timings[-1]["preflight_s"] = round(time.monotonic()-preflight_start, 2)
                    fg_chk = chk_rep["figure_report"]
                    missing_sel = fg_chk.get("selected_but_unplaced") or []
                    unk_ph = fg_chk.get("unknown_placeholders") or []
                    if missing_sel or unk_ph:
                        parts = []
                        if missing_sel:
                            parts.append(f"你在 workspace/selected_figures.json 中选中了 {missing_sel}，但 output/notes.tex 中缺少对应的 %%FIGk%% 占位符；请补齐占位符或将其 selected 改为 false")
                        if unk_ph:
                            parts.append(f"output/notes.tex 中出现了不存在的占位符编号 {unk_ph}，请修正或删除")
                        feedback_note = "\n\n【组装阶段占位符校验反馈】" + "；".join(parts) + "。"
                        print(f"  🔄 占位符校验发现待修正项，反馈给 DSH 同一会话处理：{parts}", flush=True)
                        continue
                    finalized = checked_tex, chk_rep
                except Exception:
                    pass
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
    tele = chapter_stats if chapter_stats is not None else parse_zstd_telemetry(dsh_home)
    tele.update({
        "session_id": session_id,
        "attempts": attempts,
        "exit_code": last_rc,
        "elapsed_s": elapsed,
        "prepare_s": round(t_start-prepare_start, 2),
        "draft_timeline": timings,
    })
    tele["warnings"] = []
    if chapter_stats is not None:
        timings.extend(dict(chapter=c["chapter"], elapsed_s=sum(a["elapsed_s"] for a in c["attempts"]))
                       for c in tele["chapters"])
    if any(v["compaction_count"] >= 5 for v in (
            [a for c in tele["chapters"] for a in c["attempts"]] if chapter_stats else [tele])):
        tele["warnings"].append("上下文压缩频繁")
    if elapsed >= timeout_s * 0.75:
        tele["warnings"].append("写稿接近时限")
    post_start = time.monotonic()

    out_cand = dsh_work / "output/notes.tex"
    if not out_cand.is_file() or out_cand.stat().st_size <= 200:
        (dsh_work / "dsh_telemetry.json").write_text(json.dumps(tele, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"❌ DSH 未能产出有效的 output/notes.tex（attempts={attempts}, rc={last_rc}）", file=sys.stderr)
        return 1

    # 原子写入目标 notes.tex（路径重写 + table_safety + 原有插图渲染与图号同步 + 联动阅读时间戳）
    rewritten, post_rep = finalized or finalize_dsh_tex(
        out_cand.read_text(encoding="utf-8"),
        lecture_dir,
        dsh_work,
        mark_mode=mark_mode,
    )
    ts_count = int(post_rep["linked_timestamps"])
    fig_rep = post_rep["figure_report"]
    tele["linked_timestamps"] = ts_count
    tele["figure_report"] = fig_rep
    if fig_rep.get("unknown_placeholders"):
        print(f"  ⚠️ 检测到未知图片占位符：{fig_rep['unknown_placeholders']}", file=sys.stderr, flush=True)
    if fig_rep.get("selected_but_unplaced"):
        print(f"  ⚠️ 以下已选中图片未在正文放置占位符（未自动追加）：{fig_rep['selected_but_unplaced']}", file=sys.stderr, flush=True)

    tmp_tex = out_tex.with_suffix(".tex.tmp")
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    tmp_tex.write_text(rewritten, encoding="utf-8")
    tmp_tex.replace(out_tex)

    # 正式 PDF 必须由后续第⑦步基于最终 notes.tex 编译，绝不复用 DSH 内部试编译的旧 PDF
    dsh_pdf = dsh_work / "output/notes.pdf"
    tele["dsh_pdf_exists"] = dsh_pdf.is_file()
    tele["dsh_internal_pdf_ignored"] = True
    if pdf_dir:
        pdf_dir.mkdir(parents=True, exist_ok=True)

    state_doc = {
        "session_id": session_id,
        "attempts": attempts,
        "last_rc": 0,
        "status": "completed",
        "elapsed_s": elapsed,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    tele["reused_preflight"] = finalized is not None
    tele["finalize_s"] = round(time.monotonic()-post_start, 2)
    state_path.write_text(json.dumps(state_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (dsh_work / "dsh_telemetry.json").write_text(json.dumps(tele, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"  ✅ DSH 写稿完成：{out_tex}（{len(rewritten)} 字，插图 {fig_rep.get('placed_count', 0)}/{fig_rep.get('total_candidates', 0)}，"
        f"时间戳 {ts_count} 处，{elapsed}s，calls={tele['llm_calls']}，"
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
