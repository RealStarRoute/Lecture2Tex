#!/usr/bin/env python3
r"""run_incremental.py —— 按内容指纹决定「哪几步必须重跑」的编排器。

为什么要有它
============
`run.sh` 是「从头跑到尾」。哪怕只改了一句 prompt，也要重跑第①步那种十几分钟
的东西。后果是没人愿意做实验 —— 本项目有一项**已经实测能省 75% 的优化**
（ECC 迭代 200→30）就因为「跑一次全链太贵、不敢动」躺了很久。

这里给每一步算一个**指纹**（上游内容 + 本步参数 + 本步读的文件内容）。
指纹没变、产物也都在 → 跳过；变了 → 明确告诉你**是哪个输入变了**。

用法
====
    PY=~/venvs/scinote/bin/python
    $PY run_incremental.py data/5 --video 5.mp4 --plan    # 只看要跑什么，不动手
    $PY run_incremental.py data/5 --video 5.mp4 --why     # 逐条说明为什么跑/跳过
    $PY run_incremental.py data/5 --video 5.mp4           # 真跑

    改 prompt 之后：  $PY run_incremental.py data/5 --video 5.mp4 --why
                      → 应该只有第⑥步被判为「要跑」

指纹怎么算（关键设计，改这个文件前先读）
========================================
① **用内容哈希，不用时间戳。** 上游重跑了但产物一模一样 → 下游不用跑。
   这条很要紧：第①步带块缓存重跑时，经常产出**完全相同**的 lines.json，
   若用时间戳就会白白级联重跑③④⑤⑥。

② **就地改写的步骤不能拿自己的输入当指纹。** （历史案例：已归档的 `refine_lines --prune`，见 archive/）
   会就地把 lines.json 删行、把行图删掉，于是「运行前」和「运行后」的输入
   不是同一个东西 —— 拿它当指纹会永远判定为「变了」，每跑必重跑。
   这类步骤改用**上游的指纹**代表输入（见 `Step.from_steps`）。

③ 指纹里同时含**参数**。改 `--merge-gap` 这种只影响 TeX 组装、不改变上游
   产物的参数时，靠这一项才能正确失效。

⚠️ 这里的步骤表必须和 `run.sh` 保持一致。两边的命令不一样时，指纹就不再
   代表真实跑过的东西 —— 那比没有指纹更糟（会静默跳过该跑的步骤）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = HERE / "steps"
MANIFEST_NAME = "run_manifest.json"

# ─────────────────────────────────────────────────────────── 指纹工具


def sha256_file(p: Path, *, head: int = 0) -> str:
    """文件的 sha256。head>0 时只哈希前 head 字节（给大文件用）。"""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        if head:
            h.update(f.read(head))
        else:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def hash_path(p: Path) -> str:
    """文件 → 内容哈希；目录 → 目录内所有文件（按相对路径排序）的内容哈希。

    目录哈希包含**文件名**：改名也算变。行图是 `line_0004.png` 这种，
    旧④步（已归档）的 prune 删掉几张就会改变这个哈希，这正是我们要的。
    """
    p = Path(p)
    if not p.exists():
        return "MISSING"
    if p.is_file():
        return sha256_file(p)
    h = hashlib.sha256()
    for f in sorted(x for x in p.rglob("*") if x.is_file()):
        h.update(str(f.relative_to(p)).encode())
        h.update(sha256_file(f).encode())
    return h.hexdigest()


def file_fingerprint(p: Path) -> dict:
    """大文件的轻量指纹：大小 + mtime。给 4.7G 的 GGUF 这种用，别去算 sha256。"""
    p = Path(p)
    try:
        ref = p.relative_to(HERE).as_posix()
    except ValueError:
        ref = str(p)
    if not p.exists():
        return {"path": ref, "exists": False}
    st = p.stat()
    return {"path": ref, "exists": True, "size": st.st_size,
            "mtime": int(st.st_mtime)}


# ─────────────────────────────────────────────────────────── 步骤定义


@dataclass
class Step:
    sid: str
    name: str
    #: 本步**读取**的文件/目录（内容哈希）。就地改写的产物不要放这里！
    inputs: list[str] = field(default_factory=list)
    #: 本步**自己的代码**（仓库相对路径）。改了代码就必须重跑 —— 指纹只看输入
    #: 的活，「我修了 refine_lines（已归档）的 bug、重跑一下」会被判「没变」而跳过。
    code: list[str] = field(default_factory=list)
    #: 把这几步的指纹折进本步指纹（用于「上游产物被本步就地改写」的场合）
    from_steps: list[str] = field(default_factory=list)
    #: 影响结果但不在文件内容里的参数
    params: dict = field(default_factory=dict)
    #: 产物；全都存在才算「上次真的跑成了」
    outputs: list[str] = field(default_factory=list)
    #: 生成实际命令的函数：(ctx) -> [(argv, env_extra), ...]
    cmds: object = None
    #: 慢步骤标记，只影响显示
    slow: bool = False
    #: --adopt 时用来判断「这一步确实跑过」的证据。None = 看产物是否齐全
    evidence: object = None

    def ran_before(self, ctx: "Ctx") -> tuple[bool, str]:
        """已有产出能不能证明这一步跑过（给 --adopt 用）。返回 (结论, 理由)。"""
        if self.evidence is not None:
            ok, why = self.evidence(ctx)
            return ok, why
        missing = [o for o in self.outputs if not ctx.resolve(o).exists()]
        if missing:
            return False, "缺 " + ", ".join(missing)
        return True, "产物齐全"

    def key(self, ctx: "Ctx", done: dict) -> str:
        h = hashlib.sha256()
        h.update(self.sid.encode())
        params = self.params(ctx) if callable(self.params) else self.params
        h.update(json.dumps(params, sort_keys=True, ensure_ascii=False, default=str).encode())
        for rel in self.inputs:
            h.update(rel.encode())
            h.update(hash_path(ctx.resolve(rel)).encode())
        # 本步自己的代码也进指纹：改了脚本就该重跑，哪怕输入一个字节没动。
        # 少了这一项，「我修了 bug、重跑一下」会静默跳过 —— 最难发现的一类错误。
        for rel in self.code:
            h.update(("code:" + rel).encode())
            h.update(hash_path(ctx.resolve("@" + rel)).encode())
        for up in self.from_steps:
            h.update(f"up:{up}:{done.get(up, {}).get('key', 'NONE')}".encode())
        # 视频指纹：用**内容哈希**，不用 mtime。
        # mtime 会在「重新拷一遍视频」时变化而内容没变 —— 那会让第①步白重跑
        # 十九分钟。内容哈希几百 MB 约 2 秒，且 Ctx 里做了缓存（只算一次）。
        if ctx.video is not None and self.sid in ("1", "2", "5a"):
            h.update(ctx.video_hash().encode())
        return h.hexdigest()[:16]


class Ctx:
    def __init__(self, workdir: Path, video: Path | None, name: str, py: str,
                 tectonic: str, hotwords: str):
        self.workdir = Path(workdir)
        self.video = video
        self.name = name
        self.py = py
        self.tectonic = tectonic
        self.hotwords = hotwords
        self._vhash: str | None = None

    def resolve(self, rel: str) -> Path:
        """解析输入路径。

        ⚠️ 这里踩过一个**会静默漏跑的**坑：`inputs` 里写相对路径时，一律按
        「相对工作目录」拼，于是 `"steps/06_json_to_tex/prompts/notes.zh.txt"`
        被拼成 `data/5/steps/...` —— 不存在 → 哈希恒为 MISSING →
        **改 prompt 完全不会让第⑥步失效**，而界面上显示「指纹未变，跳过」。
        产出是旧的、提示是绿的，最难查的一类 bug。

        约定：以 `@` 开头 = 相对**仓库根**；否则相对**工作目录**。
        """
        if rel.startswith("@"):
            return HERE / rel[1:]
        return self.workdir / rel

    def cuts_arg(self) -> str:
        p = self.workdir / "cuts.json"
        if not p.exists():
            return ""
        return ",".join(map(str, json.loads(p.read_text(encoding="utf-8"))))

    def video_hash(self) -> str:
        """视频内容哈希，只算一次（几百 MB 约 2 秒，计划里会被问 3 次）。"""
        if self._vhash is None:
            self._vhash = hash_path(self.video) if self.video else "NOVIDEO"
        return self._vhash


def build_steps() -> list[Step]:
    """步骤表。**必须和 run.sh 里的命令保持一致**（2026-10-17 板级换代后）。"""
    W = "{V}"
    steps: list[Step] = []

    if os.environ.get("CAPTURE_ENGINE", "v2") == "v1":
        steps.append(Step(
            sid="1", name="整板采集（最慢）",
            code=["steps/01_wholeboard_capture/capture.py",
                  "steps/01_wholeboard_capture/boardloc.py",
                  "steps/01_wholeboard_capture/accum.py",
                  "steps/01_wholeboard_capture/events.py",
                  "steps/01_wholeboard_capture/edge_gate.py",
                  "steps/01_wholeboard_capture/edge_identity.py",
                  "steps/01_wholeboard_capture/diagnostics.py",
                  "steps/01_wholeboard_capture/page_dedup.py",
                  "steps/01_wholeboard_capture/dedup_states.py",
                  "steps/01_wholeboard_capture/report.py",
                  "steps/01_wholeboard_capture/weights.py",
                  "steps/01_wholeboard_capture/board_cut/cut_surface.py",
                  "steps/01_wholeboard_capture/board_cut/board_edges.py",
                  "steps/01_wholeboard_capture/board_cut/bands.py"],
            inputs=[], from_steps=[],
            params={"engine": "v1", "fps": 1.5, "repair_sample_interval": 1.5,
                    "repair_sample_limit": 12},
            outputs=["boards.json", "boards"],
            slow=True,
            cmds=lambda c: [([c.py, "-u", str(S / "01_wholeboard_capture/capture.py"),
                              str(c.video), "--outdir", str(c.workdir),
                              "--repair-sample-interval", "1.5",
                              "--repair-sample-limit", "12"]
                             # 与 run.sh 一致：收尾诊断（轨迹重绘/换位检测）默认跳过
                             + ([] if os.environ.get("CAPTURE_DIAG") == "1"
                                else ["--no-post-analysis", "--no-diag"]), {})],
        ))
    else:
        # 与 run.sh 一致：默认 v2（boardscan.py）
        steps.append(Step(
            sid="1", name="整板采集（最慢）",
            code=["steps/01_wholeboard_capture/boardscan.py",
                  "steps/01_wholeboard_capture/boardloc.py",
                  "steps/01_wholeboard_capture/detect_board.py",
                  "steps/01_wholeboard_capture/weights.py"],
            inputs=[], from_steps=[],
            params={"engine": "v2"},
            outputs=["boards.json", "boards"],
            slow=True,
            cmds=lambda c: [([c.py, "-u", str(S / "01_wholeboard_capture/boardscan.py"),
                              str(c.video), "--outdir", str(c.workdir)], {})],
        ))

    asr_whisper = Step(
        sid="2", name="ASR 转写",
        code=["steps/02_asr/asr_whisper.py"],
        # 热词表改了就重转：它的内容直接决定这次转写的输出
        inputs=["@steps/02_asr/hotwords-default.txt"],
        # 参数依赖上下文：HOTWORDS 环境变量给的值不在任何文件里，必须进指纹，
        # 否则覆盖热词后第②步会被判成「没变」而跳过。
        params=lambda c: {"language": "zh", "model": "large-v3-turbo", "beam_size": 5,
                          "hotwords": c.hotwords},
        outputs=["asr.json", f"{name_srt_placeholder}"],
        cmds=lambda c: [([c.py, "-u", str(S / "02_asr/asr_whisper.py"), str(c.video),
                          "--language", "zh", "--model", "large-v3-turbo", "--beam-size", "5",
                          "--hotwords", c.hotwords,
                          "--batch-size", os.environ.get("ASR_BATCH", "16"),
                          "--json", str(c.workdir / "asr.json"),
                          "--srt", str(c.workdir / (Path(c.name).stem + ".srt"))], {})],
    )
    # Qwen3-ASR（默认）：板书 OCR 当上下文 → 输入含 ocr.json，自动依赖第③步，
    # 所以必须排在第③步**之后**（步骤按列表顺序执行）。与 run.sh 一致。
    asr_qwen = Step(
        sid="2", name="ASR 转写（Qwen3-ASR）",
        code=["steps/02_asr/asr_qwen.py", "steps/02_asr/asr_whisper.py"],
        inputs=["@steps/02_asr/hotwords-default.txt", "ocr.json"],
        params={"backend": "qwen3-asr", "model": "Qwen/Qwen3-ASR-1.7B",
                "aligner": "Qwen/Qwen3-ForcedAligner-0.6B"},
        outputs=["asr.json", f"{name_srt_placeholder}"],
        cmds=lambda c: [([asr_python(), "-u", str(S / "02_asr/asr_qwen.py"), str(c.video),
                          "--hotwords-file", str(S / "02_asr/hotwords-default.txt"),
                          "--ocr", str(c.workdir / "ocr.json"),
                          "--batch-size", os.environ.get("ASR_BATCH", "16"),
                          "--json", str(c.workdir / "asr.json"),
                          "--srt", str(c.workdir / (Path(c.name).stem + ".srt"))], {})],
    )
    use_qwen = asr_backend() == "qwen"
    if not use_qwen:
        steps.append(asr_whisper)

    ocr_code = ["steps/03_ocr/board_ocr.py",
                "steps/03_ocr/board_regions.py",
                "steps/03_ocr/board_structure.py",
                "steps/03_ocr/api_base.py",
                "steps/03_ocr/collect_board_ocr.py"]
    ocr_params = {"mode": "whole", "ocr_backend": "api", "task": "board",
                  "think": False, "upscale": 2}

    def ocr_cmds(outdir: str, out_json: str, asr_ctx: bool):
        def make(c):
            extra = (["--asr", str(c.workdir / "asr.json"),
                      "--boards-json", str(c.workdir / "boards.json")] if asr_ctx else [])
            return [
                ([c.py, "-u", str(S / "03_ocr/board_ocr.py"), str(c.workdir / "boards"),
                  "--mode", "whole", "--task", "board", "--no-think", "--upscale", "2",
                  "--workers", "4", "--ocr-backend", "api", "--outdir", str(c.workdir / outdir)] + extra, {}),
                ([c.py, "-u", str(S / "03_ocr/collect_board_ocr.py"), str(c.workdir),
                  "--ocr-dir", str(c.workdir / outdir),
                  "--out", str(c.workdir / out_json)], {}),
            ]
        return make

    # 与 run.sh 一致：qwen 时 OCR⇄ASR 排成 ③a → ② → ③（终稿带讲话上下文），
    # 产物分开（board_ocr_pass1/ocr.pass1.json vs board_ocr/ocr.json），依赖无环。
    if use_qwen:
        steps.append(Step(
            sid="3a", name="板级 OCR · 首轮（给 ASR 当上下文）",
            code=ocr_code, inputs=["boards.json", "boards"], from_steps=["1"],
            params=ocr_params, outputs=["board_ocr_pass1", "ocr.pass1.json"], slow=True,
            cmds=ocr_cmds("board_ocr_pass1", "ocr.pass1.json", asr_ctx=False)))
        # 有板书时不带通用术语表：data/1 实测它只把上下文从 ~300 字撑到 1500 字、
        # 转写慢 3~4 倍，准确率不升（见 ASR_换模型评测.md）。
        asr_qwen.inputs = ["ocr.pass1.json"]
        asr_qwen.cmds = lambda c: [([asr_python(), "-u", str(S / "02_asr/asr_qwen.py"),
                                     str(c.video),
                                     "--ocr", str(c.workdir / "ocr.pass1.json"),
                                     "--batch-size", os.environ.get("ASR_BATCH", "16"),
                                     "--json", str(c.workdir / "asr.json"),
                                     "--srt", str(c.workdir / (Path(c.name).stem + ".srt"))],
                                    {})]
        steps.append(asr_qwen)
    final_cmds = ocr_cmds("board_ocr", "ocr.json", asr_ctx=True)
    if use_qwen:
        # ③c 与 run.sh 一致：两轮在数学记号上不一致的行看图仲裁，再重新汇总 ocr.json
        def final_cmds(c, _base=final_cmds):
            return _base(c) + [
                ([c.py, "-u", str(S / "03_ocr/arbitrate.py"),
                  str(c.workdir / "board_ocr_pass1"), str(c.workdir / "board_ocr"),
                  "--images", str(c.workdir / "boards")], {}),
                ([c.py, "-u", str(S / "03_ocr/collect_board_ocr.py"), str(c.workdir),
                  "--ocr-dir", str(c.workdir / "board_ocr"),
                  "--out", str(c.workdir / "ocr.json")], {}),
            ]
    steps.append(Step(
        sid="3", name="板级 OCR · 终稿（讲话上下文）",
        code=ocr_code + (["steps/03_ocr/arbitrate.py"] if use_qwen else []),
        inputs=["boards.json", "boards", "asr.json"]
               + (["board_ocr_pass1"] if use_qwen else []),
        from_steps=["1"],
        params={**ocr_params, "asr_context": True, "arbitrate": use_qwen},
        outputs=["board_ocr", "ocr.json"], slow=True,
        cmds=final_cmds))

    # ④ 板书手绘图：整板图 → pictures/ + pictures.json（06 按时间戳嵌图的前提）。
    # extract 的自动发现只认旧 board_state_N 命名，板图要显式传；只传主图
    # （与 run.sh 的 board_images 一致：boards/ 里还有 _src/_ocr/_revealed/_ink 派生图）。
    # ④b 精修（看图配说明/锚点 + 白底纸面图）与 run.sh 一致，FIG_REFINE=0 关闭。
    fig_refine = os.environ.get("FIG_REFINE", "1") == "1"
    fig_tikz = os.environ.get("FIG_TIKZ", "0") == "1"
    fig_beautify = os.environ.get("FIG_BEAUTIFY", "1") == "1"

    def _main_boards(v: Path) -> list[Path]:
        return [p for p in sorted((v / "boards").glob("*.png"))
                if not p.stem.endswith(("_src", "_ocr", "_revealed", "_ink"))]

    steps.append(Step(
        sid="4", name="板书手绘图提取" + (" + ④b 精修" if fig_refine else ""),
        code=["steps/04_pictures/extract_pictures.py",
              "steps/04_pictures/filter_pictures.py"]
             + (["steps/04_pictures/refine_figures.py"] if fig_refine else [])
             + (["steps/04_pictures/beautify.py", "steps/04_pictures/textdet_paddle.py"]
                if fig_beautify else []),
        inputs=["boards", "ocr.json"], from_steps=["3"],
        params={"prune": True, "refine": fig_refine, "tikz": fig_tikz,
                "beautify": fig_beautify},
        outputs=["pictures.json", "pictures"],
        slow=True,
        cmds=lambda c: [
            ([c.py, "-u", str(S / "04_pictures/extract_pictures.py"),
              str(c.workdir)]
             + sum([["--image", str(p)] for p in _main_boards(c.workdir)], [])
             + ["--lines-json", "ocr.json"], {}),
            ([c.py, "-u", str(S / "04_pictures/filter_pictures.py"),
              str(c.workdir), "--prune"], {}),
        ] + ([([c.py, "-u", str(S / "04_pictures/refine_figures.py"), str(c.workdir)]
               + (["--tikz"] if fig_tikz else []), {})] if fig_refine else [])
          + ([([c.py, "-u", str(S / "04_pictures/beautify.py"), str(c.workdir)], {})]
             if fig_beautify else []),
    ))

    # ⑤ 档1 板级素材稿 + 编译。硬切点检测在步骤内部做且有 cuts.json 缓存
    # （沿用旧 5a/5b 拆分的约定：首跑慢、之后秒级），合成一步即可。
    # ④.5 互证：run.sh 里是独立一步（有 REFINE_PROFILE 开关），步骤表必须对齐
    # —— 旧表缺这一步，指纹机制会认为「档1 的输入没变」而静默跳过互证
    # （手册 §5 明确警告过这种分叉）。
    steps.append(Step(
        sid="5", name="OCR × ASR 互证 + 嵌图",
        code=["steps/05_refine/tune_ocr_asr.py",
              "steps/05_refine/figures.py",
              "steps/05_refine/ingest.py",
              "steps/05_refine/align.py",
              "steps/05_refine/fuse.py",
              "steps/05_refine/guard.py",
              "steps/05_refine/llm.py"],
        inputs=["asr.json", "boards.json", "board_ocr", "pictures.json"],
        from_steps=["2", "3"],
        params={"profile": "stub"},
        outputs=["fuse.json", "fuse.audit.json", "tune.json"],
        cmds=lambda c: [
            ([c.py, "-u", str(S / "05_refine/tune_ocr_asr.py"),
              str(c.workdir), "--profile", "stub",
              "--video", str(c.video)], {}),
        ],
    ))

    steps.append(Step(
        sid="7", name="JSON to TeX（带可点击时间戳）",
        code=["steps/06_json_to_tex/json_to_tex.py",
              "steps/06_json_to_tex/build_tex_boards.py",
              "steps/06_json_to_tex/build_tex.py"],
        inputs=["fuse.json", "@steps/06_json_to_tex/prompts/notes.zh.txt"],
        from_steps=["5"],
        # 增量跑默认 --no-llm：不依赖 8080，结果可复现，便于判断「哪一步变了」。
        # 真正调 API 的完整链路走 run.sh（7/8 JSON to TeX）。
        params={"out": "notes.tex", "no_llm": True},
        outputs=["notes.tex", "tier1.json"],
        cmds=lambda c: [([c.py, "-u", str(S / "06_json_to_tex/json_to_tex.py"),
                          str(c.workdir), "--out", str(c.workdir / "notes.tex"),
                          "--no-llm"], {})],
    ))

    steps.append(Step(
        sid="8", name="Text to PDF（本地编译）",
        code=["steps/07_tex_to_pdf/tex_to_pdf.py"],
        inputs=["notes.tex"],
        from_steps=["7"],
        params={"outdir": "build"},
        outputs=["build/notes.pdf"],
        cmds=lambda c: [([c.py, "-u", str(S / "07_tex_to_pdf/tex_to_pdf.py"),
                          str(c.workdir / "notes.tex"),
                          "--outdir", str(c.workdir / "build")], {})],
    ))
    return steps


name_srt_placeholder = "PLACEHOLDER"      # 占位，真值在 Step.key 之外按名字处理


# ─────────────────────────────────────────────────────────── 计划器


def _deps(steps: list[Step]) -> dict[str, set[str]]:
    r"""算出每一步依赖哪些步。两种依赖缺一不可：

    ① **显式** `from_steps` —— 给「上游产物被本步就地改写」的步骤用（历史案例：旧④步精筛
       `--prune` 会就地把 lines.json 删行，所以它不能拿 lines.json 当输入）。

    ② **输入文件正好是另一步的产物** —— 例如第③步读 lines.json，而它正是第①步
       写出来的；第⑤b 读 cuts.json，而它正是第⑤a 写出来的。

    ② 不是可有可无的补充，是**正确性所必需**，而且这个坑很隐蔽：
        视频变了 → 第①步指纹变、判定要跑；此时第③步的输入 lines.json
        **磁盘上还是旧的**，按旧内容算哈希得出「没变」→ 第③步被判跳过。
        第①步跑完把 lines.json 换成新的，第③步却已经跳过了 ——
        上游跑了、下游拿着旧产物，不报错、提示还全绿。
    新产物的内容在**跑之前**根本不存在，所以唯一正确的做法是：**上游要跑，
    下游一律跟着跑**（理由里说明是「因为上游第 N 步要重跑」）。
    """
    owner: dict[str, str] = {}
    for st in steps:
        for o in st.outputs:
            owner[o] = st.sid
    deps: dict[str, set[str]] = {}
    for st in steps:
        d = set(st.from_steps)
        for rel in st.inputs:
            if not rel.startswith("@"):
                sid = owner.get(rel)
                if sid and sid != st.sid:
                    d.add(sid)
        deps[st.sid] = d
    return deps


def plan(ctx: Ctx, steps: list[Step], manifest: dict, *, why: bool) -> list[dict]:
    done = manifest.get("steps", {})
    live: dict = {}
    deps = _deps(steps)
    verdicts: dict[str, str] = {}
    out = []
    # ⚠️ 防线：声明了却**不存在**的输入必须报出来。
    #    哈希一个不存在的路径会恒得 "MISSING"，于是「改了它」永远不会让步骤失效，
    #    而界面显示「指纹未变，跳过」—— 产出是旧的、提示是绿的。这个坑真踩过
    #    （prompt 路径被按工作目录拼错），所以这里宁可吵。
    dangling = [(st.sid, rel, ctx.resolve(rel)) for st in steps for rel in st.inputs
                if not ctx.resolve(rel).exists()]
    # code 路径写错了同样会恒得 "MISSING"，所以一并报出来
    dangling += [(st.sid, rel, ctx.resolve("@" + rel)) for st in steps for rel in st.code
                 if not ctx.resolve("@" + rel).exists()]
    if dangling:
        print("\n⚠️  以下声明的输入不存在 —— 它们**不会**参与指纹，改了也不会触发重跑：")
        for sid, rel, p in dangling:
            print(f"      第{sid}步  {rel}   ->  {p}")
        print("    （路径约定：'@' 开头相对仓库根，否则相对工作目录；code 一律相对仓库根）\n")
    for st in steps:
        prev = done.get(st.sid)
        # ⚠️ 关键：指纹要用**本轮刚算出来的**上游指纹，不能用清单里存的旧值。
        #    踩过的坑：第③步判定「要跑」（它的输入 lines.json 变了），但第④步的
        #    指纹折的是**清单里**第③步的旧指纹 → 第④步被判「没变」而跳过。
        #    `live` 逐条累积本轮的新指纹，下游看到的就是新的。
        live[st.sid] = {"key": st.key(ctx, live)}
        key = live[st.sid]["key"]
        missing = [o for o in st.outputs if not ctx.resolve(o).exists()]
        if prev is None:
            verdict, reason = "RUN", "从没跑过"
        elif not st.outputs and prev and prev.get("key") == key:
            # 无独立产物的就地步骤：指纹一致就认为已完成
            verdict, reason = "SKIP", "指纹未变（就地改写的步骤，看上游指纹）"
        elif missing:
            verdict, reason = "RUN", "指纹变了" if prev.get("key") != key else "产物缺失: " + ", ".join(missing)
        elif prev.get("key") != key:
            verdict, reason = "RUN", (prev.get("changed") or "指纹变了")
        else:
            verdict, reason = "SKIP", "指纹未变，产物齐全"
        # 依赖传递：任何上游要跑，本步就必须跑（见 _deps 的说明）。步骤表是按
        # 拓扑序排的，所以上游的结论这里已经定了。
        running_ups = sorted((s for s in deps[st.sid] if verdicts.get(s) == "RUN"),
                             key=lambda s: (len(s), s))
        if running_ups:
            verdict = "RUN"
            reason = "上游第 " + "、".join(running_ups) + " 步要重跑"
        verdicts[st.sid] = verdict
        out.append({"step": st, "key": key, "verdict": verdict, "reason": reason,
                    "missing": missing, "prev_key": (prev or {}).get("key"),
                    "deps": sorted(deps[st.sid], key=lambda s: (len(s), s))})
    return out


def explain_change(ctx: Ctx, st: Step, prev_key: str, this_key: str, done: dict) -> str:
    """指纹变了 —— 尽量指出是哪个输入变了（对使用者最有用的信息）。"""
    hmm = []
    for rel in st.inputs:
        hmm.append(rel)
    if st.from_steps:
        hmm.append("上游: " + ", ".join(
            f"第{s}步" for s in st.from_steps
            if done.get(s, {}).get("key") not in (None, "")))
    return "指纹变了" + (f"（输入: {', '.join(hmm)}）" if hmm else "")


def provenance(ctx: Ctx) -> dict:
    """第 14a：这次跑用的是什么。"""
    def ver(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=20).stdout.strip().splitlines()[0]
        except Exception:
            return None
    git = None
    try:
        git = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        pass
    models = {}
    for rel in ("yoloe-26s-seg.pt", "mobileclip2_b.ts"):
        models[rel] = file_fingerprint(HERE / rel)
    gguf = Path.home() / "llm/models/Qwen3-8B-Q4_K_M.gguf"
    models["Qwen3-8B-Q4_K_M.gguf"] = file_fingerprint(gguf)
    return {
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": git,
        "python": sys.version.split()[0],
        "py_executable": ctx.py,
        "platform": f"{platform.system()} {platform.release()}",
        "models": models,
        "prompt_sha256": (sha256_file(S / "06_json_to_tex/prompts/notes.zh.txt")
                          if (S / "06_json_to_tex/prompts/notes.zh.txt").exists() else None),
    }


# ─────────────────────────────────────────────────────────── 主流程


def pick_py() -> str:
    r"""解释器解析顺序，**必须和 run.sh 的 `_pick_py()` 一致**。

    两边不一致时，同一步骤从 `run.sh` 跑和从本脚本跑会用**不同的 Python** ——
    装依赖时装到一个环境、跑的时候用另一个，症状是莫名其妙的 ImportError，
    而且只在换入口时出现。本机 conda 环境 `20260930` 不存在，两级都落到
    `~/venvs/scinote`，所以这个坑现在看不出来；换台机器就会显形。

    顺序：显式 PY → conda $CONDA_ENV（默认 20260930）→ ~/venvs/scinote → python3
    """
    conda_env = os.environ.get("CONDA_ENV", "20260930")
    conda_root = os.environ.get("CONDA_ROOT", str(Path.home() / "miniconda3"))
    cands = [os.environ.get("PY"),
             str(Path(conda_root) / "envs" / conda_env / "bin" / "python"),
             str(Path.home() / "venvs/scinote/bin/python")]
    for c in cands:
        if c and os.access(c, os.X_OK):
            return c
    return shutil.which("python3") or sys.executable


def asr_python() -> str:
    """Qwen3-ASR 的独立 venv（qwen-asr 钉死 transformers 4.57，不能进主环境）。"""
    return os.environ.get("ASR_PY") or str(Path.home() / "venvs/asr/bin/python")


def asr_backend() -> str:
    """与 run.sh 一致：默认 qwen；venv 里没有 qwen_asr 时退回 whisper。"""
    want = os.environ.get("ASR_BACKEND", "qwen")
    if want != "qwen":
        return want
    py = asr_python()
    ok = Path(py).exists() and subprocess.run(
        [py, "-c", "import qwen_asr"], capture_output=True).returncode == 0
    if not ok:
        print(f"⚠️ ASR_BACKEND=qwen 但 {py} 里没有 qwen_asr，退回 whisper", file=sys.stderr)
    return "qwen" if ok else "whisper"


def pick_tectonic() -> str:
    for c in (os.environ.get("TECTONIC"), str(Path.home() / "bin/tectonic"), "/tmp/tectonic"):
        if c and Path(c).exists():
            return c
    return "tectonic"


def main() -> int:
    ap = argparse.ArgumentParser(description="按内容指纹增量重跑流水线")
    ap.add_argument("workdir", help="工作目录，如 data/5")
    ap.add_argument("--video", required=True, help="视频文件名（相对 workdir），如 5.mp4")
    ap.add_argument("--plan", action="store_true", help="只列计划，不执行")
    ap.add_argument("--why", action="store_true", help="逐条说明为什么跑/跳过")
    ap.add_argument("--skip", default="", help="逗号分隔要跳过的步骤号，如 2,4")
    ap.add_argument("--adopt", action="store_true",
                    help="把**已有产出**认作「就是这些参数跑出来的」，只记指纹不执行。"
                         "给「先用 run.sh 跑过、现在想换成增量模式」用。"
                         "⚠️ 它信任现有文件，如果那些文件其实不是这些参数产的，会记错。")
    args = ap.parse_args()

    workdir = Path(args.workdir)
    if not workdir.is_dir():
        print(f"❌ 没有这个目录: {workdir}", file=sys.stderr)
        return 1
    video = workdir / args.video
    hotword_file = S / "02_asr/hotwords-default.txt"
    hotwords = os.environ.get("HOTWORDS") or (
        ",".join(x.strip() for x in hotword_file.read_text(encoding="utf-8").splitlines()
                 if x.strip()) if hotword_file.exists() else "")

    ctx = Ctx(workdir, video, args.video, pick_py(), pick_tectonic(), hotwords)
    steps = build_steps()
    # 视频文件名要塞进第②步的 srt 产物名
    for st in steps:
        st.outputs = [o.replace(name_srt_placeholder, Path(args.video).stem + ".srt")
                      for o in st.outputs]

    mpath = workdir / MANIFEST_NAME
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}

    # ── --adopt：把已有产出认作「当前参数跑的」，只记指纹不执行 ──
    # 给「先用 run.sh 跑过、现在想换成增量模式」的场合。作用是避免第一次
    # 切过来就把所有东西重跑一遍（那正是这个工具想消灭的浪费）。
    # ⚠️ 它信任现有文件。若那些文件其实不是这些参数产的，记下来的指纹就是错的
    #    —— 于是以后会跳过本该重跑的步骤，且完全静默。所以只做一次、并打印明细。
    if args.adopt:
        done = manifest.setdefault("steps", {})
        print(f"\n{'='*66}\n认领已有产出（--adopt，不执行任何步骤）\n{'='*66}")
        ok_n = 0
        for st in steps:
            good, why = st.ran_before(ctx)
            if not good:
                print(f"  第{st.sid:>2}步 {st.name:<28} 认不了：{why}")
                continue
            done[st.sid] = {"key": st.key(ctx, done),
                            "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "seconds": None, "adopted": True}
            ok_n += 1
            print(f"  第{st.sid:>2}步 {st.name:<28} ✅ 认领（{why}）")
        manifest["provenance"] = provenance(ctx)
        mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n  认领 {ok_n}/{len(steps)} 步，写入 {mpath}\n")
        return 0

    todo = plan(ctx, steps, manifest, why=args.why)

    skipset = {s.strip() for s in args.skip.split(",") if s.strip()}
    print(f"\n{'='*66}\n增量计划  {workdir}  视频 {args.video}\n{'='*66}")
    for row in todo:
        st = row["step"]
        if st.sid in skipset:
            row["verdict"] = "SKIP"
            row["reason"] = "命令行 --skip"
        mark = {"RUN": "\033[33m要跑\033[0m", "SKIP": "\033[32m跳过\033[0m"}[row["verdict"]]
        slow = "（慢）" if st.slow else ""
        print(f"  第{st.sid:>2}步 {st.name}{slow:<12} {mark}  {row['reason']}")
        if args.why and row["verdict"] == "RUN" and row["prev_key"]:
            print(f"        上次指纹 {row['prev_key']} → 这次 {row['key']}")
            print(f"        {explain_change(ctx, st, row['prev_key'], row['key'], manifest.get('steps', {}))}")

    if args.plan:
        n = sum(1 for r in todo if r["verdict"] == "RUN")
        print(f"\n  （--plan，未执行）要跑 {n} 步 / 共 {len(todo)} 步\n")
        return 0

    # ── 执行 ──
    done = manifest.setdefault("steps", {})
    manifest["provenance"] = provenance(ctx)
    ran = []
    for row in todo:
        st = row["step"]
        if row["verdict"] == "SKIP":
            continue
        print(f"\n\033[1m── 第{st.sid}步 {st.name} ──\033[0m", flush=True)
        t0 = time.perf_counter()
        ok = True
        for argv, env_extra in st.cmds(ctx):
            env = dict(os.environ, **env_extra)
            r = subprocess.run(argv, env=env, cwd=str(HERE))
            if r.returncode != 0:
                ok = False
                print(f"\n❌ 第{st.sid}步失败：{' '.join(argv)}（退出码 {r.returncode}）",
                      file=sys.stderr)
                break
        dt = time.perf_counter() - t0
        # 就地改写的步骤即使命令成功也要复核产物
        missing = [o for o in st.outputs if not ctx.resolve(o).exists()]
        if ok and missing:
            ok = False
            print(f"\n❌ 第{st.sid}步命令成功但产物缺失：{', '.join(missing)}", file=sys.stderr)
        if not ok:
            mp = mpath
            manifest["steps"] = done
            mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            return 1
        # 指纹要在**跑完之后**重算：就地改写的步骤（第④步）改了输入，
        # 只有跑完再算，记下来的才是「这次跑完时的状态」。
        newkey = st.key(ctx, done)
        done[st.sid] = {"key": newkey, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "seconds": round(dt, 1),
                        "changed": explain_change(ctx, st, row["prev_key"] or "", newkey, done)}
        ran.append(st.sid)
        print(f"  ✅ 第{st.sid}步完成，用时 {dt:.1f}s")
        mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                         encoding="utf-8")

    manifest["provenance"] = provenance(ctx)
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{'='*66}")
    if ran:
        print(f"  跑了 {len(ran)} 步：{', '.join(ran)}")
    else:
        print("  全部是最新的，什么都没跑 🎉")
    print(f"  记录: {mpath}")
    print(f"{'='*66}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
