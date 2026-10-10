#!/usr/bin/env python3
"""按「文件夹 = 节点、文件位置 = 边权」建依赖图，并导出四种形式。

    MPLCONFIGDIR=/tmp/mplconfig ~/miniconda3/envs/20260930/bin/python \
        steps/build_dep_graph.py

产物（都落在 steps/figs/，另生成 steps/依赖图.md）：
    dep-graph.json  机器可读：nodes[] / edges[{src,dst,files,kind,proof}]
    dep-graph.dot   Graphviz 源（本机没有 dot，拿到别处 `dot -Tsvg` 即可）
    dep-graph.png   matplotlib 画的「总线」版依赖图（不联网、不依赖 graphviz）
    ../依赖图.md    人类可读：节点表 + 出边表 + 入边表 + 外部资源/代码依赖 + 终止产物

图的定义（本次建图的口径）
--------------------------
* **节点**：`steps/` 下的每个文件夹（外加两个伪节点：`(外部) 视频文件`、`00_env` 归到文件夹本身）。
* **边**：`src -> dst`，**边权 = 文件位置**（该 src 写出、被 dst 直接引用的那些文件的路径）。
  * 从 src 看是**出边**：出边权 = 输出文件位置，指向「直接引用它的节点」；
  * 从 dst 看是**入边**：入边权 = 输入文件位置，连向「给出这些文件的节点」。
  两者是同一条边的两个视角，所以下面的出边表与入边表互为转置。
* `kind` 区分四种边：
  * `data`     工作目录 `<V>/` 里的中间产物（本流程产出，主图实线）
  * `resource` 模型/权重/二进制：由 `00_env/download_models.sh` 负责就位，**不是本流程产出**（虚线）
  * `external` 用户给的原始视频（在 `<V>/`，但不由任何步骤产出）
  * `readonly` 只读的评测/核对引用（`09_test` 专用，只读不写）
  * `code`     跨文件夹的**代码**依赖（`08` import `07` 的 build_tex.py），不是数据文件

路径缩写的含义：`<V>` = 工作目录（如 `data/5/`）；`<REPO>` = 仓库根；`~` = home。

⚠️ 改流程后重跑本脚本；每条边都带 `proof`（代码/文档出处），对不上就说明图过期了。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig-lecture2tex")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

HERE = Path(__file__).resolve().parent          # steps/
FIGS = HERE / "figs"
ROOT = HERE.parent
CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"

V = "<V>"          # 工作目录
R = "<REPO>"       # 仓库根

# ══════════════════════════════════════════════════════════════════ 节点
@dataclass
class Node:
    fid: str            # 文件夹名（节点 id）
    role: str           # 一句话角色
    kind: str = "step"  # step | opt（程序未就位）| ext（伪节点）
    impl: bool = True   # 程序是否已就位


NODES: list[Node] = [
    Node("00_env", "环境自检 + 外部资源查缺/下载（MODELS.md 是清单）", "pre"),
    Node("01_wholeboard_capture",
         "整板捕获【目标】写完一块板截一张图；现状仍按行切："
         "分块 → 单块全链路 → 跨块去重 → 编号"),
    Node("02_asr", "语音转写（带时间戳；热词唯一被量出收益的开关）"),
    Node("03_ocr", "板书行 OCR（本地 PaddleOCR-VL-1.6，默认不联网）"),
    Node("04_pictures", "抽板书手绘图", "opt", impl=False),
    Node("05_refine", "精筛：水印 / 播放器 UI / 包含式重复（就地改写）"),
    Node("06_tuneOcrAsr", "OCR × ASR 互证互补（就地校正）", "opt", impl=False),
    Node("07_tier1_tex", "档1：确定性拼素材稿 + 算硬切点缓存"),
    Node("08_tier2_llm", "档2：本地 LLM 逐片段写成真笔记"),
    Node("09_test", "逐步骤评测（只读，不在 run.sh 里）", "opt", impl=False),
    Node("__video__", "用户提供的原始视频（唯一的外部数据输入）", "ext"),
]

# ══════════════════════════════════════════════════════════════════ 边
@dataclass
class Edge:
    src: str
    dst: str
    files: list[str]
    kind: str = "data"
    proof: str = ""
    note: str = ""


EDGES: list[Edge] = [
    # ── 外部输入：同一个视频喂四条线 ───────────────────────────────
    Edge("__video__", "01_wholeboard_capture", [f"{V}/<name>.mp4（用户提供）"], "external",
         "run.sh:124", "抽帧：分块按时间切"),
    Edge("__video__", "02_asr", [f"{V}/<name>.mp4（用户提供）"], "external",
         "run.sh:132", "只取音轨（PyAV）"),
    Edge("__video__", "05_refine", [f"{V}/<name>.mp4（用户提供）"], "external",
         "refine_lines.py --video", "1 fps 扫全片算 present_frac / 存在比例"),
    Edge("__video__", "07_tier1_tex", [f"{V}/<name>.mp4（用户提供）"], "external",
         "build_tex.py:598-602", "detect_cuts() 逐帧扫全片找硬切点"),

    # ── 00_env：外部资源就位（不是本流程产出）──────────────────────
    Edge("00_env", "01_wholeboard_capture",
         [f"{R}/yoloe-26s-seg.pt（或 {R}/yolo26/yoloe-26s-seg.pt）",
          f"{R}/mobileclip2_b.ts",
          "~/venvs/paddle_det/bin/python（DBNet 解释器）",
          f"{R}/yolo26/reference/dbnet_detect.py"], "resource",
         "weights.py:21-24 / pyenv.py:25 / board_timeline.py:430-436", "MODELS.md #3#4#5"),
    Edge("00_env", "02_asr",
         ["~/.cache/huggingface/hub/models--deepdml--faster-whisper-large-v3-turbo-ct2"],
         "resource", "asr_whisper.py:204-216", "MODELS.md #1"),
    Edge("00_env", "03_ocr",
         ["~/.cache/huggingface/hub/models--PaddlePaddle--PaddleOCR-VL-1.6"],
         "resource", "ocr_paddle.py:250-264", "MODELS.md #2"),
    Edge("00_env", "07_tier1_tex", ["~/bin/tectonic（或 /tmp/tectonic）"], "resource",
         "run.sh:74-80, 236", "MODELS.md #8"),
    Edge("00_env", "08_tier2_llm",
         ["~/llm/models/Qwen3-8B-Q4_K_M.gguf",
          "~/llm/bin13/llama-b11382/llama-server",
          "~/bin/tectonic"], "resource",
         "run.sh:250-253 / polish_tex.py:61-65", "MODELS.md #6#7#8"),

    # ── 01 的出边 ────────────────────────────────────────────────
    Edge("01_wholeboard_capture", "03_ocr",
         [f"{V}/lines.json", f"{V}/lines/line_XXXX.png",
          f"{V}/lines/line_XXXX_fused.png（有则优先）"], "data",
         "ocr_lines.py:57（lines_dir/lines.json）、80-82（image_fused → image）"),
    Edge("01_wholeboard_capture", "04_pictures",
         [f"{V}/lines.json（文字框，用来从板面掩码里减掉）",
          f"{V}/_chunks/board_state_XX.png",
          f"{V}/_chunks/board_ink_mask.png（⚠️ 01 成功结束即删 _chunks/）"], "data",
         "04 README「接线前必须先解决的一件事」/ board_lines_batch.py:654-656"),
    Edge("01_wholeboard_capture", "05_refine",
         [f"{V}/lines.json", f"{V}/lines/line_XXXX.png"],
         "data", "refine_lines.py:274（lines.json）、289（cv2.imread 行图）、459（prune 真删）"),
    Edge("01_wholeboard_capture", "06_tuneOcrAsr", [f"{V}/lines.json"], "data",
         "06 README「输入 / 输出」"),
    Edge("01_wholeboard_capture", "07_tier1_tex",
         [f"{V}/lines.json（只取 bbox_native，几何）"], "data", "build_tex.py:577-581"),
    Edge("01_wholeboard_capture", "08_tier2_llm", [f"{V}/lines.json"], "data",
         "polish_tex.py:345-347"),
    Edge("01_wholeboard_capture", "09_test", [f"{V}/lines.json（只读）"], "readonly",
         "09 README「每一步该量什么」"),

    # ── 02 的出边 ────────────────────────────────────────────────
    Edge("02_asr", "06_tuneOcrAsr", [f"{V}/asr.json"], "data", "06 README"),
    Edge("02_asr", "07_tier1_tex", [f"{V}/asr.json（讲解 + duration）"], "data",
         "build_tex.py:575（读）、589（duration）"),
    Edge("02_asr", "08_tier2_llm", [f"{V}/asr.json"], "data", "polish_tex.py:342"),
    Edge("02_asr", "09_test", [f"{V}/asr.json（只读）"], "readonly", "09 README"),

    # ── 03 的出边 ────────────────────────────────────────────────
    Edge("03_ocr", "04_pictures", [f"{V}/ocr.json（可选：确认真是文字）"], "data",
         "04 README「输入 / 输出」"),
    Edge("03_ocr", "05_refine", [f"{V}/ocr.json（必需：text_sim ≥ 0.72）"], "data",
         "refine_lines.py:275（读）、295（texts）、441-449（回写）"),
    Edge("03_ocr", "06_tuneOcrAsr", [f"{V}/ocr.json"], "data", "06 README"),
    Edge("03_ocr", "07_tier1_tex", [f"{V}/ocr.json（文字 + t_first）"], "data",
         "build_tex.py:574（读）、583-588（按 id 与 lines.json 合并）"),
    Edge("03_ocr", "08_tier2_llm", [f"{V}/ocr.json"], "data", "polish_tex.py:343"),
    Edge("03_ocr", "09_test", [f"{V}/ocr.json（只读）"], "readonly", "09 README"),

    # ── 05 的出边：就地改写，没有新文件 ──────────────────────────
    Edge("05_refine", "06_tuneOcrAsr",
         [f"{V}/lines.json、{V}/ocr.json（就地改写：keep / drop_reason / "
          "dropped / kept_ids / refine）",
          f"{V}/lines/*.png（被剔除的行图真删）"], "data",
         "refine_lines.py:428-474", "⑥ 在 ⑤ 之后跑，读的是校正后的两张表"),
    Edge("05_refine", "07_tier1_tex",
         [f"{V}/lines.json、{V}/ocr.json（就地改写后的同一批文件）"], "data",
         "build_tex.py:584（keep 过滤）/ refine_lines.py:409-411（覆盖 t_first）",
         "⑤ 会用自己 1 fps 扫出的 t_first 覆盖 ① 的值"),
    Edge("05_refine", "08_tier2_llm",
         [f"{V}/lines.json、{V}/ocr.json（就地改写后的同一批文件）"], "data",
         "polish_tex.py:352（keep 过滤）"),
    Edge("05_refine", "09_test", [f"{V}/lines.json、{V}/ocr.json（只读）"], "readonly",
         "09 README"),

    # ── 06 的出边（程序未就位，按入口约定）───────────────────────
    Edge("06_tuneOcrAsr", "07_tier1_tex",
         [f"{V}/ocr.json、{V}/asr.json（就地校正：削幻觉 / 标冲突）",
          f"{V}/tune_report.txt、{V}/tune.json（给人看的清单）"], "data",
         "06 README「输入 / 输出」", "程序未就位 → run.sh 跳过"),
    Edge("06_tuneOcrAsr", "08_tier2_llm",
         [f"{V}/ocr.json、{V}/asr.json（就地校正后的同一批文件）"], "data",
         "06 README", "程序未就位 → run.sh 跳过"),

    # ── 07 的出边 ────────────────────────────────────────────────
    Edge("07_tier1_tex", "08_tier2_llm", [f"{V}/cuts.json"], "data",
         "run.sh:267（--cuts）/ polish_tex.py:363, 391-393"),
    Edge("07_tier1_tex", "08_tier2_llm",
         [f"steps/07_tier1_tex/build_tex.py（sys.path.insert + from build_tex import …）"],
         "code", "polish_tex.py:68-70", "代码复用，不是数据文件"),
    Edge("07_tier1_tex", "09_test",
         [f"{V}/notes.tex", f"{V}/build/notes.pdf（只读）"], "readonly", "09 README"),

    # ── 08 的出边 ────────────────────────────────────────────────
    Edge("08_tier2_llm", "09_test",
         [f"{V}/notes2.tex", f"{V}/build2/notes2.pdf", f"{V}/llm_raw/（只读）"],
         "readonly", "09 README"),
]

# 各文件夹内部/终止产物（不构成节点之间的边，列出来免得被当成漏边）
TERMINAL = [
    ("02_asr", f"{V}/<name>.srt", "字幕副产物，全仓库没有消费者"),
    ("04_pictures", f"{V}/pictures/fig_XXXX.png、{V}/pictures.json", "程序未就位；目前无下游"),
    ("06_tuneOcrAsr", f"{V}/tune_report.txt、{V}/tune.json", "给人看的清单，无下游"),
    ("07_tier1_tex", f"{V}/notes.tex、{V}/build/notes.pdf", "交付物（另被 09 只读引用）"),
    ("08_tier2_llm", f"{V}/notes2.tex、{V}/build2/notes2.pdf、{V}/llm_raw/",
     "交付物（另被 09 只读引用）"),
    ("01_wholeboard_capture", f"{V}/_chunks/**", "单块中间产物，成功结束即整目录删除（--keep-tmp 可留）"),
]

INTERNAL = [
    ("02_asr", "steps/02_asr/hotwords-default.txt", "热词表；HOTWORDS 环境变量是它的覆盖"),
    ("08_tier2_llm", "steps/08_tier2_llm/prompts/notes.zh.txt", "prompt 模板（改它不用碰代码）"),
    ("01_wholeboard_capture",
     ["steps/01_wholeboard_capture/weights.py",
      "steps/01_wholeboard_capture/pyenv.py"],
     "权重/解释器定位，供本步骤内部共用"),
    ("00_env", ["steps/00_env/MODELS.md", "steps/00_env/download_models.sh"],
     "外部资源清单与查缺/下载的唯一真源"),
]

KIND_CN = {"data": "数据（工作目录中间产物）", "resource": "外部资源（模型/权重/二进制）",
           "external": "外部输入（用户视频）", "readonly": "只读引用（评测）",
           "code": "代码依赖（跨文件夹 import）"}


# ══════════════════════════════════════════════════════════════════ 导出
def export_json(out: Path) -> None:
    payload = {
        "convention": {
            "nodes": "steps/ 下的每个文件夹（另加伪节点 __video__）",
            "edge_weight": "文件位置列表：src 写出、dst 直接引用",
            "paths": {"<V>": "工作目录，如 data/5/", "<REPO>": "仓库根"},
            "kinds": KIND_CN,
        },
        "nodes": [{"id": n.fid, "role": n.role, "kind": n.kind, "implemented": n.impl}
                  for n in NODES],
        "edges": [{"src": e.src, "dst": e.dst, "files": e.files, "kind": e.kind,
                   "proof": e.proof, "note": e.note} for e in EDGES],
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", out)


def export_dot(out: Path) -> None:
    def esc(s: str) -> str:
        # ⚠️ 不要转义反斜杠：路径里没有反斜杠，而下面用 "\n" 表示 DOT 的换行，
        #    转义了会变成字面量 `\n`（DOT 里渲染成反斜杠 + n）。
        return s.replace('"', '\\"')

    L = ["digraph steps_deps {",
         '  rankdir=LR; splines=true; nodesep=0.5; ranksep=1.2;',
         '  node [shape=box, style="rounded,filled", fillcolor="#e3edfb", '
         'color="#2f66ad", fontname="sans-serif"];',
         '  edge [fontname="sans-serif", fontsize=10];',
         '  "__video__" [label="(外部) 视频文件", fillcolor="#e6f4e6", color="#2e7d32"];']
    for n in NODES:
        if n.fid == "__video__":
            continue
        style = 'style="rounded,filled,dashed"' if not n.impl else 'style="rounded,filled"'
        color = '#8a8a8a' if not n.impl else '#2f66ad'
        L.append(f'  "{n.fid}" [label="{esc(n.fid)}", {style}, color="{color}"];')
    for e in EDGES:
        lbl = esc("\\n".join(e.files)) if len(e.files) > 1 else esc(e.files[0])
        attrs = [f'label="{lbl}"']
        if e.kind == "resource":
            attrs += ['style=dashed', 'color="#7a7a7a"', 'fontcolor="#7a7a7a"']
        elif e.kind == "readonly":
            attrs += ['style=dotted', 'color="#8e6bbf"', 'fontcolor="#8e6bbf"']
        elif e.kind == "code":
            attrs += ['style=bold', 'color="#c0392b"', 'fontcolor="#c0392b"']
        elif e.kind == "external":
            attrs += ['color="#2e7d32"', 'fontcolor="#2e7d32"']
        L.append(f'  "{e.src}" -> "{e.dst}" [{", ".join(attrs)}];')
    L.append("}")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("->", out)


def export_markdown(out: Path) -> None:
    def cn(fid: str) -> str:
        return "(外部) 视频文件" if fid == "__video__" else fid

    # 出边：按 (src, files) 归组，边权就是这组文件位置
    out_groups: dict[tuple, list[str]] = {}
    for e in EDGES:
        out_groups.setdefault((e.src, e.kind, tuple(e.files)), []).append(e.dst)
    # 入边：按 dst 归组
    in_groups: dict[str, list[Edge]] = {}
    for e in EDGES:
        in_groups.setdefault(e.dst, []).append(e)

    L: list[str] = []
    A = L.append
    A("# steps/ 依赖图（节点 = 文件夹，边权 = 文件位置）")
    A("")
    A("> 本文由 `steps/build_dep_graph.py` 生成，**别手改**：`~/miniconda3/envs/20260930/bin/python "
      "steps/build_dep_graph.py`。")
    A(">")
    A("> * **节点**：`steps/` 下的每个文件夹（外加一个伪节点「(外部) 视频文件」）。")
    A("> * **边**：`src → dst`，**边权 = 文件位置**（`src` 写出、被 `dst` 直接引用的那些文件）。")
    A(">   * 从 `src` 看是**出边**：出边权 = 输出文件位置，指向**直接引用它的节点**；")
    A(">   * 从 `dst` 看是**入边**：入边权 = 输入文件位置，连向**给出这些文件的节点**。")
    A(">   * 两者是同一条边的两个视角，所以下面的**出边表与入边表互为转置**。")
    A("> * 路径缩写：`<V>` = 工作目录（如 `data/5/`），`<REPO>` = 仓库根，`~` = home。")
    A("> * 每种边都带 `proof`（代码/文档出处）。**改流程后重跑脚本**；对不上就是图过期了。")
    A("")
    A("## 图")
    A("")
    A("![steps 依赖图](figs/dep-graph.png)")
    A("")
    A("同一张图的另外两种格式：`figs/dep-graph.dot`（Graphviz，装没装 `dot` 都能拿到别处渲染）、"
      "`figs/dep-graph.json`（机器可读）。")
    A("")
    A("画法说明：同一条**总线** = 一个「源文件夹 + 一类产物」到它的全部下游；"
      "线上的文字就是边权（文件位置），支线末端箭头指向「直接引用该文件的节点」。")
    A("")
    A("版面：**5 列，每列垂直居中** —— 第1列 `00_env`/`01_wholeboard_capture`/`02_asr`/（外部视频），"
      "第2列 `03_ocr`/`04_pictures`/`05_refine`，第3列 `06_tuneOcrAsr`，"
      "第4列 `07_tier1_tex`/`08_tier2_llm`，第5列 `09_test`。")
    A("")
    A("布线：竖线只走**列间空档**（所以永远不会压到节点盒子）；两端都在同一个空档的总线画成"
      "一根**竖干线**（标签折行放在空档里），跨空档的走**顶部/底部横向轨道**（标签放在轨道上），"
      "同一条轨道上 x 区间不重叠才共用。**同空档内的竖线 x 互不相同 → 不会有两条边共线重叠；"
      "所有交点都是正交十字。**")
    A("")
    A("> 图里画的是 data（实线彩色）、外部输入（绿）、外部资源（灰虚线）、代码依赖（红）四类；"
      "`09_test` 的只读引用按需求**不连边**，明细仍在下面的入边表里。"
      "**逐条明细（含代码出处）看下面的表。**")
    A("")

    A("## 节点")
    A("")
    A("| 节点（文件夹） | 角色 | 状态 |")
    A("|---|---|---|")
    for n in NODES:
        if n.fid == "__video__":
            continue
        if n.impl:
            status = "已就位"
        elif n.fid == "09_test":
            status = "⚠️ 程序未就位（**不在 run.sh 里**）"
        else:
            status = "⚠️ 程序未就位（run.sh 打印提示并跳过）"
        A(f"| `{n.fid}` | {n.role} | {status} |")
    A("| `(外部) 视频文件` | 用户提供的原始视频，落在 `<V>/` 但不属于任何步骤的产出 | 外部输入 |")
    A("")

    A("## 出边：输出文件位置 → 直接引用它的节点")
    A("")
    A("| 源节点 | 出边权（输出文件位置） | 连向的节点 | 边的种类 | 出处 / 备注 |")
    A("|---|---|---|---|---|")
    for (src, kind, files), dsts in out_groups.items():
        proofs = {e.proof for e in EDGES
                  if e.src == src and e.kind == kind and tuple(e.files) == files}
        notes = {e.note for e in EDGES
                 if e.src == src and e.kind == kind and tuple(e.files) == files and e.note}
        fl = "<br>".join(f"`{f}`" for f in files)
        dl = "、".join(f"`{cn(d)}`" for d in dsts)
        extra = "；".join(sorted(notes))
        proof = "；".join(sorted(proofs)) + (f"　*{extra}*" if extra else "")
        A(f"| `{cn(src)}` | {fl} | {dl} | {KIND_CN[kind]} | {proof} |")
    A("")

    A("## 入边：输入文件位置 ← 给出这些文件的节点")
    A("")
    A("| 目标节点 | 入边权（输入文件位置） | 来源节点 | 边的种类 | 出处 / 备注 |")
    A("|---|---|---|---|---|")
    for n in NODES:
        for e in in_groups.get(n.fid, []):
            fl = "<br>".join(f"`{f}`" for f in e.files)
            extra = f"　*{e.note}*" if e.note else ""
            A(f"| `{cn(n.fid)}` | {fl} | `{cn(e.src)}` | {KIND_CN[e.kind]} | {e.proof}{extra} |")
    A("")

    A("## 只出边 / 只入边的节点（一眼看出谁是源、谁是汇）")
    A("")
    producers = {e.src for e in EDGES}
    consumers = {e.dst for e in EDGES}
    only_out = [n.fid for n in NODES if n.fid in producers and n.fid not in consumers]
    only_in = [n.fid for n in NODES if n.fid in consumers and n.fid not in producers]
    src_sink = [n.fid for n in NODES if n.fid not in producers and n.fid not in consumers]
    A(f"* **只有出边**：{'、'.join('`%s`' % cn(x) for x in only_out) or '（无）'}"
      "　—　注意 `00_env` 与「(外部) 视频文件」的「输出」不是本流程产出："
      "前者是它负责就位的外部资源（灰色虚线），后者是用户给的原始视频（绿色）。")
    A(f"* **只有入边（纯消费者）**：{'、'.join('`%s`' % cn(x) for x in only_in) or '（无）'}")
    A(f"* **既无入边也无出边**：{'、'.join('`%s`' % cn(x) for x in src_sink) or '（无）'}")
    A("")
    A("> `05_refine` 与 `06_tuneOcrAsr` 都**没有自己的新文件**——它们就地改写上游的 "
      "`lines.json` / `ocr.json` / `asr.json`，所以出边权写的是**同一批文件位置**，"
      "靠 `keep` / `drop_reason` / `refine` 等字段区分「谁改的」。")
    A("")

    A("## 终止产物（有出边但没有下游消费者）")
    A("")
    A("| 步骤 | 文件位置 | 说明 |")
    A("|---|---|---|")
    for fid, f, why in TERMINAL:
        A(f"| `{fid}` | `{f}` | {why} |")
    A("")

    A("## 文件夹内部文件（不构成节点之间的边）")
    A("")
    A("| 文件夹 | 文件 | 说明 |")
    A("|---|---|---|")
    for fid, fs, why in INTERNAL:
        A(f"| `{fid}` | {'、'.join('`%s`' % f for f in fs)} | {why} |")
    A("")

    A("## Graphviz 源")
    A("")
    A("```dot")
    A((FIGS / "dep-graph.dot").read_text(encoding="utf-8").rstrip())
    A("```")
    A("")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    FIGS.mkdir(exist_ok=True)
    export_json(FIGS / "dep-graph.json")
    export_dot(FIGS / "dep-graph.dot")

    # 图在另一个模块里画（它比这一份长，单独放便于阅读）
    from dep_graph_figure import draw  # noqa: E402

    draw(NODES, EDGES, FIGS / "dep-graph.png")
    export_markdown(HERE / "依赖图.md")
