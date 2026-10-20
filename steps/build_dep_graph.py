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
    Node("01_wholeboard_capture", "整板捕获：写完一块板截一张图（boards.json）"),
    Node("02_asr", "语音转写（带时间戳；热词唯一被量出收益的开关）"),
    Node("03_ocr", "整板 OCR：每板区域 LaTeX（board_ocr/）"),
    Node("04_pictures", "抽板书手绘图：切图 → 筛文字 → --prune 只留真图"),
    Node("05_refine", "⑤ OCR×ASR 互证 + 按 ASR 嵌图（L1–L4；产 fuse.json，不改上游）", "opt"),
    Node("07_json_to_tex", "⑦ JSON to TeX：fuse.json → notes.tex（调 API；可点击时间戳）"),
    Node("08_text_to_pdf", "⑧ Text to PDF：本地编译 notes.tex → build/notes.pdf（零改动）"),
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
    # ── 外部输入 ────────────────────────────────────────────────
    Edge("__video__", "01_wholeboard_capture", [f"{V}/<name>.mp4（用户提供）"], "external",
         "run.sh 1/8", "整板采集直接读视频"),
    Edge("__video__", "02_asr", [f"{V}/<name>.mp4（用户提供）"], "external",
         "run.sh 2/8", "只取音轨"),

    # ── 00_env：外部资源就位 ────────────────────────────────────
    Edge("00_env", "01_wholeboard_capture",
         [f"{R}/yoloe-26s-seg.pt", f"{R}/mobileclip2_b.ts",
          "~/venvs/paddle_det/bin/python"], "resource",
         "weights.py / 01 README", "MODELS.md"),
    Edge("00_env", "02_asr",
         ["HF_HOME 里的 faster-whisper-large-v3-turbo-ct2"], "resource",
         "asr_whisper.py", "MODELS.md"),
    Edge("00_env", "03_ocr",
         ["HF_HOME 里的 PaddleOCR-VL-1.6"], "resource", "ocr_paddle.py", "MODELS.md"),
    Edge("00_env", "05_refine",
         ["~/llm/models/Qwen3-8B-Q4_K_M.gguf（可选：--profile local）"],
         "resource", "05 README", "api profile 不需要本地模型"),
    Edge("00_env", "07_json_to_tex",
         ["~/llm/bin13/llama-b11382/llama-server（默认）",
          "TIER2_API（可选：--TEXapi）"], "resource", "07 README", "MODELS.md"),
    Edge("00_env", "08_text_to_pdf", ["~/bin/tectonic"], "resource",
         "text_to_pdf.py:find_tectonic", "MODELS.md #8"),

    # ── 01 / 03 / 04 的出边 ────────────────────────────────────
    Edge("01_wholeboard_capture", "03_ocr",
         [f"{V}/boards/**/*.png", f"{V}/boards.json"], "data",
         "board_ocr.py / run.sh 3-8"),
    Edge("01_wholeboard_capture", "04_pictures",
         [f"{V}/boards/**/*.png", f"{V}/boards.json"], "data",
         "extract_pictures.py"),
    Edge("01_wholeboard_capture", "05_refine",
         [f"{V}/boards.json"], "data", "ingest.py（板窗口 t_start/t_done）"),
    Edge("03_ocr", "05_refine",
         [f"{V}/board_ocr/*.board_ocr.json", f"{V}/ocr.json"], "data",
         "ingest.py"),
    Edge("03_ocr", "04_pictures",
         [f"{V}/ocr.json（可选：确认哪些框是文字）"], "data", "04 README"),
    Edge("04_pictures", "05_refine",
         [f"{V}/pictures.json", f"{V}/pictures/fig_*.png"], "data",
         "05_refine/figures.py（按 ASR 时间插块）"),
    Edge("02_asr", "05_refine",
         [f"{V}/asr.json"], "data", "ingest.py"),
    Edge("02_asr", "09_test", [f"{V}/asr.json（只读）"], "readonly", "09 README"),
    Edge("03_ocr", "09_test", [f"{V}/board_ocr/（只读）"], "readonly", "09 README"),

    # ── 05 的出边 ──────────────────────────────────────────────
    Edge("05_refine", "07_json_to_tex",
         [f"{V}/fuse.json", f"{V}/fuse.audit.json"], "data",
         "07 README / json_to_tex.py"),
    Edge("05_refine", "09_test",
         [f"{V}/fuse.json（只读）"], "readonly", "09 README"),

    # ── 07 的出边 ──────────────────────────────────────────────
    Edge("07_json_to_tex", "08_text_to_pdf", [f"{V}/notes.tex"], "data",
         "run.sh 8/8 / text_to_pdf.py"),
    Edge("07_json_to_tex", "09_test",
         [f"{V}/notes.tex、{V}/tier1.json（只读）"], "readonly", "09 README"),

    # ── 08 的出边 ──────────────────────────────────────────────
    Edge("08_text_to_pdf", "09_test",
         [f"{V}/build/notes.pdf（只读）"], "readonly", "09 README"),
]

# 各文件夹内部/终止产物（不构成节点之间的边，列出来免得被当成漏边）
TERMINAL = [
    ("02_asr", f"{V}/<name>.srt", "字幕副产物，全仓库没有消费者"),
    ("04_pictures", f"{V}/pictures/fig_XXXX.png、{V}/pictures.json", "被 05 消费"),
    ("07_json_to_tex", f"{V}/tier1.json、{V}/llm_raw/", "调试/评测快照"),
    ("08_text_to_pdf", f"{V}/build/notes.pdf", "交付物（另被 09 只读引用）"),
    ("01_wholeboard_capture", f"{V}/_chunks/**", "单块中间产物，成功结束即整目录删除（--keep-tmp 可留）"),
]

INTERNAL = [
    ("02_asr", "steps/02_asr/hotwords-default.txt", "热词表；HOTWORDS 环境变量是它的覆盖"),
    ("07_json_to_tex", "steps/07_json_to_tex/prompts/notes.zh.txt", "prompt 模板（改它不用碰代码）"),
    ("07_json_to_tex", ["steps/07_json_to_tex/build_tex.py", "steps/07_json_to_tex/build_tex_boards.py"],
     "确定性 TeX 构建与时间戳宏，同目录 import"),
    ("01_wholeboard_capture",
     ["steps/01_wholeboard_capture/weights.py"],
     "YOLOE 权重定位，供本步骤内部共用"),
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
      "第2列 `03_ocr`/`04_pictures`，第3列 `05_refine`，"
      "第4列 `07_json_to_tex`，第5列 `08_text_to_pdf`/`09_test`。")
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
    A("> `05_refine` = OCR×ASR 互证互补 **+ 按 ASR 时间嵌图**（`figures.py`）；"
      "独立 ⑥ 已并入 ⑤。`07_json_to_tex` 调 API 出带可点击时间戳的 TeX，"
      "`08_text_to_pdf` 只做本地编译、零改动。")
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
