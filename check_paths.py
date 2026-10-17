#!/usr/bin/env python3
"""检查仓库里所有文件中**指向目录/文件的路径**是否正确。

    python check_paths.py            # 只报真错的
    python check_paths.py --all      # 连「预期不存在」的也逐条列出
    python check_paths.py --coverage # 额外列出「从没被任何文件提到过」的目录/文件

查三类东西：
  1. **步骤文件夹名集合**：正文里出现的每个 `steps/<名字>` 是否真有这个目录
     （这条最要紧——重命名/改编号之后最容易留下旧名）
  2. **路径引用**：Markdown 链接、反引号路径、裸写的仓库内路径、Python 里拼的路径
     ——逐条判断存不存在（区分「真不存在」和「预期不存在」）
  3. （可选）**覆盖率**：`steps/` 下有没有目录/文件从没被任何文档提到

预期不存在 = 不算错，但要看得到：工作目录产物（`<V>/…`）、`data/`、`~/`、
约定但**尚未实现**的入口程序（`05_refine/tune_ocr_asr.py`、`06_assemble/assemble_figures.py`）、
`archive/` 里的历史引用。

退出码：0 = 没真错；1 = 有指向不存在路径的死引用。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SKIP_DIRS = {".git", "data", "__pycache__", ".venv", "node_modules", "output", ".mypy_cache"}
TEXT_EXT = {".md", ".py", ".sh", ".txt", ".tex", ".json", ".yml", ".yaml", ".toml",
            ".cfg", ".ini", ""}
REPO_TOP = ("steps/", "eval/", "archive/", "yolo26/")
# 工作目录里由流程产出的东西（不在仓库里，属预期不存在）
WORKDIR_ARTIFACTS = ("lines/", "boards/", "pictures/", "build/", "build2/",
                     "llm_raw/", "_chunks/", "logs/", "figs/")
UNIMPLEMENTED = ("05_refine/tune_ocr_asr.py", "06_assemble/assemble_figures.py")
# 历史布局：正文里明确标注「原在 …」的旧目录，不算错（存档见括号里的现路径）
HISTORICAL = {"yolo26/version1": "历史目录（队友初始脚本，现存档在 yolo26/reference/）",
              "steps/05_refine/refine_lines.py": "已归档（2026-10-16 步骤重排，现存 archive/refine_lines.py）",
              "06_tuneOcrAsr": "旧目录（2026-10-16 改名 06_assemble，旧说明在 archive/tuneOcrAsr_README.md）",
              # 2026-10-17 板级换代：旧「按行切」实现整体退役（new/ 沙盒提升为
              # 正式实现，见 01_wholeboard_capture/CAPTURE_GUIDE.md）。设计文档里
              # 叙述这段历史的引用不算悬空。
              "steps/01_wholeboard_capture/board_lines_batch.py":
                  "旧按行切外层（板级换代退役；叙述见 yolo26/reference/README.md）",
              "steps/01_wholeboard_capture/board_timeline.py":
                  "旧按行切内层（板级换代退役；历史分析见 黑板与幻灯片识别方案.md §3.10）",
              "steps/01_wholeboard_capture/pyenv.py":
                  "旧按行切的 DBNet 解释器定位（板级换代退役；历史见 experience.md §3.7）"}


def text_files() -> list[Path]:
    out = []
    for p in ROOT.rglob("*"):
        if not p.is_file() or any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.suffix.lower() in TEXT_EXT or p.name in {".gitignore", ".gitattributes"}:
            try:
                p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            out.append(p)
    return sorted(out)


def normalize(tok: str) -> str:
    tok = tok.strip().strip("`'\"（）()【】「」《》")
    tok = re.sub(r"::[A-Za-z_][\w.]*\(?\)?$", "", tok)   # path::symbol()
    tok = re.sub(r":[A-Za-z_][\w.]*\(?\)?$", "", tok)     # path:symbol()
    tok = re.sub(r":\d+(-\d+)?$", "", tok)               # path:123
    tok = re.sub(r"\($", "", tok)                        # path(
    tok = tok.split("#")[0].split("?")[0]
    return tok.rstrip("，。、；：）)】」》>.,;:")


def is_placeholder(tok: str) -> bool:
    return (any(c in tok for c in "<>{}$*?[]\\") or "…" in tok or "..." in tok
            or tok.startswith(("http", "mailto", "#", "/")) or "://" in tok)


def is_external(tok: str) -> bool:
    """HF 仓库名 / PyPI 名 / 系统路径之类，不是仓库内路径。"""
    first = tok.split("/")[0]
    return (first in {"Systran", "PaddlePaddle", "ultralytics", "openfun", "Identity-H",
                      "ToUnicode", "refs", "socks5", "CLIP", "models", "triton",
                      "huggingface_hub", "ysyecust", "docs"}
            or tok.startswith(("~/", "/mnt", "/tmp", "/etc", "/usr", "/dev"))
            or not re.match(r"^[\w.\-]+/", tok))


def must_exist(src: Path, tok: str, kind: str) -> bool:
    """必须存在的只有两种：以仓库顶层目录开头的路径、以及 Markdown 相对链接。

    像 `images/`、`prompts/notes.zh.txt` 这种正文简写（相对当前文件）不算——
    它们本来就是随手写的片段，不是链接。
    """
    if tok.startswith(REPO_TOP):
        return True
    if kind != "md 链接":
        return False
    try:
        return bool(resolve(src, tok).relative_to(ROOT).parts)
    except ValueError:
        return False


def expected_missing(tok: str, src: Path) -> str | None:
    if tok.startswith(WORKDIR_ARTIFACTS) or "/" in tok and tok.split("/")[0] in {
            "lines", "boards", "pictures", "build", "build2", "llm_raw", "logs", "data"}:
        return "工作目录产物（不入库）"
    if tok.startswith("data/") or tok.startswith("../data/"):
        return "本机数据目录（不入库）"
    if tok.endswith((".pt", ".pth", ".onnx", ".bin", ".safetensors")):
        return "模型权重（本机下载资源，不入库；代码里是候选搜索路径）"
    if tok == "steps/03_ocr/api_config.json":
        return "用户自建的 API 密钥配置（gitignore；样例是 api_config.example.json）"
    if "exp-a.txt" in tok:
        return "文档里的示例文件（让你 cp 出来改的）"
    for pref, why in HISTORICAL.items():
        if tok == pref or tok.startswith(pref + "/"):
            return why
    if tok.rstrip("/") in {"eval/results", "src", "board"}:
        return "历史布局/输出目录（现已不存在）"
    if any(u in tok for u in UNIMPLEMENTED):
        return "约定但未实现（run.sh 会跳过）"
    if "archive" in src.parts:
        return "archive/ 里的历史引用"
    if tok.startswith("../"):
        return "仓库之外"
    return None


def resolve(src: Path, tok: str) -> Path:
    base = ROOT if tok.startswith(REPO_TOP) else src.parent
    return (base / tok).resolve()


def collect(src: Path, text: str) -> list[tuple[str, str, int]]:
    out: list[tuple[str, str, int]] = []

    def add(kind: str, tok: str, pos: int) -> None:
        tok = normalize(tok)
        if not tok or is_placeholder(tok) or is_external(tok):
            return
        out.append((kind, tok, text[:pos].count("\n") + 1))

    for m in re.finditer(r"\]\(([^)\s]+)\)", text):
        add("md 链接", m.group(1), m.start())
    for m in re.finditer(r"`([^`\n]+)`", text):
        raw = m.group(1)
        if "/" not in raw or " " in raw:
            continue
        for part in re.split(r"[、,，]", raw):      # `A、B`.py 这种并列
            add("反引号", part, m.start())
    for m in re.finditer(r"(?<![\w/`.\-])((?:steps|eval|archive|yolo26)/[\w./\-]+)", text):
        add("裸路径", m.group(1), m.start())
    if src.suffix == ".py":
        for m in re.finditer(r'"steps"\s*/\s*"([^"]+)"', text):
            add("py 拼接", f"steps/{m.group(1)}", m.start())
        for m in re.finditer(r'"((?:0\d|09)_\w+/[\w.]+)"', text):
            add("py 拼接", f"steps/{m.group(1)}", m.start())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="连预期不存在的也列出来")
    ap.add_argument("--coverage", action="store_true", help="列出从没被提到的目录/文件")
    args = ap.parse_args()

    files = text_files()
    ok = 0
    bad: list[tuple[Path, int, str, str]] = []
    skipped: list[tuple[Path, int, str, str]] = []
    folders: dict[str, list[tuple[Path, int]]] = {}
    seen: set[tuple[str, str]] = set()

    for src in files:
        text = src.read_text(encoding="utf-8")
        if "archive" in src.parts:
            continue  # 归档里的历史文档引用旧目录名，是预期
        for m in re.finditer(r"steps/(\w+)(?![\w.])", text):
            folders.setdefault(m.group(1), []).append(
                (src.relative_to(ROOT), text[:m.start()].count("\n") + 1))
        for kind, tok, line in collect(src, text):
            key = (str(src.relative_to(ROOT)), tok)
            if key in seen:
                continue
            seen.add(key)
            if resolve(src, tok).exists():
                ok += 1
                continue
            if not must_exist(src, tok, kind):
                skipped.append((src.relative_to(ROOT), line, tok,
                                expected_missing(tok, src) or "正文里的简写/非仓库路径"))
                continue
            why = expected_missing(tok, src)
            (skipped if why else bad).append((src.relative_to(ROOT), line, tok,
                                              why or kind))

    real_dirs = {p.name for p in (ROOT / "steps").iterdir()
                 if p.is_dir() and p.name != "__pycache__"}
    ghost = {f: v for f, v in folders.items() if f not in real_dirs}

    print(f"扫了 {len(files)} 个文本文件\n")

    print("① steps/ 目录名检查")
    print(f"   实际目录 {len(real_dirs)} 个：{'、'.join(sorted(real_dirs))}")
    if ghost:
        print(f"   ❌ 正文里出现了不存在的目录名 {len(ghost)} 个：")
        for f, hits in sorted(ghost.items()):
            where = "、".join(f"{p}:{ln}" for p, ln in hits[:3])
            more = f"（共 {len(hits)} 处）" if len(hits) > 3 else ""
            print(f"      steps/{f}  ← {where}{more}")
    else:
        print("   ✅ 正文引用的每个 steps/ 名字都真实存在")

    print("\n② 路径引用检查")
    print(f"   存在 {ok} 条 ｜ 预期不存在 {len(skipped)} 条 ｜ "
          f"**指向不存在的 {len(bad)} 条**")
    if bad:
        print("   ❌ 需要改：")
        for f, ln, tok, kind in bad:
            print(f"      {f}:{ln}  [{kind}]  {tok}")
    else:
        print("   ✅ 没有指向不存在路径的引用")

    if skipped and args.all:
        print(f"\n   ℹ️ 预期不存在（{len(skipped)} 条）：")
        for f, ln, tok, why in skipped:
            print(f"      {f}:{ln}  {tok}   —— {why}")

    if args.coverage:
        mentioned = " ".join((ROOT / f).read_text(encoding="utf-8", errors="ignore")
                             for f in [str(p.relative_to(ROOT)) for p in files])
        print("\n③ 覆盖率：steps/ 下从没被任何文件提到的目录/文件")
        orphan = []
        for p in sorted((ROOT / "steps").rglob("*")):
            if p.name == "__pycache__" or "__pycache__" in p.parts:
                continue
            rel = p.relative_to(ROOT).as_posix()
            if p.is_dir() and p.name in {"figs"}:
                continue
            if (rel not in mentioned and p.name not in mentioned
                    and p.stem not in mentioned):
                orphan.append(rel)
        if orphan:
            for o in orphan:
                print(f"      {o}")
        else:
            print("      （无）")

    return 1 if bad or ghost else 0


if __name__ == "__main__":
    sys.exit(main())
