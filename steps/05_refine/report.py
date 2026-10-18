r"""把 fuse.json 渲染成人能读的 Markdown 报告。

为什么要有它：`fuse.json` 是契约（给档1 吃），但**人要看**的时候全是 JSON
嵌套、LaTeX 转义、`src=asr:u0123` 这种内部 id——评审/自查根本读不动。
这里只做「翻译」，不做任何判断：节 → 小标题，块 → 时间轴条目，公式原样
放进代码块，讲稿按原话贴出，每条都带来源 id 与时间质量，方便对照审计。

用法：
    python steps/05_refine/report.py data/1
    # → data/1/互证报告.md
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

KIND_LABEL = {
    "speech": "讲稿",
    "formula": "公式",
    "text": "文本",
    "title": "标题",
    "example": "例题",
    "figure": "图",
}
QUALITY_LABEL = {
    "phrase": "短语级",
    "unit": "句级",
    "interpolated": "插值",
    "board_only": "仅板时刻",
    "unknown": "未知",
}


def _t(sec: float | None) -> str:
    if sec is None:
        return "?"
    m, s = divmod(int(round(sec)), 60)
    return f"{m}:{s:02d}"


def _dur(a: float, b: float | None) -> str:
    if b is None or b <= a:
        return _t(a)
    return f"{_t(a)}–{_t(b)}"


def render(doc: dict, video: str) -> str:
    meta = doc.get("meta") or {}
    secs = doc.get("sections") or []
    blocks = [b for s in secs for b in s.get("blocks") or []]
    speech = [b for b in blocks if b.get("kind") == "speech"]
    formulas = [b for b in blocks if b.get("kind") in ("formula", "example")]
    q = Counter(str(b.get("time_quality") or "unknown") for b in blocks)
    warns = doc.get("warnings") or []
    n_suspect = sum(1 for w in warns if str(w.get("code")) == "asr_suspect_dropped")

    L: list[str] = []
    L.append("# 互证结果（`fuse.json` 可读版）")
    L.append("")
    L.append(f"- 视频：`{video}`")
    L.append(f"- 时长：{_t(meta.get('duration'))}　模型档："
             f"`{(meta.get('model') or {}).get('profile', '?')}`"
             f"（{(meta.get('model') or {}).get('name', '?')}）"
             f"　LLM 调用：{meta.get('llm_calls', 0)} 次")
    L.append(f"- 节数：**{len(secs)}**　块数：**{len(blocks)}**"
             f"（讲稿 {len(speech)} / 公式 {len(formulas)}）")
    L.append("- 时间质量：" + "　".join(
        f"{QUALITY_LABEL.get(k, k)} {v}" for k, v in q.most_common()))
    if n_suspect:
        L.append(f"- ⚠️ 已剔除可疑转写段：{n_suspect} 批（复读/静音幻觉，"
                 "详见 `fuse.audit.json`）")
    L.append("")
    L.append("> 括号里的时间是该块**对齐到讲稿**的时刻；"
             "带 `·插值` 的是按板内阅读顺序估的，不是精确值。")
    L.append("")

    for s in secs:
        L.append(f"## 第 {s.get('id')} 节　{s.get('title') or '（无标题）'}")
        L.append("")
        L.append(f"`{_dur(s.get('t_start'), s.get('t_end'))}`　"
                 f"块 {len(s.get('blocks') or [])}　"
                 f"板 `{'`、`'.join(s.get('boards') or []) or '—'}`")
        L.append("")
        for b in s.get("blocks") or []:
            kind = KIND_LABEL.get(str(b.get("kind")), str(b.get("kind")))
            ql = QUALITY_LABEL.get(str(b.get("time_quality")), "")
            tag = f"{kind} {_t(b.get('t'))}" + (f"·{ql}" if ql else "")
            src = b.get("src") or ",".join(b.get("sources") or [])
            text = str(b.get("text") or "").strip()
            if b.get("kind") in ("formula", "example"):
                L.append(f"**{tag}**　`{src}`")
                L.append("")
                L.append("```latex")
                L.append(text)
                L.append("```")
            elif b.get("kind") == "speech":
                one = " ".join(text.split())
                L.append(f"- **{tag}**　{one}　`{src}`")
            else:
                one = " ".join(text.split())
                L.append(f"- **{tag}**　{one}　`{src}`")
        L.append("")

    codes = Counter(str(w.get("code")) for w in warns)
    if codes:
        L.append("## 警告汇总（共 " + str(len(warns)) + " 条）")
        L.append("")
        L.append("| 类别 | 条数 | 说明 |")
        L.append("|---|---:|---|")
        desc = {
            "asr_suspect_dropped": "可疑转写段已剔除（复读/静音幻觉）",
            "hotword_regression": "热词表里的术语在输入里仍是错形（热词不回溯修旧 JSON）",
            "latex_brace_unbalanced": "OCR 的 latex 花括号不配平（档1 会逐条试编译降级）",
            "latex_env_unbalanced": "latex 环境不配对",
            "latex_paren_unbalanced": "latex 定界符不成对",
            "board_time_unknown": "板页没有 t_done，时间不可知",
            "board_ocr_missing": "某块板没有 OCR 结果",
        }
        for code, n in codes.most_common():
            L.append(f"| `{code}` | {n} | {desc.get(code, '')} |")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="fuse.json → 可读 Markdown 报告")
    ap.add_argument("workdir", type=Path)
    ap.add_argument("--fuse", default="fuse.json")
    ap.add_argument("--out", default="互证报告.md")
    args = ap.parse_args(argv)

    wd = args.workdir
    fp = wd / args.fuse
    if not fp.is_file():
        print(f"找不到 {fp}（先跑 ④.5 互证）", file=sys.stderr)
        return 1
    doc = json.loads(fp.read_text(encoding="utf-8"))
    video = str((doc.get("meta") or {}).get("video") or "?")
    out = wd / args.out
    out.write_text(render(doc, Path(video).name), encoding="utf-8")
    n = len(doc.get("sections") or [])
    print(f"  ✓ {n} 节 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
