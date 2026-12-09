# -*- coding: utf-8 -*-
"""生态导出模块：
1. Obsidian / Notion 兼容 Markdown + 插图打包（.zip）
2. 原生 Anki 2.1 闪卡包（.apkg，零第三方依赖，支持 MathJax 公式与 ⑥b 反例卡）
"""
from __future__ import annotations

import hashlib
import html
import io
import json
import re
import sqlite3
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

from . import vault
from .cheatsheet import _CORE_ENV_RE, _ENV_CN, _strip_doc_body, extract_lecture_essentials

_IMG_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
_CAPTION_RE = re.compile(r"\\caption\{([^}]*)\}")
_FIGURE_RE = re.compile(r"\\begin\{figure\}(?:\[[^\]]*\])?(.*?)\\end\{figure\}", re.S)


def _safe_name(name: str) -> str:
    s = re.sub(r'[\\/:*?"<>|]+', "_", name).strip(" .")
    return s or "lecture"


def _tex_to_markdown(
    tex: str,
    ldir: Path,
    lecture_prefix: str,
    assets_map: dict[str, Path],
) -> str:
    """将 Lecture2Tex notes.tex 转为兼容 Obsidian / Notion 的 Markdown。"""
    body = _strip_doc_body(tex)

    # 1. figure 环境 → Markdown 图片 + 题注，并收集图片资源
    def _repl_figure(m: re.Match) -> str:
        blk = m.group(1)
        im = _IMG_RE.search(blk)
        cap_m = _CAPTION_RE.search(blk)
        cap = (cap_m.group(1) if cap_m else "").strip()
        if not im:
            return ""
        rel = im.group(1).strip()
        src = (ldir / rel).resolve()
        try:
            src.relative_to(ldir.resolve())
        except ValueError:
            return ""
        if not src.is_file():
            # 尝试补常见扩展名
            for ext in (".png", ".jpg", ".jpeg", ".webp", ".pdf"):
                cand = src.with_suffix(ext)
                if cand.is_file():
                    src = cand
                    break
        if not src.is_file():
            return f"\n> [插图未找到: {rel}]\n"
        asset_name = f"{lecture_prefix}_{src.name}"
        assets_map[f"assets/{asset_name}"] = src
        alt = cap or src.stem
        line = f"\n![{alt}](assets/{asset_name})\n"
        if cap:
            line += f"*{cap}*\n"
        return line

    body = _FIGURE_RE.sub(_repl_figure, body)

    # 2. 独立 \includegraphics
    def _repl_img(m: re.Match) -> str:
        rel = m.group(1).strip()
        src = (ldir / rel).resolve()
        if src.is_file():
            asset_name = f"{lecture_prefix}_{src.name}"
            assets_map[f"assets/{asset_name}"] = src
            return f"\n![{src.stem}](assets/{asset_name})\n"
        return ""

    body = _IMG_RE.sub(_repl_img, body)

    # 3. 标题层级
    body = re.sub(r"\\section\*?\{([^}]+)\}", r"\n## \1\n", body)
    body = re.sub(r"\\subsection\*?\{([^}]+)\}", r"\n### \1\n", body)
    body = re.sub(r"\\subsubsection\*?\{([^}]+)\}", r"\n#### \1\n", body)
    body = re.sub(r"\\paragraph\*?\{([^}]+)\}", r"\n**\1** ", body)

    # 4. 定理/定义/证明/例题 → Obsidian Callout 语法（Notion 亦优雅降级为引用块）
    callout_map = {
        "definition": ("info", "定义"),
        "theorem": ("abstract", "定理"),
        "proposition": ("abstract", "命题"),
        "lemma": ("abstract", "引理"),
        "corollary": ("abstract", "推论"),
        "remark": ("note", "注"),
        "example": ("example", "例"),
        "proof": ("tip", "证明"),
    }

    def _repl_env(m: re.Match) -> str:
        env = m.group(1)
        opt = (m.group(2) or "").strip()
        inner = m.group(3).strip()
        kind, cn = callout_map.get(env, ("note", env))
        head = f"> [!{kind}] {cn}" + (f"：{opt}" if opt else "")
        quoted = "\n".join("> " + ln if ln.strip() else ">" for ln in inner.splitlines())
        return f"\n{head}\n{quoted}\n"

    env_pat = re.compile(
        r"\\begin\{(definition|theorem|proposition|lemma|corollary|remark|example|proof)\}"
        r"(?:\[([^\]]*)\])?(.*?)\\end\{\1\}",
        re.S,
    )
    body = env_pat.sub(_repl_env, body)

    # 5. 展示公式统一为 $$...$$
    def _clean_eq(m: re.Match) -> str:
        inner = re.sub(r"\\label\{[^}]*\}", "", m.group(1)).strip()
        return f"\n$$\n{inner}\n$$\n"

    def _clean_align(m: re.Match) -> str:
        inner = re.sub(r"\\label\{[^}]*\}", "", m.group(2)).strip()
        return "\n$$\n\\begin{aligned}\n" + inner + "\n\\end{aligned}\n$$\n"

    body = re.sub(r"\\\[(.*?)\\\]", lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n", body, flags=re.S)
    body = re.sub(
        r"\\begin\{equation\*?\}(.*?)\\end\{equation\*?\}",
        _clean_eq,
        body,
        flags=re.S,
    )
    body = re.sub(
        r"\\begin\{(align|gather)\*?\}(.*?)\\end\{\1\*?\}",
        _clean_align,
        body,
        flags=re.S,
    )

    # 6. 列表与常见行内格式
    body = re.sub(r"\\begin\{(itemize|enumerate)\}(?:\[[^\]]*\])?", "", body)
    body = re.sub(r"\\end\{(itemize|enumerate)\}", "", body)
    body = re.sub(r"^\s*\\item(?:\[([^\]]*)\])?\s*", lambda m: f"- **{m.group(1)}** " if m.group(1) else "- ", body, flags=re.M)
    body = re.sub(r"\\textbf\{([^}]*)\}", r"**\1**", body)
    body = re.sub(r"\\emph\{([^}]*)\}", r"*\1*", body)
    body = re.sub(r"\\textit\{([^}]*)\}", r"*\1*", body)
    body = re.sub(r"\\texttt\{([^}]*)\}", r"`\1`", body)
    body = re.sub(r"\\(label|ref|eqref|pageref)\{([^}]*)\}", "", body)
    body = re.sub(r"\\(begin|end)\{center\}", "", body)
    body = re.sub(r"\\(vspace|hspace)\*?\{[^}]*\}", "", body)
    body = re.sub(r"\\(newpage|clearpage|noindent|medskip|bigskip|smallskip)\b", "", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


def _resolve_target_lectures(course_id: str | None = None, lecture_id: str | None = None) -> tuple[str, list[dict[str, Any]]]:
    all_lecs = vault.list_lectures()
    if lecture_id:
        lecs = [x for x in all_lecs if x["id"] == lecture_id]
        if not lecs:
            raise ValueError("未找到指定讲次")
        return lecs[0]["title"], lecs
    if course_id:
        lecs = [x for x in all_lecs if x["course_id"] == course_id or x["course"] == course_id]
        if not lecs:
            raise ValueError("未找到指定课程")
        return lecs[0]["course"], lecs
    raise ValueError("请指定 course_id 或 lecture_id")


def export_markdown_zip(
    *,
    course_id: str | None = None,
    lecture_id: str | None = None,
) -> tuple[str, bytes]:
    """导出 Obsidian / Notion 兼容 Markdown + 图片资产 .zip 包。"""
    bundle_name, lecs = _resolve_target_lectures(course_id=course_id, lecture_id=lecture_id)
    assets_map: dict[str, Path] = {}
    md_files: list[tuple[str, str, str]] = []  # (filename, title, content)

    for idx, lec in enumerate(lecs, 1):
        ldir = vault.resolve_lecture_dir(lec["id"])
        if ldir is None:
            continue
        tex_path = ldir / "notes.tex"
        if not tex_path.is_file():
            continue
        tex = tex_path.read_text(encoding="utf-8", errors="replace")
        prefix = f"L{lec.get('no') or idx:02d}"
        md_body = _tex_to_markdown(tex, ldir, prefix, assets_map)
        frontmatter = (
            "---\n"
            f"title: \"{lec['title']}\"\n"
            f"course: \"{lec['course']}\"\n"
            f"lecture_no: {lec.get('no') or idx}\n"
            "tags:\n"
            "  - Lecture2Tex\n"
            f"  - \"{_safe_name(lec['course'])}\"\n"
            "---\n\n"
            f"# {lec['title']}\n\n"
        )
        fname = f"{prefix}_{_safe_name(lec['title'])}.md"
        md_files.append((fname, lec["title"], frontmatter + md_body + "\n"))

    if not md_files:
        raise ValueError("所选范围暂无可导出的 notes.tex")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 目录索引（Obsidian 双链 + 标准 Markdown 链接）
        readme_lines = [
            f"# {bundle_name}",
            "",
            "> 由 **记学 (Lecture2Tex)** 导出 · 兼容 Obsidian / Notion（公式保留 `$...$` / `$$...$$`，图片位于 `assets/`）。",
            "",
            "## 讲义目录",
            "",
        ]
        for fname, title, content in md_files:
            stem = Path(fname).stem
            readme_lines.append(f"- [[{stem}|{title}]]（[{fname}](./{fname})）")
            zf.writestr(fname, content.encode("utf-8"))
        zf.writestr("README.md", ("\n".join(readme_lines) + "\n").encode("utf-8"))
        for arc_name, src_path in assets_map.items():
            try:
                zf.write(src_path, arc_name)
            except OSError:
                pass

    dl_name = f"{_safe_name(bundle_name)}_Obsidian_Notion.zip"
    return dl_name, buf.getvalue()


# ------------------------------------------------------------------ Anki .apkg ---
def _latex_to_anki_mathjax(text: str) -> str:
    """将 $...$ / $$...$$ 转为 Anki 原生 MathJax 语法 \\(...\\) / \\[...\\]，并转义 HTML。"""
    # 先切分展示公式和行内公式
    tokens = re.split(r"(\$\$.*?\$\$|\\\[.*?\\\]|\$[^$\n]+\$)", text, flags=re.S)
    out: list[str] = []
    for i, tok in enumerate(tokens):
        if i % 2 == 1:
            if tok.startswith("$$") and tok.endswith("$$"):
                inner = tok[2:-2].strip()
                out.append(r"\[" + html.escape(inner) + r"\]")
            elif tok.startswith(r"\[") and tok.endswith(r"\]"):
                inner = tok[2:-2].strip()
                out.append(r"\[" + html.escape(inner) + r"\]")
            elif tok.startswith("$") and tok.endswith("$"):
                inner = tok[1:-1].strip()
                out.append(r"\(" + html.escape(inner) + r"\)")
            else:
                out.append(html.escape(tok))
        else:
            p = tok
            p = re.sub(r"\\textbf\{([^}]*)\}", r"\1", p)
            p = re.sub(r"\\emph\{([^}]*)\}", r"\1", p)
            p = re.sub(r"\\textit\{([^}]*)\}", r"\1", p)
            p = re.sub(r"\\texttt\{([^}]*)\}", r"\1", p)
            out.append(html.escape(p).replace("\n", "<br>"))
    return "".join(out)


def _extract_anki_cards(lecs: list[dict[str, Any]]) -> list[dict[str, str]]:
    """从选定讲次抽取高质量记忆闪卡（定义/定理/关键公式/⑥b 易错反例）。"""
    cards: list[dict[str, str]] = []
    for lec in lecs:
        ldir = vault.resolve_lecture_dir(lec["id"])
        if ldir is None:
            continue
        ess = extract_lecture_essentials(
            ldir, lec["title"], include_formulas=True, include_pitfalls=True, max_items=18
        )
        tag = _safe_name(lec["course"]).replace(" ", "_")

        # 1. 定理 / 定义 / 命题 / 引理 / 推论卡
        for it in ess["items"]:
            title = it["title"]
            body = it["body"]
            front = f"<b>[{html.escape(lec['title'])}]</b><br>{_latex_to_anki_mathjax(title)}<br><small>请陈述其核心内容与适用条件</small>"
            back = _latex_to_anki_mathjax(body)
            cards.append({"front": front, "back": back, "tags": f"Lecture2Tex {tag} {it['kind']}"})

        # 2. ⑥b 校验反例 / 易错辨析卡（高含金量）
        for p in ess["pitfalls"]:
            front = (
                f"<b>⚠ 易错辨析 · {html.escape(lec['title'])}</b><br>"
                f"{_latex_to_anki_mathjax(p['title'])}：常见漏条件/推导陷阱是什么？"
            )
            back = _latex_to_anki_mathjax(p["desc"])
            if p.get("counterexample"):
                back += "<hr><b>反例：</b>" + _latex_to_anki_mathjax(p["counterexample"])
            cards.append({"front": front, "back": back, "tags": f"Lecture2Tex {tag} pitfall"})

    return cards


def _build_anki_apkg_bytes(deck_name: str, cards: list[dict[str, str]]) -> bytes:
    """用 Python 标准库生成标准 Anki 2.1 .apkg（collection.anki2 + media）。"""
    now = int(time.time())
    deck_id = int(hashlib.sha1(deck_name.encode("utf-8")).hexdigest()[:12], 16) % (10**12) + 1000
    model_id = 1607392319

    models = {
        str(model_id): {
            "id": model_id,
            "name": "Lecture2Tex-Basic",
            "type": 0,
            "mod": now,
            "usn": -1,
            "sortf": 0,
            "did": deck_id,
            "tmpls": [{
                "name": "Card 1",
                "ord": 0,
                "qfmt": "{{Front}}",
                "afmt": "{{FrontSide}}<hr id=answer>{{Back}}",
                "bqfmt": "",
                "bafmt": "",
                "did": None,
                "bfont": "",
                "bsize": 0,
            }],
            "flds": [
                {"name": "Front", "ord": 0, "sticky": False, "rtl": False, "font": "Arial", "size": 18, "media": []},
                {"name": "Back", "ord": 1, "sticky": False, "rtl": False, "font": "Arial", "size": 16, "media": []},
            ],
            "css": (
                ".card { font-family: -apple-system, 'PingFang SC', 'Microsoft YaHei', sans-serif; "
                "font-size: 16px; text-align: left; color: #222; background: #fff; line-height: 1.6; padding: 12px; }"
                "hr { border: none; border-top: 1px solid #ddd; margin: 12px 0; }"
            ),
            "latexPre": "",
            "latexPost": "",
            "latexsvg": False,
            "req": [[0, "all", [0]]],
        }
    }
    decks = {
        "1": {"id": 1, "name": "Default", "mod": now, "usn": 0, "lrnToday": [0, 0], "revToday": [0, 0], "newToday": [0, 0], "timeToday": [0, 0], "collapsed": False, "desc": "", "dyn": 0, "conf": 1, "extendNew": 10, "extendRev": 50},
        str(deck_id): {"id": deck_id, "name": deck_name, "mod": now, "usn": -1, "lrnToday": [0, 0], "revToday": [0, 0], "newToday": [0, 0], "timeToday": [0, 0], "collapsed": False, "desc": "Generated by Lecture2Tex (记学)", "dyn": 0, "conf": 1, "extendNew": 10, "extendRev": 50},
    }
    dconf = {
        "1": {
            "id": 1, "name": "Default", "mod": 0, "usn": 0, "maxTaken": 60, "autoplay": True,
            "timer": 0, "replayq": True,
            "new": {"bury": True, "delays": [1, 10], "initialFactor": 2500, "ints": [1, 4, 7], "order": 1, "perDay": 20},
            "rev": {"bury": True, "ease4": 1.3, "fuzz": 0.05, "ivlFct": 1, "maxIvl": 36500, "perDay": 200},
            "lapse": {"delays": [10], "leechAction": 0, "leechFails": 8, "minInt": 1, "mult": 0},
        }
    }
    conf = {
        "activeDecks": [deck_id], "curDeck": deck_id, "newSpread": 0, "collapseTime": 1200,
        "timeLim": 0, "estTimes": True, "dueCounts": True, "curModel": str(model_id),
        "nextPos": 1, "sortType": "noteFld", "sortBackwards": False, "addToCur": True,
    }

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "collection.anki2"
        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        cur.executescript("""
            CREATE TABLE col (
                id integer primary key, crt integer not null, mod integer not null,
                scm integer not null, ver integer not null, dty integer not null,
                usn integer not null, ls integer not null, conf text not null,
                models text not null, decks text not null, dconf text not null, tags text not null
            );
            CREATE TABLE notes (
                id integer primary key, guid text not null, mid integer not null,
                mod integer not null, usn integer not null, tags text not null,
                flds text not null, sfld text not null, csum integer not null,
                flags integer not null, data text not null
            );
            CREATE TABLE cards (
                id integer primary key, nid integer not null, did integer not null,
                ord integer not null, mod integer not null, usn integer not null,
                type integer not null, queue integer not null, due integer not null,
                ivl integer not null, factor integer not null, reps integer not null,
                lapses integer not null, left integer not null, odue integer not null,
                odid integer not null, flags integer not null, data text not null
            );
            CREATE TABLE revlog (
                id integer primary key, cid integer not null, usn integer not null,
                ease integer not null, ivl integer not null, lastIvl integer not null,
                factor integer not null, time integer not null, type integer not null
            );
            CREATE TABLE graves (usn integer not null, oid integer not null, type integer not null);
        """)
        cur.execute(
            "INSERT INTO col VALUES (1,?,?,?,?,0,0,0,?,?,?,?,?)",
            (now, now * 1000, now * 1000, 11,
             json.dumps(conf), json.dumps(models), json.dumps(decks), json.dumps(dconf), "{}"),
        )
        base_id = now * 1000
        for i, card in enumerate(cards):
            nid = base_id + i * 2 + 1
            cid = base_id + i * 2 + 2
            front = card["front"]
            back = card["back"]
            guid = hashlib.sha1(f"{deck_name}|{i}|{front}".encode("utf-8")).hexdigest()[:10]
            sfld = re.sub(r"<[^>]+>", "", front)[:120]
            csum = int(hashlib.sha1(sfld.encode("utf-8")).hexdigest()[:8], 16)
            cur.execute(
                "INSERT INTO notes VALUES (?,?,?,?,?,?,?,?,?,0,'')",
                (nid, guid, model_id, now, -1, f" {card['tags']} ", f"{front}\x1f{back}", sfld, csum),
            )
            cur.execute(
                "INSERT INTO cards VALUES (?,?,?,0,?,-1,0,0,?,0,0,0,0,0,0,0,0,'')",
                (cid, nid, deck_id, now, i + 1),
            )
        conn.commit()
        conn.close()

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(db_path, "collection.anki2")
            zf.writestr("media", "{}")
        return buf.getvalue()


def export_anki_apkg(
    *,
    course_id: str | None = None,
    lecture_id: str | None = None,
) -> tuple[str, bytes, int]:
    """导出标准 Anki 2.1 .apkg 闪卡包。"""
    bundle_name, lecs = _resolve_target_lectures(course_id=course_id, lecture_id=lecture_id)
    cards = _extract_anki_cards(lecs)
    if not cards:
        raise ValueError("所选讲次暂无可抽取的定理/定义/反例卡片")
    data = _build_anki_apkg_bytes(f"记学::{bundle_name}", cards)
    dl_name = f"{_safe_name(bundle_name)}_Anki.apkg"
    return dl_name, data, len(cards)
