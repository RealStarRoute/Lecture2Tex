r"""guard.py —— 互证前的第一层：ASR / OCR JSON 的文本体检、词库纠错与归一化。

═══════════════════════════════════════════════════════════════════════
为什么要有这一层
═══════════════════════════════════════════════════════════════════════
互证的质量上限由**输入文本**决定，而不是由提示词决定。

- ASR 把「映射」听成「影射」（实测一讲里 15 次）、把「原像」写成「原相」。
  这类错误如果不在最前面拦掉，下游 LLM 会**忠实**地把错字搬进成品 ——
  因为 `结构化输入与笔记生成.md` §2 的第一原则就是「**忠实 > 正确**」，
  也就是说**下游不会替你改错**。
- OCR 侧同理：全角数字、零宽字符、花括号不配平、`\(` 与 `$` 混用，
  这些会一路漂到生成阶段，最后表现成「编译失败」或「公式看不懂」。

所以本层放在**互证之前、任何模型调用之前**：先把输入文本体检一遍，
把已知的、可判定的错误标出来，把安全可替换的归一化掉。

═══════════════════════════════════════════════════════════════════════
三条设计决定（都不是随手定的）
═══════════════════════════════════════════════════════════════════════
1. **不依赖输入 schema。** 递归遍历 JSON 里**所有**字符串字段，用 JSON 路径定位
   （`segments[12].text`）。理由：ASR 侧「只有 end、粒度可能细到词级」，
   OCR 侧是「扁平行表 + 板时间表」——字段名都还没最终敲死。
   先按 schema 解析等于把模块焊死在一个未定型的接口上；按路径扫则**换字段名也不影响**。

2. **默认只报告，不落笔。** 原文件永远不被覆盖；`--apply` 只产出**派生文件**
   `<stem>.guard.json`。理由：ASR/OCR 的产物是**证据**，
   静默改写证据会让后半程所有的回溯与金标评测全部失效。

3. **替换是词级、有长度下限、并绕开数学区。** 反例就写在仓库里：
   `eval/asr_terms.py` 记着「像 ← 相/向」，可「相似矩阵」「相关变化率」
   里的「相」本来就是对字。所以单字条目必须显式标 `min_len`（见 terms.zh.json 里
   那两条 `apply:false` 的说明），且默认 `avoid_math: true`。

═══════════════════════════════════════════════════════════════════════
词库怎么"不断积累"
═══════════════════════════════════════════════════════════════════════
    --sync-seed      从上一环节的产物吸水：`steps/02_asr/hotwords-default.txt`
                     与 `eval/asr_terms.py` 的 DEFAULT_TERMS；只补新词，不覆盖人工条目
    --suggest        从真实数据里**挖候选**，写进 `lexicon/candidates.zh.json`
                     （只挖不并 —— 候选要人工确认过才进 `terms.zh.json`）
    --check-lexicon  词库自检：同一错形映射到两个正确词 / 错形=正确词 / min_len 白写

用法
----
    # 体检（只报告）
    python steps/05_refine/guard.py --asr data/5/asr.json --ocr data/5/ocr.json

    # 出派生文件（原文件不动）
    python steps/05_refine/guard.py --asr data/5/asr.json --ocr data/5/ocr.json --apply

    # 挖候选 + 吸种子 + 自检
    python steps/05_refine/guard.py --asr data/5/asr.json --suggest
    python steps/05_refine/guard.py --sync-seed --check-lexicon
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

HERE = Path(__file__).resolve().parent          # steps/05_refine
ROOT = HERE.parents[1]                          # 仓库根
DEFAULT_LEXICON_DIR = HERE / "lexicon"

# ⚠️ 上游文件走**自动定位**，不写死路径。
#
# 两条理由都是实际会发生的事：
#   1. `steps/` 的目录编号还在调整（用户 2026-10-16 明确说"可能编号不是 07"），
#      写死 `steps/02_asr/hotwords-default.txt` 会在队友改架构那天对不上；
#   2. 对不上的后果是**静默**的：`load_hotwords()` 返回空集，
#      于是 hotword_regression / hotword_poison 两项检查不跑了，
#      而报告看起来一切正常 —— 这比直接报错难发现得多。
#
# 所以按候选清单依次找（与 `steps/01_wholeboard_capture/weights.py` 定位 YOLOE 权重同一套思路），
# 并在报告里写出**实际用的是哪一份**；一个都找不到就显式告警。
HOTWORDS_CANDIDATES = (
    ROOT / "steps" / "02_asr" / "hotwords-default.txt",
    ROOT / "hotwords-default.txt",
)
ASR_TERMS_CANDIDATES = (
    ROOT / "eval" / "asr_terms.py",
)

#: 主候选（外部引用用这两个常量；真正定位走下面的 find_*()）
DEFAULT_HOTWORDS = HOTWORDS_CANDIDATES[0]
DEFAULT_ASR_TERMS = ASR_TERMS_CANDIDATES[0]


def _first_existing(cands: Iterable[Path]) -> Path | None:
    for c in cands:
        if c.exists():
            return c
    return None


def find_hotwords(explicit: str | Path | None = None) -> Path | None:
    """定位热词表。显式给了就用显式的；不存在则返回 None，由调用方告警。"""
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    cands = list(HOTWORDS_CANDIDATES)
    steps_dir = ROOT / "steps"
    if steps_dir.is_dir():
        # 目录编号一变，`steps/02_asr/` 就对不上了 —— 这里按文件名兜一层
        cands += sorted(steps_dir.glob("*/hotwords-default.txt"))
    return _first_existing(cands)


def find_asr_terms(explicit: str | Path | None = None) -> Path | None:
    """定位上游术语表（`eval/asr_terms.py` 里的 DEFAULT_TERMS）。"""
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    cands = list(ASR_TERMS_CANDIDATES)
    cands += sorted(ROOT.glob("*/asr_terms.py")) + sorted(ROOT.glob("*/*/asr_terms.py"))
    return _first_existing(cands)

SEV_ORDER = {"high": 0, "medium": 1, "low": 2, "info": 3}

#: 同一路径同一类问题最多留几条。长文本（一段讲解几百字）命中十几次同类问题时，
#: 刷屏会让报告失去可读性；计数仍然是全的，只是明细截断。
MAX_PER_PATH_CODE = 3

#: 数学区扫描。只处理单行内的 `$...$`（跨行的 `$$` 块在行级 OCR 里不常见，
#: 而误配对会把整段当数学区，反而更危险）。
_MATH_RE = re.compile(r"\$[^$\n]{1,400}\$|\\\(.{1,400}?\\\)|\\\[.{1,400}?\\\]", re.S)
_LATEX_CMD_RE = re.compile(r"\\([A-Za-z]+)")
_FULLWIDTH_ALNUM_RE = re.compile(r"[０-９Ａ-Ｚａ-ｚ]")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_NUMERAL_CN_RE = re.compile(r"[〇一二三四五六七八九十百千万零两]")
_REPEAT_RE = re.compile(r"(.{2,10}?)\1{2,}", re.S)


# ═════════════════════════════════════════════════════════════════ 数据结构
@dataclass
class Finding:
    """一条体检发现。"""

    code: str
    severity: str          # high | medium | low | info
    source: str            # asr | ocr | -
    path: str              # JSON 路径，如 segments[12].text
    offset: int            # 在该字符串里的字符偏移；-1 表示无位置
    snippet: str           # 上下文片段，命中处用【】标出
    suggestion: str = ""
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "severity": self.severity,
            "source": self.source,
            "path": self.path,
            "offset": self.offset,
            "snippet": self.snippet,
            "suggestion": self.suggestion,
            "reason": self.reason,
        }


def _parent_path(path: str) -> str:
    m = re.match(r"^(.*?)(?:\.[^.\[]+|\[\d+\])$", path)
    return m.group(1) if m else ""


def _container_path(path: str) -> str:
    """把「列表元素的直接容器」再往上收一层：`segments[4].text` → `segments`。

    重复条目检测必须用这个 —— 用 `_parent_path` 会得到 `segments[4]`，
    于是每一条各自一组，永远判不出重复（实测踩到过）。
    """
    parent = _parent_path(path)
    m = re.match(r"^(.*)\[\d+\]$", parent)
    return m.group(1) if m else parent


def _snippet(text: str, start: int, length: int, pad: int = 18) -> str:
    if start < 0:
        return text[:40] + ("…" if len(text) > 40 else "")
    a, b = max(0, start - pad), min(len(text), start + length + pad)
    left = "…" if a > 0 else ""
    right = "…" if b < len(text) else ""
    hit = text[start:start + length] or "∅"
    return f"{left}{text[a:start]}【{hit}】{text[start + length:b]}{right}"


def _in_spans(pos: int, spans: list[tuple[int, int]]) -> bool:
    return any(s <= pos < e for s, e in spans)


def math_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _MATH_RE.finditer(text)]


# ═════════════════════════════════════════════════════════════════ 加载
def load_json(path: str | Path) -> Any:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"❌ 找不到 {p}")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise SystemExit(f"❌ {p} 不是合法 JSON：{e}") from e


def load_lexicon(lexicon_dir: str | Path = DEFAULT_LEXICON_DIR) -> dict:
    d = Path(lexicon_dir)
    terms_doc = load_json(d / "terms.zh.json")
    norm_doc = load_json(d / "normalize.zh.json")
    terms = terms_doc.get("terms", [])
    return {
        "dir": d,
        "terms": terms,
        "terms_version": terms_doc.get("version"),
        "norm": norm_doc,
        "n_wrong": sum(len(t.get("wrong", [])) for t in terms),
    }


def load_hotwords(path: str | Path | None) -> set[str]:
    """读热词表（每行一个词，可重复）。路径为空或文件不存在就返回空集。

    ⚠️ 返回空集是**静默降级**，所以调用方必须自己检查"到底找没找到"
    （见 `main()` 与 `analyze(hotwords_found=...)`），不能让它悄悄发生。
    """
    if not path:
        return set()
    p = Path(path)
    if not p.exists():
        return set()
    return {ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()}


def load_seed_terms(path: str | Path) -> dict[str, list[str]]:
    """从 `eval/asr_terms.py` 里抠出 DEFAULT_TERMS。

    用 AST 取字面量而不是 import：那边是脚本，import 会带进它的模块级副作用，
    而我们要的只是那张表。
    """
    p = Path(path)
    if not p.exists():
        return {}
    try:
        tree = ast.parse(p.read_text(encoding="utf-8"))
    except SyntaxError:
        return {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == "DEFAULT_TERMS" for t in targets):
            try:
                return ast.literal_eval(value)          # type: ignore[arg-type]
            except (ValueError, SyntaxError):
                return {}
    return {}


# ═════════════════════════════════════════════════════════════════ 遍历
def iter_strings(obj: Any, path: str = "") -> Iterator[tuple[str, str]]:
    """递归产出 (JSON 路径, 字符串)。不依赖任何 schema。"""
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from iter_strings(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from iter_strings(v, f"{path}[{i}]")


def collect_items(asr_obj: Any, ocr_obj: Any) -> list[tuple[str, str, str]]:
    """→ [(source, path, text)]，并做整条重复检测。"""
    items: list[tuple[str, str, str]] = []
    for source, obj in (("asr", asr_obj), ("ocr", ocr_obj)):
        if obj is None:
            continue
        for path, text in iter_strings(obj):
            items.append((source, path, text))
    return items


# ═════════════════════════════════════════════════════════════════ 词级检查
def _scope_ok(entry: dict, source: str) -> bool:
    scope = entry.get("scope", "both")
    return scope == "both" or scope == source


def _term_finding(text: str, path: str, source: str, start: int, end: int,
                  entry: dict, hotwords: set[str]) -> Finding:
    correct = entry.get("correct", "")
    severity = entry.get("severity", "medium")
    if correct in hotwords:
        code = "hotword_regression"
        reason = ("该术语已在热词表里，但输入里仍是错形 —— 说明上一环节没兜住"
                  "（热词只影响新转写，不会回头修已经产出的 JSON）")
        if entry.get("apply", False):
            severity = "high"
    else:
        code = "ocr_misread" if entry.get("category") == "ocr_misread" else "term_mishear"
        reason = entry.get("note", "")
    if not entry.get("apply", False):
        # 单字/歧义条目：报是报，但降级并说清"为什么不能自动替换"
        reason = f"{reason} ｜ 该条目 apply=false：只报告，判断要人工做"
    return Finding(code, severity, source, path, start,
                   _snippet(text, start, end - start), correct, reason)


def check_terms(text: str, path: str, source: str,
                terms: list[dict], hotwords: set[str]) -> list[Finding]:
    """词级命中。长错形优先，且**被长错形覆盖的位置不再报短条目**。

    单字且无上下文的歧义条目（如「相/向 → 像」，``apply=false`` 且 ``len(wrong) < min_len``）
    在物理/数学课中会在「方向」「相对论」「相似矩阵」等正常高频词上每讲刷出数百条假告警，
    淹没真正有效的审计信号，故默认跳过报告。
    """
    matches: list[tuple[int, int, dict]] = []
    for t in terms:
        if not _scope_ok(t, source):
            continue
        min_len = int(t.get("min_len", 1) or 1)
        apply_flag = bool(t.get("apply", False))
        for wrong in t.get("wrong", []):
            if not apply_flag and len(wrong) < min_len:
                continue
            for m in re.finditer(re.escape(wrong), text):
                matches.append((m.start(), m.end(), t))
    matches.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
    taken: list[tuple[int, int]] = []
    out: list[Finding] = []
    for s, e, t in matches:
        if any(not (e <= ts or s >= te) for ts, te in taken):
            continue
        taken.append((s, e))
        out.append(_term_finding(text, path, source, s, e, t, hotwords))
    out.sort(key=lambda f: f.offset)
    return out


# ═════════════════════════════════════════════════════════════════ 文本检查
def check_text(text: str, path: str, source: str, lex: dict,
               latex_field: bool = False) -> list[Finding]:
    norm = lex["norm"]
    whitelist = set(norm.get("latex_whitelist", []))
    invisible = set(norm.get("invisible_chars", []))
    space_chars = set(norm.get("space_chars", []))
    out: list[Finding] = []

    if not text.strip():
        return [Finding("empty_text", "medium", source, path, 0, "（空/纯空白）", "",
                        "空字符串或纯空白条目：下游会当成一条空内容")]

    # 有些字段天然不是"文章"：文件名、路径、URL、id。对它们做行文检查只会刷屏
    # （实测：`board_state_01.png` 里的下划线被报成"裸数学标记"）。
    # 只有「含中文」或「含数学标记」的字符串才按文本处理；其余只做结构性检查。
    prose_like = bool(_CJK_RE.search(text)) or ("$" in text) or ("\\" in text)

    # 板级 OCR 的 latex 字段本身就是数学模式；它没有 $...$ 外壳，
    # 不能按「正文里的裸 _ / ^」误报。
    spans = [(0, len(text))] if latex_field else math_spans(text)

    # ── 字符级 ────────────────────────────────────────────────────
    for i, ch in enumerate(text):
        if ch in invisible:
            out.append(Finding("invisible_char", "medium", source, path, i,
                               f"U+{ord(ch):04X}", "（删除）",
                               "零宽/不可见字符：会悄悄破坏字符串比对与 LaTeX 编译"))
    for m in re.finditer(r"[" + re.escape("".join(space_chars)) + r"]", text) if space_chars else ():
        out.append(Finding("space_like_char", "low", source, path, m.start(),
                           f"U+{ord(m.group()):04X}", " ",
                           "全角空格/不间断空格等，归一成 ASCII 空格"))
    for m in (_FULLWIDTH_ALNUM_RE.finditer(text) if prose_like else ()):
        ch = m.group()
        ascii_ch = chr(ord(ch) - 0xFEE0)
        out.append(Finding("fullwidth_alnum", "low", source, path, m.start(), ch, ascii_ch,
                           "全角字母/数字：公式里会把 `＝`/`ｘ` 变成两个不同字符"))
    for m in (re.finditer(r"\s{2,}", text) if prose_like else ()):
        out.append(Finding("space_run", "low", source, path, m.start(),
                           repr(m.group()), " ", "连续空白"))
    punct_mix_re = norm.get("punct_mix_re")
    if punct_mix_re:
        for m in re.finditer(punct_mix_re, text):
            out.append(Finding("punct_mix", "low", source, path, m.start(),
                               _snippet(text, m.start(), 2), "",
                               "中文与西文标点混用（可能是识别模型在两套标点间摇摆）"))

    # ── LaTeX 结构 ────────────────────────────────────────────────
    n_open = len(re.findall(r"(?<!\\)\{", text))
    n_close = len(re.findall(r"(?<!\\)\}", text))
    if n_open != n_close:
        out.append(Finding("latex_brace_unbalanced", "high", source, path, -1,
                           f"{{×{n_open} }}×{n_close}", "",
                           "花括号不配平：这是实测里最常见的编译失败原因"))
    n_lp, n_rp = text.count(r"\("), text.count(r"\)")
    if n_lp != n_rp:
        out.append(Finding("latex_paren_unbalanced", "high", source, path, -1,
                           f"\\(×{n_lp} \\)×{n_rp}", "",
                           "行内数学定界符 \\( \\) 不成对"))
    if (n_lp or n_rp) and re.search(r"(?<!\\)\$", text):
        out.append(Finding("latex_delimiter_mixed", "medium", source, path, -1, "",
                           "", "同一段里混用 `$...$` 与 \\(...\\) 两套定界符"))
    begins = re.findall(r"\\begin\{([^}]*)\}", text)
    ends = re.findall(r"\\end\{([^}]*)\}", text)
    if sorted(begins) != sorted(ends):
        out.append(Finding("latex_env_unbalanced", "high", source, path, -1,
                           f"begin={begins} end={ends}", "",
                           "环境配对不上（\\begin{X} 没有对应的 \\end{X}）"))
    for m in _LATEX_CMD_RE.finditer(text):
        cmd = m.group(1)
        if cmd not in whitelist:
            out.append(Finding("latex_unknown_cmd", "info", source, path, m.start(),
                               "\\" + cmd, "",
                               "命令不在白名单里：可能是 OCR 把命令认错了（如 \\lamda），"
                               "也可能是合法但少见，所以只提示"))
    for m in (re.finditer(r"[_^]", text) if prose_like and not latex_field else ()):
        if _in_spans(m.start(), spans):
            continue
        i = m.start()
        prev_ch = text[i - 1] if i > 0 else ""
        next_ch = text[i + 1] if i + 1 < len(text) else ""
        if not (prev_ch.isalnum() or next_ch.isalnum()):
            continue
        out.append(Finding("naked_math_marker", "medium", source, path, i,
                           _snippet(text, i, 1), "",
                           "数学区外的裸 _ / ^：实测直接导致 `! Missing $ inserted.`"))

    # ── 数学区内部 ────────────────────────────────────────────────
    for s, e in spans:
        seg = text[s:e]
        if _CJK_RE.search(seg) and _NUMERAL_CN_RE.search(seg) and re.search(r"\d", seg):
            out.append(Finding("numeral_mix", "low", source, path, s,
                               _snippet(text, s, e - s, pad=0), "",
                               "同一段数学里中文数字与阿拉伯数字混用"))
        for group in norm.get("confusables", []):
            members = group.get("chars", "")
            present = [c for c in members if c in seg]
            if len(present) >= 2:
                out.append(Finding("confusable_char", "low", source, path, s,
                                   _snippet(text, s, e - s, pad=0),
                                   present[0], group.get("note", "")))

    return out


# ═════════════════════════════════════════════════════════════════ 自动替换
def apply_terms_to_text(text: str, source: str, terms: list[dict]) -> tuple[str, list[dict]]:
    """词级替换。返回 (新文本, 替换记录)。安全规则见模块 docstring 第 3 条。"""
    spans = math_spans(text)
    cands: list[tuple[int, int, str, str]] = []
    for t in terms:
        if not _scope_ok(t, source) or not t.get("apply", False):
            continue
        correct = t.get("correct", "")
        min_len = int(t.get("min_len", 1))
        avoid_math = bool(t.get("avoid_math", True))
        for wrong in t.get("wrong", []):
            if len(wrong) < min_len:
                continue
            for m in re.finditer(re.escape(wrong), text):
                if avoid_math and _in_spans(m.start(), spans):
                    continue
                cands.append((m.start(), m.end(), correct, wrong))
    if not cands:
        return text, []
    cands.sort(key=lambda c: (-(c[1] - c[0]), c[0]))      # 长错形优先：'2.0 片反' 不该被 '片反' 抢走
    taken: list[tuple[int, int, str, str]] = []
    for s, e, correct, wrong in cands:
        if any(not (e <= ts or s >= te) for ts, te, _, _ in taken):
            continue
        taken.append((s, e, correct, wrong))
    taken.sort()
    out, prev, subs = [], 0, []
    for s, e, correct, wrong in taken:
        out.append(text[prev:s])
        out.append(correct)
        prev = e
        subs.append({"wrong": wrong, "correct": correct, "offset": s})
    out.append(text[prev:])
    return "".join(out), subs


def apply_terms(obj: Any, source: str, terms: list[dict],
                applied: list[dict], path: str = "") -> Any:
    """递归改写一份已解析的 JSON，返回新对象。"""
    if isinstance(obj, str):
        new, subs = apply_terms_to_text(obj, source, terms)
        for s in subs:
            applied.append({"source": source, "path": path, **s})
        return new
    if isinstance(obj, dict):
        return {k: apply_terms(v, source, terms, applied,
                               f"{path}.{k}" if path else str(k))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [apply_terms(v, source, terms, applied, f"{path}[{i}]")
                for i, v in enumerate(obj)]
    return obj


# ═════════════════════════════════════════════════════════════════ 主分析
def analyze(asr_obj: Any, ocr_obj: Any, lex: dict, hotwords: set[str],
            files: dict[str, str], hotwords_found: bool = True) -> dict:
    items = collect_items(asr_obj, ocr_obj)
    findings: list[Finding] = []

    for source, path, text in items:
        latex_field = source == "ocr" and (
            path.endswith(".latex") or path.endswith("['latex']")
            # 板级 JSON 常把同一公式同时放在 text / latex；text 字段若是
            # 纯 ASCII LaTeX（无中文），也按数学模式处理，避免裸 _/^ 误报。
            or (not _CJK_RE.search(text)
                and bool(re.search(r"[\\_^{}]", text))))
        for f in check_text(text, path, source, lex, latex_field=latex_field):
            findings.append(f)
    for source, path, text in items:
        for f in check_terms(text, path, source, lex["terms"], hotwords):
            findings.append(f)

    # 整条重复：同一文件、同一父结点下出现完全相同（去空白后）的长文本。
    # ⚠️ key 里必须带 source —— 否则 ASR 与 OCR 两份文件里同名的 "video" 字段
    # 会被当成"重复条目"（实测踩到过）。
    buckets: dict[tuple[str, str, str], list[tuple[str, str]]] = {}
    for source, path, text in items:
        stripped = text.strip()
        if len(stripped) < 4:
            continue
        buckets.setdefault((source, _container_path(path), stripped), []).append((source, path))
    for (source, parent, stripped), where in buckets.items():
        if len(where) < 2:
            continue
        first_path = where[0][1]
        for _, dup_path in where[1:]:
            findings.append(Finding("duplicate_text", "low", source, dup_path, 0,
                                    stripped[:40], "",
                                    f"与 {first_path} 内容完全相同"
                                    f"（同一父结点 {parent or '<root>'} 下重复）"))

    # 语料级：热词表里出现了词库登记过的**错形** —— 热词反而会把 ASR 推向错写法
    for t in lex["terms"]:
        for wrong in t.get("wrong", []):
            if wrong in hotwords:
                findings.append(Finding(
                    "hotword_poison", "high", "-", "<hotwords>", -1, wrong,
                    f"从热词表里删掉「{wrong}」",
                    f"热词表里出现错形「{wrong}」（正确写法是「{t.get('correct')}」）。"
                    "热词表核对.md §3 的教训：加错词不是没坏处，它会反向引导 ASR"))

    if not hotwords_found:
        findings.append(Finding(
            "hotwords_missing", "medium", "-", "<hotwords>", -1, "",
            "用 --hotwords <路径> 指定热词表",
            "没找到热词表：hotword_regression / hotword_poison 两项检查被跳过。"
            "这里显式告警，而不是让它静默变成「没查出问题」"))

    # 同一路径同一类问题截断
    per_key: dict[tuple[str, str, str], int] = {}
    capped: list[Finding] = []
    for f in findings:
        key = (f.source, f.path, f.code)
        per_key[key] = per_key.get(key, 0) + 1
        if per_key[key] <= MAX_PER_PATH_CODE:
            capped.append(f)
        elif per_key[key] == MAX_PER_PATH_CODE + 1:
            capped.append(Finding(f.code, "info", f.source, f.path, -1, "…", "",
                                  f"同类问题在同一个字段里超过 {MAX_PER_PATH_CODE} 条，明细已截断"))
    capped.sort(key=lambda f: (SEV_ORDER.get(f.severity, 9), f.code, f.path))

    by_code: dict[str, int] = {}
    by_sev: dict[str, int] = {}
    for f in findings:
        by_code[f.code] = by_code.get(f.code, 0) + 1
        by_sev[f.severity] = by_sev.get(f.severity, 0) + 1

    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "inputs": files,
        "lexicon": {"dir": str(lex["dir"]), "version": lex.get("terms_version"),
                    "n_terms": len(lex["terms"]), "n_wrong_forms": lex["n_wrong"]},
        "hotwords": {"path": str(files.get("hotwords", "")),
                     "found": hotwords_found, "n_terms": len(hotwords)},
        "summary": {
            "n_strings": len(items),
            "n_findings": len(findings),
            "by_code": dict(sorted(by_code.items(), key=lambda kv: -kv[1])),
            "by_severity": {k: by_sev.get(k, 0) for k in ("high", "medium", "low", "info")},
        },
        "findings": [f.to_dict() for f in capped],
    }


# ═════════════════════════════════════════════════════════════════ 候选挖掘
def _garbled_flags(text: str) -> list[str]:
    """返回不属于「中文 / ASCII / 常见标点与数学符号」的字符。"""
    out = []
    for ch in text:
        code = ord(ch)
        if code < 128:
            continue
        if (0x00A0 <= code <= 0x00FF          # Latin-1 补充（含 µ、×、÷）
                or 0x0370 <= code <= 0x03FF   # 希腊字母
                or 0x2000 <= code <= 0x206F   # 常用标点（含零宽）
                or 0x2070 <= code <= 0x209F   # 上下标
                or 0x2100 <= code <= 0x214F   # 字母式符号
                or 0x2190 <= code <= 0x21FF   # 箭头
                or 0x2200 <= code <= 0x22FF   # 数学运算符
                or 0x2300 <= code <= 0x23FF   # 杂项技术符号
                or 0x25A0 <= code <= 0x25FF   # 几何图形
                or 0x2600 <= code <= 0x27BF   # 杂项符号
                or 0x27C0 <= code <= 0x2AFF   # 数学运算符补充
                or 0x3000 <= code <= 0x303F   # CJK 标点
                or 0x3400 <= code <= 0x4DBF   # CJK 扩展 A
                or 0x4E00 <= code <= 0x9FFF   # CJK
                or 0xF900 <= code <= 0xFAFF   # 兼容汉字
                or 0xFE30 <= code <= 0xFE4F   # CJK 兼容形式
                or 0xFF00 <= code <= 0xFFEF): # 全角/半角形式
            continue
        out.append(ch)
    return out


def build_candidates(items: list[tuple[str, str, str]], lex: dict,
                     existing: list[dict]) -> list[dict]:
    """从语料里挖候选。只挖不并 —— 确认是人的事。"""
    norm = lex["norm"]
    terms = lex["terms"]
    known = {w for t in terms for w in t.get("wrong", [])} | {t.get("correct", "") for t in terms}

    # ① 同音/形近变体：把已知错形按 soundalike_groups 替换一个字，看语料里是否真有
    group_of: dict[str, list[str]] = {}
    for g in norm.get("soundalike_groups", []):
        for ch in g:
            group_of.setdefault(ch, []).extend([c for c in g if c != ch])
    variants: dict[str, str] = {}
    for t in terms:
        for wrong in t.get("wrong", []):
            for i, ch in enumerate(wrong):
                for sub in group_of.get(ch, []):
                    v = wrong[:i] + sub + wrong[i + 1:]
                    if v != wrong and v not in known:
                        variants.setdefault(v, t.get("correct", ""))

    found: dict[tuple[str, str], dict] = {}
    for source, path, text in items:
        for v, correct in variants.items():
            n = text.count(v)
            if n:
                c = found.setdefault(("variant", v), {
                    "kind": "variant", "pattern": v, "correct_guess": correct,
                    "hits": 0, "paths": [], "note": "已知错形的同音/形近变体，语料里真的出现了"})
                c["hits"] += n
                if path not in c["paths"] and len(c["paths"]) < 5:
                    c["paths"].append(path)
        for cmd in _LATEX_CMD_RE.findall(text):
            if cmd not in set(norm.get("latex_whitelist", [])):
                c = found.setdefault(("latex_cmd", "\\" + cmd), {
                    "kind": "latex_cmd", "pattern": "\\" + cmd, "correct_guess": "",
                    "hits": 0, "paths": [], "note": "白名单外的 LaTeX 命令，可能是识别错字"})
                c["hits"] += 1
                if path not in c["paths"] and len(c["paths"]) < 5:
                    c["paths"].append(path)
        for ch in _garbled_flags(text):
            c = found.setdefault(("garbled", f"U+{ord(ch):04X}"), {
                "kind": "garbled", "pattern": ch, "codepoint": f"U+{ord(ch):04X}",
                "correct_guess": "",
                "hits": 0, "paths": [], "note": "不属于中文/ASCII/常见符号的字符，可能是识别乱码"})
            c["hits"] += 1
            if path not in c["paths"] and len(c["paths"]) < 5:
                c["paths"].append(path)
        # 重复片段检测：跳过超长文本，避免正则在大段文本上退化成回溯地狱
        for m in (_REPEAT_RE.finditer(text) if len(text) <= 2000 else ()):
            unit = m.group(1)
            if len(_CJK_RE.findall(unit)) < 2:
                continue
            c = found.setdefault(("repeat", unit), {
                "kind": "repeat", "pattern": unit, "correct_guess": "",
                "hits": 0, "paths": [], "note": "同一片段连续重复 ≥3 次，典型的 ASR 幻觉循环"})
            c["hits"] += 1
            if path not in c["paths"] and len(c["paths"]) < 5:
                c["paths"].append(path)

    # 合并进已有候选池（hits 取历史最大值，避免反复跑把数字吹大）
    # 阈值按类别分：变体是组合出来的、天然噪声大，要出现 2 次才算；
    # 而白名单外的 LaTeX 命令、乱码字符，**出现一次就已经是硬信号**。
    min_hits = {"variant": 2, "repeat": 2, "latex_cmd": 1, "garbled": 1}
    merged: dict[tuple[str, str], dict] = {}
    for c in existing:
        merged[(c.get("kind", ""), c.get("pattern", ""))] = dict(c)
    for key, c in found.items():
        if key in merged:
            old = merged[key]
            old["hits"] = max(int(old.get("hits", 0)), int(c["hits"]))
            old["paths"] = sorted(set(old.get("paths", [])) | set(c["paths"]))[:5]
            old["last_seen"] = time.strftime("%Y-%m-%d")
        elif c["hits"] >= min_hits.get(c["kind"], 2):
            c["first_seen"] = time.strftime("%Y-%m-%d")
            c["last_seen"] = c["first_seen"]
            c["confirmed"] = False
            merged[key] = c
    return sorted(merged.values(), key=lambda c: (-int(c.get("hits", 0)), c.get("kind", ""),
                                                  c.get("pattern", "")))


# ═════════════════════════════════════════════════════════════════ 词库自检
def check_lexicon(lex: dict, hotwords: set[str]) -> tuple[list[str], list[str]]:
    problems: list[str] = []
    warnings: list[str] = []
    wrong_to_correct: dict[str, str] = {}
    for i, t in enumerate(lex["terms"]):
        correct = t.get("correct")
        if not correct:
            problems.append(f"terms[{i}] 缺 correct")
            continue
        if not t.get("wrong"):
            warnings.append(f"「{correct}」没有登记任何错形（等于只占位）")
        if t.get("apply") and "min_len" not in t:
            warnings.append(f"「{correct}」apply=true 但没写 min_len，单字错形会被自动替换")
        for w in t.get("wrong", []):
            if w == correct:
                problems.append(f"「{w}」既是错形又是正确写法")
            if w in wrong_to_correct and wrong_to_correct[w] != correct:
                problems.append(f"错形「{w}」同时映射到「{wrong_to_correct[w]}」和「{correct}」，"
                                "替换结果取决于遍历顺序")
            wrong_to_correct[w] = correct
            if len(w) < int(t.get("min_len", 1)):
                if t.get("apply"):
                    problems.append(f"「{w}」短于 min_len={t.get('min_len')}，"
                                    "apply=true 是死设置（永远替换不到）")
                else:
                    warnings.append(f"「{w}」短于 min_len，只会被报告 —— 若是有意的（如单字条目）可忽略")
    for w, correct in wrong_to_correct.items():
        if w in hotwords:
            problems.append(f"热词表里含着错形「{w}」（正确写法「{correct}」）—— "
                            "热词会反向引导 ASR，必须删掉")
    return problems, warnings


# ═════════════════════════════════════════════════════════════════ 种子同步
def sync_seed(lex: dict, hotwords: set[str],
              seed: dict[str, list[str]]) -> tuple[int, list[str], list[str]]:
    """把上游产物里的术语补进词库。只补新词，不动人工条目。

    返回 (改动数, 改动说明, 未登记的热词)。

    ⚠️ 「未登记的热词」**不能混进改动说明里逐条打印**：热词表有 300+ 项，
    而其中绝大多数本来就不需要登记错形（没被听错过），逐条列出来是纯噪音。
    这里只把计数和少量样式交回调用方。
    """
    notes: list[str] = []
    by_correct = {t.get("correct"): t for t in lex["terms"]}
    added = 0
    for correct, wrongs in seed.items():
        if correct in by_correct:
            entry = by_correct[correct]
            known = set(entry.get("wrong", []))
            fresh = [w for w in wrongs if w not in known]
            if fresh:
                entry.setdefault("wrong", []).extend(fresh)
                added += len(fresh)
                notes.append(f"「{correct}」补入错形 {fresh}")
        else:
            lex["terms"].append({
                "correct": correct,
                "wrong": list(wrongs),
                "category": "term_mishear",
                "scope": "both",
                "apply": False,
                "min_len": 2,
                "severity": "medium",
                "note": "由 --sync-seed 从 eval/asr_terms.py 自动补入，尚未人工核实，故 apply=false",
                "source": "eval/asr_terms.py:DEFAULT_TERMS（自动同步）",
            })
            added += 1
            notes.append(f"新增条目「{correct}」（apply=false，待人工确认）")
    unregistered = sorted(h for h in hotwords if h not in by_correct)
    return added, notes, unregistered


# ═════════════════════════════════════════════════════════════════ 输出
def print_report(report: dict, hotwords: set[str], max_print: int) -> None:
    s = report["summary"]
    print("=" * 68)
    print(f"ASR / OCR 前置体检    {report['generated_at']}")
    print("=" * 68)
    for name in ("asr", "ocr"):
        p = report["inputs"].get(name)
        if p:
            print(f"  输入 {name.upper():3s}  {p}")
    print(f"  词库      terms {report['lexicon']['n_terms']} 条 / "
          f"错形 {report['lexicon']['n_wrong_forms']} 个   v{report['lexicon']['version']}")
    print(f"  热词      {len(hotwords)} 个术语   {report['inputs'].get('hotwords', '')}")
    print(f"  扫描      {s['n_strings']} 条字符串，发现 {s['n_findings']} 处")
    if not s["n_findings"]:
        print("\n  ✅ 没有发现登记过的问题。")
        return

    print("\n按类别")
    for code, n in s["by_code"].items():
        print(f"  {code:26s} {n:5d}")
    print("\n按严重度")
    for sev in ("high", "medium", "low", "info"):
        print(f"  {sev:8s} {s['by_severity'][sev]:5d}")

    print(f"\n明细（每类最多 {max_print} 条，完整见 guard_report.json）")
    shown: dict[str, int] = {}
    for f in report["findings"]:
        code = f["code"]
        if shown.get(code, 0) >= max_print:
            continue
        shown[code] = shown.get(code, 0) + 1
        arrow = f"  → {f['suggestion']}" if f["suggestion"] else ""
        print(f"  [{f['severity']:6s}] {code:24s} {f['source']}:{f['path']}")
        print(f"           {f['snippet']}{arrow}")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


# ═════════════════════════════════════════════════════════════════ CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="互证前置体检：ASR/OCR JSON 的文本排查与词库纠错",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("用法\n----\n", 1)[-1])
    ap.add_argument("--asr", default=None, help="asr.json 路径")
    ap.add_argument("--ocr", default=None, help="OCR json 路径（扁平行表 + 板时间表）")
    ap.add_argument("--outdir", default=None, help="报告与派生文件的输出目录（默认取第一个输入所在目录）")
    ap.add_argument("--apply", action="store_true",
                    help="产出派生文件 <stem>.guard.json（原文件永不被覆盖）")
    ap.add_argument("--suggest", action="store_true", help="从语料挖候选，写进 lexicon/candidates.zh.json")
    ap.add_argument("--sync-seed", action="store_true", help="从热词表与 eval/asr_terms.py 补词库")
    ap.add_argument("--check-lexicon", action="store_true", help="词库自检后退出")
    ap.add_argument("--lexicon-dir", default=str(DEFAULT_LEXICON_DIR), help="词库目录")
    ap.add_argument("--hotwords", default=None,
                    help="热词表文件（每行一个词）。默认自动定位，找不到会告警")
    ap.add_argument("--asr-terms", default=None,
                    help="上游术语表来源（取 DEFAULT_TERMS）。默认自动定位")
    ap.add_argument("--max-print", type=int, default=8, help="控制台每类最多打印几条明细")
    ap.add_argument("--fail-on-high", action="store_true",
                    help="存在 high 级发现时以退出码 1 结束（默认总是 0，避免打断 run.sh 串联）")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    lexicon_dir = Path(args.lexicon_dir)
    if not lexicon_dir.exists():
        print(f"❌ 找不到词库目录 {lexicon_dir}")
        return 2

    lex = load_lexicon(lexicon_dir)
    hw_path = find_hotwords(args.hotwords)
    hotwords = load_hotwords(hw_path)
    if hw_path is None:
        print("⚠️  没找到热词表（hotwords-default.txt）——"
              " hotword_regression / hotword_poison 两项检查会被跳过。"
              "用 --hotwords <路径> 指定。")

    # ── 词库自检 ──────────────────────────────────────────────────
    if args.check_lexicon:
        problems, warnings = check_lexicon(lex, hotwords)
        print(f"词库自检：{lexicon_dir}")
        for w in warnings:
            print(f"  ⚠️  {w}")
        for p in problems:
            print(f"  ❌ {p}")
        if not problems:
            print("  ✅ 无冲突" + ("（有提醒，见上）" if warnings else ""))
        return 1 if problems else 0

    # ── 种子同步 ──────────────────────────────────────────────────
    if args.sync_seed:
        seed_path = find_asr_terms(args.asr_terms)
        if seed_path is None:
            print("⚠️  没找到上游术语表（eval/asr_terms.py）—— 种子同步只能靠热词表了。"
                  "用 --asr-terms <路径> 指定。")
        seed = load_seed_terms(seed_path) if seed_path else {}
        added, notes, unregistered = sync_seed(lex, hotwords, seed)
        # 回写时保留原有顶层字段（note / field_help 等说明是给人看的，不能丢）
        terms_doc = load_json(lexicon_dir / "terms.zh.json")
        terms_doc["terms"] = lex["terms"]
        terms_doc["updated"] = time.strftime("%Y-%m-%d")
        write_json(lexicon_dir / "terms.zh.json", terms_doc)
        print(f"种子同步：从 {seed_path.name if seed_path else '（无）'} 读到 {len(seed)} 条术语，"
              f"从热词表读到 {len(hotwords)} 个词")
        print(f"  词库现有 {len(lex['terms'])} 条；本次改动 {added} 处")
        for n in notes[:20]:
            print(f"    · {n}")
        if len(notes) > 20:
            print(f"    … 另有 {len(notes) - 20} 条")
        if unregistered:
            sample = "、".join(unregistered[:6])
            print(f"  热词表里还有 {len(unregistered)} 个术语词库没登记（如 {sample} …）"
                  "—— 这不一定是问题：只有**真的被听错过**的词才需要登记错形，"
                  "登记没有错形的词只会让报告变吵。")
        if not args.asr and not args.ocr:
            return 0

    # ── 读输入 ────────────────────────────────────────────────────
    asr_obj = load_json(args.asr) if args.asr else None
    ocr_obj = load_json(args.ocr) if args.ocr else None
    if asr_obj is None and ocr_obj is None:
        print("❌ 至少要给 --asr 或 --ocr 之一（或用 --check-lexicon / --sync-seed）")
        return 2

    outdir = Path(args.outdir) if args.outdir else (
        Path(args.asr or args.ocr).parent)
    files = {"asr": args.asr or "", "ocr": args.ocr or "",
             "hotwords": str(hw_path) if hw_path else ""}

    # ── 体检 ──────────────────────────────────────────────────────
    report = analyze(asr_obj, ocr_obj, lex, hotwords, files,
                     hotwords_found=hw_path is not None)
    items = collect_items(asr_obj, ocr_obj)

    # ── 自动替换（产出派生文件） ──────────────────────────────────
    if args.apply:
        applied: list[dict] = []
        derived: dict[str, str] = {}
        for name, obj in (("asr", asr_obj), ("ocr", ocr_obj)):
            if obj is None:
                continue
            src = Path(args.asr if name == "asr" else args.ocr)
            new_obj = apply_terms(obj, name, lex["terms"], applied)
            dst = outdir / (src.stem + ".guard.json")
            if dst.resolve() == src.resolve():
                print(f"❌ 派生文件与输入同名，拒绝覆盖：{dst}")
                return 2
            write_json(dst, new_obj)
            derived[name] = str(dst)
        report["applied"] = applied
        report["derived"] = derived
        print(f"\n已按词库替换 {len(applied)} 处（原文件未改动）")
        for name, path in derived.items():
            print(f"  {name.upper():3s} → {path}")

    # ── 候选挖掘 ──────────────────────────────────────────────────
    if args.suggest:
        cand_path = lexicon_dir / "candidates.zh.json"
        existing_doc = load_json(cand_path) if cand_path.exists() else {}
        merged = build_candidates(items, lex, existing_doc.get("candidates", []))
        write_json(cand_path, {
            "version": existing_doc.get("version", 1),
            "updated": time.strftime("%Y-%m-%d"),
            "note": existing_doc.get("note", ""),
            "how_to_promote": existing_doc.get("how_to_promote", []),
            "candidates": merged,
        })
        fresh = [c for c in merged if not c.get("confirmed")]
        print(f"\n候选池：{len(merged)} 条（待确认 {len(fresh)}）→ {cand_path}")
        for c in fresh[:15]:
            print(f"  {c['kind']:10s} hits={c['hits']:<4d} {c['pattern']!r:>14s}"
                  f"  推定正确={c.get('correct_guess') or '?'}")
        if len(fresh) > 15:
            print(f"  … 另有 {len(fresh) - 15} 条")

    # ── 落盘报告 ──────────────────────────────────────────────────
    write_json(outdir / "guard_report.json", report)
    print_report(report, hotwords, args.max_print)
    print(f"\n报告 → {outdir / 'guard_report.json'}")

    if args.fail_on_high and report["summary"]["by_severity"]["high"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
