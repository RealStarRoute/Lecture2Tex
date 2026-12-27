"""正文与图片共用的文本-ASR 语义匹配基座（零外部依赖）。

提供：
1. 数学 LaTeX 符号/希腊字母/人名 → 口语中文同义词归一化（仅用于匹配副本，绝不修改原文）；
2. 课堂事务/开场闲聊句识别（``is_chitchat``）；
3. 本节 IDF 加权 2-gram + 英文词 + 字符 1-gram 容错相似度；
4. 多尺度 ASR 滑动窗口匹配（w=1..5 且总时长 <= 30s）与独立非重叠次佳候选分差（margin）。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

# 常见数学符号/希腊字母/英文人名 → 老师口语念法
_LATEX_SPOKEN_MAP: tuple[tuple[str, str], ...] = (
    (r"\\mathbb\{R\}", " 实数 实数域 "),
    (r"\\mathbb\{C\}", " 复数 复数域 "),
    (r"\\mathbb\{Q\}", " 有理数 有理数域 "),
    (r"\\mathbb\{Z\}", " 整数 整数环 "),
    (r"\\mathbb\{N\}", " 自然数 "),
    (r"\\mathbb\{F\}", " 域 有限域 "),
    (r"\\mathbb\{H\}", " 四元数 "),
    (r"\\alpha\b", " 阿尔法 alpha "),
    (r"\\beta\b", " 贝塔 beta "),
    (r"\\gamma\b", " 伽马 gamma "),
    (r"\\delta\b", " 德尔塔 delta "),
    (r"\\varepsilon\b|\\epsilon\b", " 艾普西隆 epsilon "),
    (r"\\lambda\b", " 拉姆达 特征值 lambda "),
    (r"\\mu\b", " 缪 mu "),
    (r"\\sigma\b", " 西格玛 sigma "),
    (r"\\theta\b", " 西塔 theta "),
    (r"\\phi\b|\\varphi\b", " 斐 phi "),
    (r"\\psi\b", " 普赛 psi "),
    (r"\\omega\b", " 欧米伽 omega "),
    (r"\\infty\b", " 无穷 无穷大 "),
    (r"\\dim\b", " 维数 维度 "),
    (r"\\det\b", " 行列式 "),
    (r"\\rank\b", " 秩 "),
    (r"\\ker\b", " 核 "),
    (r"\\lim\b", " 极限 "),
    (r"\\sum\b", " 求和 "),
    (r"\\prod\b", " 连乘 乘积 "),
    (r"\\int\b", " 积分 "),
    (r"\\partial\b", " 次数 偏导 "),
    (r"\\forall\b", " 任意 "),
    (r"\\exists\b", " 存在 "),
    (r"\\iff\b|\\Leftrightarrow\b", " 当且仅当 等价 "),
    (r"\\implies\b|\\Rightarrow\b", " 推出 所以 "),
    (r"\\subseteq\b|\\subset\b", " 子集 包含 "),
    (r"\\in\b", " 属于 "),
    (r"\\neq\b|\\ne\b", " 不等于 "),
    (r"\\leq\b|\\le\b", " 小于等于 "),
    (r"\\geq\b|\\ge\b", " 大于等于 "),
    (r"f''", " 二阶导 二阶导数 "),
    (r"f'", " 导函数 一阶导 "),
)

_COMPILED_SPOKEN = [(re.compile(pat), rep) for pat, rep in _LATEX_SPOKEN_MAP]

_NAME_ALIASES: dict[str, str] = {
    "cauchy": "柯西",
    "riemann": "黎曼",
    "weierstrass": "魏尔斯特拉斯",
    "cantor": "康托尔",
    "bolzano": "波尔查诺",
    "dedekind": "戴德金",
    "abel": "阿贝尔",
    "dirichlet": "狄利克雷",
    "heine": "海涅",
    "borel": "波莱尔",
    "lebesgue": "勒贝格",
    "taylor": "泰勒",
    "lagrange": "拉格朗日",
    "rolle": "罗尔",
    "newton": "牛顿",
    "leibniz": "莱布尼茨",
    "euler": "欧拉",
    "gauss": "高斯",
    "fourier": "傅里叶",
    "laplace": "拉普拉斯",
    "jacobi": "雅可比",
    "hilbert": "希尔伯特",
    "banach": "巴拿赫",
    "schwarz": "施瓦茨",
    "holder": "赫尔德",
    "hölder": "赫尔德",
    "jensen": "琴生",
    "hadamard": "阿达玛",
    "stokes": "斯托克斯",
    "green": "格林",
    "darboux": "达布",
    "stolz": "施托尔茨",
}

_LATEX_TEXT_CMD = re.compile(r"\\(?:text|textbf|textit|emph|mathrm|mathbf|operatorname)\{([^{}]*)\}")
_LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+\*?")
_LATEX_PUNCT_RE = re.compile(r"[$^_{}\[\]()\\&~`]")
_EN_WORD_RE = re.compile(r"[a-zA-Z]{2,}")
_ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")

# 课堂事务/开场闲聊特征词（无数学实质内容时降权）
_CHITCHAT_RE = re.compile(
    r"(作业|点名|签到|下课|上课|休息|放假|调课|考试时间|期中|期末|听清|听得清|"
    r"后排|黑板反光|谢谢大家|不好意思|慢一点|快一点|翻页|擦黑板|麦克风|话筒|同学|"
    r"少留点|复习一下|还有几次课|交一下|助教|答疑)"
)

# 数学讲课极高频泛词（降低其单凭出现就锁定锚点的权重）
_STOP_BIGRAMS: frozenset[str] = frozenset({
    "我们", "大家", "这个", "那个", "就是", "所以", "因为", "如果", "那么",
    "可以", "一个", "这里", "这样", "什么", "不是", "没有", "其实", "然后",
    "一下", "但是", "或者", "以及", "对于", "其中", "由此", "从而", "于是",
})


def normalize_for_match(text: str) -> str:
    """将 LaTeX/中文/英文混合文本归一化为适合与 ASR 匹配的纯文本副本。"""
    if not text:
        return ""
    s = text
    for pat, rep in _COMPILED_SPOKEN:
        s = pat.sub(rep, s)
    # 展开 \textbf{...} 等文本命令
    for _ in range(2):
        s = _LATEX_TEXT_CMD.sub(r" \1 ", s)
    # 补充西文人名中文译名
    low = s.lower()
    extras: list[str] = []
    for en, zh in _NAME_ALIASES.items():
        if en in low and zh not in s:
            extras.append(zh)
    s = _LATEX_CMD_RE.sub(" ", s)
    s = _LATEX_PUNCT_RE.sub(" ", s)
    if extras:
        s = s + " " + " ".join(extras)
    return re.sub(r"\s+", " ", s).strip()


def is_chitchat(text: str) -> bool:
    """判断一条 ASR 语音是否更像课堂事务/开场闲聊而非正式知识点讲解。"""
    s = (text or "").strip()
    if not s:
        return True
    zh_len = len(_ZH_CHAR_RE.findall(s))
    if zh_len <= 3 and not _EN_WORD_RE.search(s):
        return True
    hits = _CHITCHAT_RE.findall(s)
    if not hits:
        return False
    # 若同时包含明显数学术语，则不判闲聊
    if re.search(r"(定理|定义|命题|引理|推论|证明|导数|函数|极限|连续|可导|凸|凹|不等式|矩阵|多项式|域|群|环|向量|线性|维数|收敛|积分)", s):
        return False
    return True


def extract_features(text: str) -> tuple[Counter[str], Counter[str]]:
    """提取 (bigram+英文词 Counter, 中文单字 Counter)。"""
    norm = normalize_for_match(text)
    zh = _ZH_CHAR_RE.findall(norm)
    terms: Counter[str] = Counter()
    for i in range(len(zh) - 1):
        bg = zh[i] + zh[i + 1]
        if bg not in _STOP_BIGRAMS:
            terms[bg] += 1
    for w in _EN_WORD_RE.findall(norm.lower()):
        if len(w) >= 2:
            terms["en:" + w] += 1
    chars: Counter[str] = Counter(zh)
    return terms, chars


def compute_idf(docs: Sequence[Counter[str]]) -> dict[str, float]:
    """按文档集合计算平滑 IDF：log((N + 1) / (df + 1)) + 1.0。"""
    n = len(docs)
    if n == 0:
        return {}
    df: Counter[str] = Counter()
    for doc in docs:
        for k in doc:
            df[k] += 1
    return {k: math.log((n + 1.0) / (c + 1.0)) + 1.0 for k, c in df.items()}


def weighted_similarity(
    q_terms: Counter[str],
    q_chars: Counter[str],
    d_terms: Counter[str],
    d_chars: Counter[str],
    idf: dict[str, float],
) -> tuple[float, float]:
    """计算 IDF 加权 2-gram/术语相似度 + 字符级容错相似度。

    返回 (combined_score, coverage)：
    - combined_score ∈ [0, 1]
    - coverage：query 特征被 doc 覆盖的加权比例（防极短/极长误撞）
    """
    if not q_terms and not q_chars:
        return 0.0, 0.0
    if not d_terms and not d_chars:
        return 0.0, 0.0

    # 1. IDF 加权 2-gram + 英文术语（query 覆盖率与几何平均）
    q_w_total = sum(idf.get(k, 1.5) for k in q_terms)
    d_w_total = sum(idf.get(k, 1.5) for k in d_terms)
    inter_w = sum(idf.get(k, 1.5) for k in q_terms if k in d_terms)
    return _score_overlap(q_w_total, d_w_total, inter_w, len(q_chars), len(d_chars),
                          sum(1 for c in q_chars if c in d_chars))


def _score_overlap(q_w_total, d_w_total, inter_w, q_c_n, d_c_n, c_inter):
    if q_w_total > 0 and d_w_total > 0:
        cov_q = inter_w / q_w_total
        cov_d = inter_w / d_w_total
        term_score = 0.65 * cov_q + 0.35 * math.sqrt(cov_q * cov_d)
    else:
        cov_q = 0.0
        term_score = 0.0

    # 2. 字符级交叠（缓解 ASR 同音错字，如「柯西」→「科西」、「导子」→「刀子」）
    if q_c_n > 0 and d_c_n > 0:
        char_cov = c_inter / q_c_n
        char_prec = c_inter / d_c_n
        char_score = 0.6 * char_cov + 0.4 * math.sqrt(char_cov * char_prec)
    else:
        char_cov = 0.0
        char_score = 0.0

    # 2-gram 为主、单字为辅（query 太短无 2-gram 时退回单字）
    if q_w_total:
        combined = 0.78 * term_score + 0.22 * char_score
        coverage = cov_q
    else:
        combined = 0.75 * char_score
        coverage = char_cov
    return float(min(1.0, combined)), float(min(1.0, coverage))


@dataclass
class WindowCandidate:
    j_start: int
    j_end: int              # exclusive
    t_start: float
    t_end: float
    score: float
    coverage: float
    margin: float           # 与时间不重叠次佳候选的分差


class ASRWindowIndex:
    """多尺度 ASR 滑动窗口索引（w = 1..max_win，且窗口跨度 <= max_span_s）。"""

    def __init__(
        self,
        rows: Sequence[dict[str, Any]],
        *,
        max_win: int = 5,
        max_span_s: float = 30.0,
    ) -> None:
        self.rows = list(rows)
        self.n = len(self.rows)
        self.max_win = max(1, int(max_win))
        self.max_span_s = float(max_span_s)

        self.row_terms: list[Counter[str]] = []
        self.row_chars: list[Counter[str]] = []
        self.row_chitchat: list[bool] = []
        self.starts: list[float] = []
        self.ends: list[float] = []

        for r in self.rows:
            txt = str(r.get("text") or "")
            t, c = extract_features(txt)
            self.row_terms.append(t)
            self.row_chars.append(c)
            self.row_chitchat.append(is_chitchat(txt))
            st = float(r.get("start", 0.0))
            en = float(r.get("end", st))
            self.starts.append(st)
            self.ends.append(max(en, st))

        self.idf = compute_idf(self.row_terms)

        # 按术语和单字建立倒排索引，每个词在同一窗口只计一次。
        # 预存分母以免每个正文句子再次遍历全部窗口的词表。
        self._terms: dict[str, list[int]] = {}
        self._chars: dict[str, list[int]] = {}
        self._windows: list[tuple[int, int, float, int, bool]] = []
        for j in range(self.n):
            acc_t: Counter[str] = Counter()
            acc_c: Counter[str] = Counter()
            all_chit = True
            for w in range(1, self.max_win + 1):
                end_j = j + w
                if end_j > self.n:
                    break
                if w > 1 and (self.ends[end_j - 1] - self.starts[j]) > self.max_span_s:
                    break
                acc_t = acc_t + self.row_terms[end_j - 1]
                acc_c = acc_c + self.row_chars[end_j - 1]
                all_chit = all_chit and self.row_chitchat[end_j - 1]
                idx = len(self._windows)
                self._windows.append((j, end_j, sum(self.idf[k] for k in acc_t), len(acc_c), all_chit))
                for k in acc_t:
                    self._terms.setdefault(k, []).append(idx)
                for k in acc_c:
                    self._chars.setdefault(k, []).append(idx)

    def score_query_all_starts(
        self,
        query_text: str,
        *,
        j_lo: int = 0,
        j_hi: int | None = None,
    ) -> list[tuple[float, float, int]]:
        """对每个起点 j ∈ [0, n)，返回 (best_score, best_cov, best_j_end)。"""
        if self.n == 0:
            return []
        hi = self.n if j_hi is None else min(self.n, j_hi)
        lo = max(0, j_lo)
        q_t, q_c = extract_features(query_text)
        out: list[tuple[float, float, int]] = [(0.0, 0.0, j + 1) for j in range(self.n)]
        if not q_t and not q_c:
            return out
        weights = {}
        hits = Counter()
        q_total = sum(self.idf.get(k, 1.5) for k in q_t)
        # 维持原查询顺序并仍使用 sum，避免浮点舍入改变并列时的选择。
        for k in q_t:
            for idx in self._terms.get(k, ()):
                weights.setdefault(idx, []).append(self.idf[k])
        for k in q_c:
            hits.update(self._chars.get(k, ()))
        # 无交集的窗口得分为零。先短后长处理，保留并列时原有的短窗优先。
        for idx in sorted(weights.keys() | hits.keys()):
            j, end_j, d_total, d_chars, all_chit = self._windows[idx]
            if not lo <= j < hi:
                continue
            sc, cov = _score_overlap(q_total, d_total, sum(weights.get(idx, ())),
                                     len(q_c), d_chars, hits[idx])
            if all_chit:
                sc *= 0.45
            sc_adj = sc - 0.008 * (end_j - j - 1)
            if sc_adj > out[j][0]:
                out[j] = (sc_adj, cov, end_j)
        return out

    def best_match(
        self,
        query_text: str,
        *,
        t_lo: float | None = None,
        t_hi: float | None = None,
        sep_s: float = 20.0,
    ) -> WindowCandidate | None:
        """在可选时间范围 [t_lo, t_hi] 内找最佳多尺度窗口及独立次佳候选分差。"""
        if self.n == 0:
            return None
        scores = self.score_query_all_starts(query_text)
        cands: list[tuple[float, float, int, int]] = []
        for j, (sc, cov, end_j) in enumerate(scores):
            st = self.starts[j]
            if t_lo is not None and st < t_lo:
                continue
            if t_hi is not None and st > t_hi:
                continue
            if sc > 0.0:
                cands.append((sc, cov, j, end_j))
        if not cands:
            return None
        cands.sort(key=lambda x: (-x[0], x[2]))
        top_sc, top_cov, top_j, top_end = cands[0]
        top_t0, top_t1 = self.starts[top_j], self.ends[top_end - 1]

        # 次佳独立候选：时间窗口与最佳候选间隔 >= sep_s（避免与相邻重叠窗口比较）
        second_sc = 0.0
        for sc, _cov, j, end_j in cands[1:]:
            t0, t1 = self.starts[j], self.ends[end_j - 1]
            if t1 + sep_s <= top_t0 or t0 >= top_t1 + sep_s:
                second_sc = sc
                break
        return WindowCandidate(
            j_start=top_j,
            j_end=top_end,
            t_start=top_t0,
            t_end=top_t1,
            score=top_sc,
            coverage=top_cov,
            margin=max(0.0, top_sc - second_sc),
        )
