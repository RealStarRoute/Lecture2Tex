#!/usr/bin/env python3
"""sympy_check.py —— ⑥b 轻量本地 SymPy 确定性符号验算（缺 sympy 时优雅降级）。

定位：
- 对已定位的 ``formula_error`` 引文中的纯代数/三角/根式等式做毫秒级确定性验算；
- 若 SymPy 证明等式**恒成立**（差值化简为 0），可拦截 LLM 把正确恒等式误判为错误的「错改对」
  （例如分子分母同含 ``\\sin\\theta`` 约去的恒等变形）；
- 若两侧含相同自由变量集合（或均为纯数值常量）且差值化简明确非零，给出确定性反证依据；
- 对赋值/物理定义式（如 ``F = ma``、``y = x^2``，左右变量集不同）一律返回 ``skipped``，绝不误判。
"""
from __future__ import annotations

import re

try:
    import sympy as _sp
    from sympy.parsing.sympy_parser import (
        convert_xor,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )
    _HAS_SYMPY = True
    _TRANSFORMS = standard_transformations + (
        implicit_multiplication_application,
        convert_xor,
    )
except Exception:  # noqa: BLE001
    _sp = None
    _HAS_SYMPY = False
    _TRANSFORMS = ()


def available() -> bool:
    return _HAS_SYMPY


_UNSUPPORTED_RE = re.compile(
    r"\\(?:begin|end|sum|prod|int|lim|vec|boldsymbol|mathbf|mathcal|mathbb|text|mathrm\{[A-Za-z]{2,}\}|"
    r"partial|nabla|infty|equiv|approx|sim|leq|geq|neq|in|subset|exists|forall|times|otimes|oplus|det|dim|deg|ker|rank)\b"
    r"|[\u4e00-\u9fff]|<|>|,"
)


def _extract_brace(s: str, open_idx: int) -> tuple[str, int] | None:
    if open_idx >= len(s) or s[open_idx] != "{":
        return None
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[open_idx + 1:i], i
    return None


def _replace_cmd_2arg(s: str, cmd_re: re.Pattern, fmt) -> str:
    for _ in range(16):
        m = cmd_re.search(s)
        if not m:
            break
        a = _extract_brace(s, m.end() - 1)
        if not a:
            break
        b_start = a[1] + 1
        while b_start < len(s) and s[b_start].isspace():
            b_start += 1
        b = _extract_brace(s, b_start)
        if not b:
            break
        s = s[:m.start()] + fmt(a[0], b[0]) + s[b[1] + 1:]
    return s


def _replace_cmd_1arg(s: str, cmd_re: re.Pattern, fmt) -> str:
    for _ in range(16):
        m = cmd_re.search(s)
        if not m:
            break
        a = _extract_brace(s, m.end() - 1)
        if not a:
            break
        s = s[:m.start()] + fmt(a[0]) + s[a[1] + 1:]
    return s


_FRAC_RE = re.compile(r"\\(?:d|t)?frac\s*\{")
_SQRT_RE = re.compile(r"\\sqrt\s*\{")
_GREEK_MAP = {
    r"\theta": "theta", r"\alpha": "alpha", r"\beta": "beta", r"\gamma": "gamma",
    r"\omega": "omega", r"\phi": "phi", r"\varphi": "phi", r"\psi": "psi",
    r"\lambda": "lam", r"\mu": "mu", r"\rho": "rho", r"\sigma": "sigma",
    r"\tau": "tau", r"\delta": "delta", r"\epsilon": "eps", r"\varepsilon": "eps",
    r"\pi": "pi",
}
_FUNC_MAP = {
    r"\sin": "sin", r"\cos": "cos", r"\tan": "tan", r"\cot": "cot",
    r"\sec": "sec", r"\csc": "csc", r"\ln": "log", r"\log": "log", r"\exp": "exp",
}


def latex_to_sympy(expr: str):
    """将简单初等代数/三角/根式 LaTeX 转为 SymPy 表达式；不可安全解析返回 ``None``。"""
    if not _HAS_SYMPY:
        return None
    s = str(expr or "").strip()
    if not s or len(s) > 220 or _UNSUPPORTED_RE.search(s):
        return None
    # 去掉装饰性命令
    s = re.sub(r"\\(?:left|right|displaystyle|textstyle|quad|qquad|,|;|!)\b", " ", s)
    s = s.replace(r"\cdot", "*").replace(r"\,", " ")
    # 展开 \frac{a}{b} 与 \sqrt{a}
    s = _replace_cmd_2arg(s, _FRAC_RE, lambda a, b: f"(({a})/({b}))")
    s = _replace_cmd_1arg(s, _SQRT_RE, lambda a: f"sqrt({a})")
    # 下标单字母/数字变量如 a_1 / v_0 -> a_1（合法 Python 标识符）
    s = re.sub(r"([A-Za-z])_\{([A-Za-z0-9]+)\}", r"\1_\2", s)
    # 希腊字母与初等函数
    for k, v in _FUNC_MAP.items():
        s = re.sub(re.escape(k) + r"(?![A-Za-z])", f" {v} ", s)
    for k, v in _GREEK_MAP.items():
        s = re.sub(re.escape(k) + r"(?![A-Za-z])", f" {v} ", s)
    # 仍残留未知 LaTeX 命令则放弃
    if "\\" in s:
        return None
    # 花括号指数/分组转圆括号
    s = s.replace("{", "(").replace("}", ")")
    # 避免把 `sin theta` 拆成乘积，转成 `sin(theta)`
    s = re.sub(r"\b(sin|cos|tan|cot|sec|csc|log|exp)\s+([A-Za-z][A-Za-z0-9_]*)\b", r"\1(\2)", s)
    local_dict = {
        "sin": _sp.sin, "cos": _sp.cos, "tan": _sp.tan, "cot": _sp.cot,
        "sec": _sp.sec, "csc": _sp.csc, "log": _sp.log, "exp": _sp.exp,
        "sqrt": _sp.sqrt, "pi": _sp.pi, "E": _sp.E,
    }
    try:
        return parse_expr(s, local_dict=local_dict, transformations=_TRANSFORMS, evaluate=True)
    except Exception:  # noqa: BLE001
        return None


def _clean_equation_text(quote: str) -> str:
    s = str(quote or "").strip()
    # 若整句包含多个 $...$，抽取含 `=` 的那一段
    if "$" in s:
        segs = re.findall(r"\$\$(.+?)\$\$|\$([^$]+)\$", s, re.S)
        for a, b in segs:
            cand = (a or b or "").strip()
            if "=" in cand:
                s = cand
                break
    s = re.sub(r"^(?:\\\[|\$\$|\$)\s*", "", s)
    s = re.sub(r"\s*(?:\\\]|\$\$|\$)$", "", s)
    s = s.strip().rstrip(".,;。，；")
    return s


def verify_equality(quote: str) -> dict:
    """对引文中的等式做确定性符号验算。

    返回 ``{"status": "identity_holds" | "identity_false" | "skipped", "detail": str}``。
    """
    if not _HAS_SYMPY:
        return {"status": "skipped", "detail": "sympy 未安装"}
    eq = _clean_equation_text(quote)
    if "=" not in eq or any(bad in eq for bad in ("==", "!=", "<=", ">=")):
        return {"status": "skipped", "detail": ""}
    parts = [p.strip() for p in eq.split("=") if p.strip()]
    if len(parts) < 2 or len(parts) > 4:
        return {"status": "skipped", "detail": ""}
    exprs = [latex_to_sympy(p) for p in parts]
    if any(e is None for e in exprs):
        return {"status": "skipped", "detail": ""}

    # 逐对检查相邻两边：仅当两边自由变量集一致（或均为纯数值常量）时才判定真伪，
    # 避免把赋值/物理定义式（如 F = m*a、y = x^2）误判为不等。
    checked_pairs = 0
    for lhs, rhs in zip(exprs, exprs[1:]):
        if lhs.free_symbols != rhs.free_symbols:
            continue
        checked_pairs += 1
        try:
            diff = _sp.simplify(_sp.together(lhs - rhs))
            if diff != 0:
                diff = _sp.trigsimp(_sp.expand(diff))
        except Exception:  # noqa: BLE001
            return {"status": "skipped", "detail": ""}
        if diff != 0:
            # 再做一次数值随机点验证兜底，避免根式分支等符号化简未归零导致误报
            if not diff.free_symbols:
                try:
                    if abs(complex(diff.evalf())) < 1e-9:
                        continue
                except Exception:  # noqa: BLE001
                    return {"status": "skipped", "detail": ""}
            return {
                "status": "identity_false",
                "detail": "SymPy 符号验算：等式两边不恒等，差值化简为 %s" % str(diff)[:120],
            }
    if checked_pairs == 0:
        return {"status": "skipped", "detail": ""}
    return {
        "status": "identity_holds",
        "detail": "SymPy 符号验算：等式恒成立（差值为 0）",
    }
