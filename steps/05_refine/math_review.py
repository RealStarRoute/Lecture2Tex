"""数学证据复核。只从受限语法重建候选，原始 OCR 和语音一律保留在审计中。"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from collections import defaultdict

from math_speech import canonical, diff, notation, statements, visual_equations

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from math_views import candidates, load, mode, signature


def _recognitions(work, image, primary, views, directory):
    """首轮不含语音的读取与带语音终稿分开，避免把同一候选重复计票。"""
    stem = Path(str(image).replace("\\", "/")).stem + ".board_ocr.json"
    readings = {"ocr": primary}
    backend = None
    for name, folder in [("ocr", directory), ("blind", work / "board_ocr_pass1")]:
        if name == "blind" and backend == "local":
            continue
        doc = load(folder / stem)
        if name == "ocr":
            backend = doc.get("ocr_backend")
        regions = doc.get("regions", [])
        text = "\n".join(str(r.get("latex") or r.get("text") or "") for r in regions)
        if text.strip():
            readings[name] = text
        for i, r in enumerate(regions):
            for j, decision in enumerate(r.get("arbitration") or []):
                if decision.get("changed") and decision.get("final"):
                    readings[f"before_arbitration_{i}_{j}"] = decision["final"]
            for j, alt in enumerate(candidates(r)):
                if alt.strip() and alt not in readings[name]:
                    readings[f"{name}_{i}_{j}"] = alt
    for r in views.get("reads", []):
        if r.get("text"):
            readings[r["view"]] = r["text"]
    return readings


def _parse_views(readings):
    full, partial = defaultdict(set), defaultdict(set)
    for source, text in readings.items():
        for eq in visual_equations(text):
            full[eq].add(source)
        # 分式线与下划线混淆时只作局部支持，不能用来确认整条等式。
        for frag in re.findall(r"\\frac\{([^{}=]+=[^{}=]+)\}\{0\}", text):
            for eq in visual_equations(frag):
                partial[eq].add(source)
    return full, partial


def _context(ppt, spoken):
    matches = set(re.findall(r"[\u4e00-\u9fff]{2,}", ppt))
    return sorted(x for x in matches if x in spoken)[:5]


def _independent(eq, readings, choices, speech, context):
    """反向逐项核对，不使用候选生成时的分数或 LLM 判断。"""
    expected = canonical(eq)
    lhs, rhs = expected.split("=", 1)
    issues = []
    for other in choices:
        if other == expected:
            continue
        left, right = other.split("=", 1)
        if left == lhs and right != rhs:
            issues.extend(diff(expected, other) or ["等式右侧"])
    if re.search(
        "写错|不是这么写|反例|不成立|错的|错了|不对(?!不对)", context.replace("对不对", "")
    ):
        issues.append("教师纠错或反例")
    if speech.get("caution"):
        issues.append("口述可能为提问、否定或举例")
    if re.search(r"[/]0\b", expected):
        issues.append("分母为零")
    shapes = list(
        re.finditer(r"(?<![A-Za-z])([A-Z])\s*(?:是|为|:|：)?\s*(\d+)\s*[x×乘]\s*(\d+)", context)
    )
    for mat in shapes:
        for other in shapes:
            if mat[1] + other[1] in expected and mat[3] != other[2]:
                issues.append("已知矩阵维度与乘法不兼容")
    matched = [k for k, v in readings.items() if expected in set(visual_equations(v))]
    return sorted(set(issues)), matched


def decide(readings, spoken, ppt, context, role):
    """语音提出等式，视觉负责选择上下标；课件只能佐证，不能替代板书。"""
    full, parts = _parse_views(readings)
    ppt_math = set(visual_equations(ppt))
    ppt_math.update(re.findall(r"[a-zA-Z](?:[+-][a-zA-Z])+=0", canonical(ppt)))
    checks = []
    for item in spoken:
        options = [item["latex"]] + item["alternatives"]
        matching = [e for e in options if canonical(e) in full or canonical(e) in parts]
        if not matching:
            continue
        eq = matching[0]
        norm = canonical(eq)
        issues, confirm = _independent(eq, readings, full, item, context + " " + ppt)
        if len(matching) > 1:
            issues.append("上下标有多个解释")
        if role == "question":
            issues.append("课堂提问")
        if issues:
            grade = "conflict"
        elif not confirm:
            # 局部片段必须与另一条完整等式共用一侧，且有两种视觉读数。
            linked = any(norm.split("=")[1] == e.split("=")[0] for e in full)
            grade = "medium" if len(parts.get(norm, set())) >= 2 and linked else "low"
        elif (
            not item["alternatives"]
            and "ocr" in confirm
            and (len({k.split("_")[0] for k in confirm}) >= 2 or norm in ppt_math)
            and role not in ("question", "derivation")
        ):
            grade = "high"
        else:
            grade = "medium"
        checks.append(
            dict(
                latex=eq,
                grade=grade,
                issues=issues,
                views=confirm,
                fragment=sorted(parts.get(norm, set())),
                ppt=norm in ppt_math,
                speech=item,
                source="speech",
            )
        )
    # 归纳同一课件条件下的编号代入。每条必须在板书完整出现，绝不补推未写步骤。
    if role == "derivation":
        groups = defaultdict(list)
        for eq in full:
            indices = set(re.findall(r"_(\d+)", eq))
            base = re.sub(r"_\d+", "", eq)
            if (
                len(indices) == 1
                and base in ppt_math
                and "ocr" in full[eq]
                and re.fullmatch(r"[a-zA-Z]_\d(?:[+-][a-zA-Z]_\d)+=0", eq)
            ):
                groups[base].append(eq)
        for base, eqs in groups.items():
            if len(eqs) < 2:
                continue
            for eq in sorted(eqs):
                same = next((c for c in checks if canonical(c["latex"]) == eq), None)
                if same:
                    # 反问式证明只呈现板上已有的代入条件；否定/反例仍然禁止自动确认。
                    if (
                        same["issues"] == ["口述可能为提问、否定或举例"]
                        and re.search("是不是.{0,4}(得到|推出|有了)", same["speech"]["quote"])
                        and not re.search("反例|写错|不对|不成立|错误", context)
                    ):
                        same.update(
                            grade="medium",
                            source="indexed_condition",
                            ppt=True,
                            issues=["保留课堂反问，核对课件代入条件"],
                        )
                    continue
                issues, confirm = _independent(eq, readings, full, {}, context)
                checks.append(
                    dict(
                        latex=eq,
                        grade="conflict" if issues else "medium",
                        issues=issues,
                        views=confirm,
                        ppt=True,
                        source="indexed_condition",
                    )
                )
    for item in spoken:
        if any(c.get("speech") == item for c in checks):
            continue
        # 相同左侧的系数/符号冲突单独登记，不用常识替老师纠错。
        for possible in [item["latex"]] + item["alternatives"]:
            s = canonical(possible)
            rhs = s.split("=", 1)[1]
            near = [
                v
                for v in full
                if v.split("=", 1)[0] == s.split("=", 1)[0]
                or (v.split("=", 1)[1] == rhs and len(rhs) > 2)
            ]
            if near:
                checks.append(
                    dict(
                        latex=possible,
                        grade="conflict",
                        issues=diff(s, near[0]),
                        other=near[0],
                        source="speech",
                        speech=item,
                    )
                )
                break
    if role == "derivation":
        checks.sort(key=lambda c: canonical(readings.get("ocr", "")).find(canonical(c["latex"])))
    return checks


def _block_role(blocks):
    roles = {h.get("role") for b in blocks for h in (b.get("teaching") or {}).values()}
    return next(
        (r for r in ["derivation", "question", "emphasis_candidate", "spelling"] if r in roles),
        "supplement",
    )


def conventional(sections, rows, speech):
    """普通整板只附证据，不根据长时间窗里碰巧提到的变量重写整段。"""
    index = {
        r.get("image"): r
        for r in rows
        if isinstance(r, dict)
        and (r.get("mode") == "classroom" or r.get("cause") in ("erase", "end"))
        and r.get("cause") != "mixed_delta"
        and r.get("mode") != "ppt"
    }
    audit = []
    seen = set()
    for section in sections:
        for block in section["blocks"]:
            image = block.get("board")
            if image not in index or block.get("kind") not in ("text", "formula"):
                continue
            text = block["text"]
            if "=" not in text:
                continue
            raw = index[image]
            spans = raw.get("time_spans") or [[raw.get("t_start"), raw.get("t_done")]]
            for item in speech:
                span = next(
                    (
                        [a, b]
                        for a, b in spans
                        if a is not None and b is not None and a <= item["start"] <= b
                    ),
                    None,
                )
                if not span:
                    continue
                for eq in [item["latex"]] + item["alternatives"]:
                    key = canonical(eq)
                    if (image, key) in seen:
                        continue
                    fragments = re.split(r"\$|\\(?:Rightarrow|implies)|[，。；,;:\n]", text)
                    if key not in [canonical(x) for x in fragments]:
                        continue
                    seen.add((image, key))
                    grade = "conflict" if item["caution"] else "medium"
                    info = dict(
                        image=image,
                        span=span,
                        grade=grade,
                        role="confirmation",
                        quote=item["quote"],
                        spoken_at=item["start"],
                        issues=["疑问或否定语境"] if item["caution"] else [],
                    )
                    block.setdefault("math_review", info)
                    audit.append(
                        dict(
                            info,
                            checks=[dict(latex=eq, grade=grade, speech=item)],
                            inserted=[],
                            frames=[],
                            readings={"ocr": text[:500]},
                        )
                    )
    return audit


def timeline(row, role, nearby, ocr, previous):
    """同页连续书写串为事件。动作仅作为口述线索，不能凭“画”认定已有图。"""
    slide = row.get("slide")
    prior = previous.get(slide) if slide else None
    a, b = row["t_start"], row["t_done"]
    link = (
        prior["image"]
        if prior and 0 <= a - prior["start"] <= 90 and a - prior["end"] <= 30
        else None
    )
    if slide:
        previous[slide] = dict(start=a, end=b, image=row["image"])
    cues = []
    for u in nearby:
        hits = [
            k
            for k, pattern in (
                ("作图", r"画|直线|曲线|一根线|几何直观"),
                ("比较", r"比较|对比|不一样|不一定|区别|相同|比较像"),
                ("推导", r"证明|假设|代入|推出|得到"),
                ("术语", r"叫做|英文|英语|拼写|记作"),
            )
            if re.search(pattern, u.text)
        ]
        symbols = list(notation(u.text))
        if hits or symbols:
            cues.append(dict(t=u.start, quote=u.text, actions=hits, notation=symbols))
    return dict(
        image=row["image"],
        slide=slide,
        span=[a, b],
        role=role,
        previous=link,
        visible_at=row.get("t_picked"),
        change_window=row.get("change_window"),
        bilingual=bool(
            re.search(r"[\u4e00-\u9fff]{2}", ocr)
            and re.search(r"(?<![\\a-zA-Z])[a-zA-Z]{3,}\b", ocr)
        ),
        cues=cues,
    )


def review(sections, bundle, *, directory=None, timeline_out=None, allow_figures=True):
    start = time.monotonic()
    level = mode()
    root = bundle.workdir
    directory = Path(directory) if directory else root / "board_ocr"
    meta = {
        "mode": level,
        "extra_api_calls": 0,
        "extra_api_cny": 0.0,
        "limit_cny": 0.30,
        "events": 0,
        "review_queue": [],
    }
    audit = []
    if level == "off":
        return meta, audit
    pages = {p.image: p for p in bundle.boards}
    raw = bundle.raw_ocr if isinstance(bundle.raw_ocr, dict) else {}
    rows = [
        r for r in raw.get("boards", []) if isinstance(r, dict) and r.get("cause") == "mixed_delta"
    ]
    if not rows and not any(
        r.get("mode") != "ppt"
        and (r.get("mode") == "classroom" or r.get("cause") in ("erase", "end"))
        for r in raw.get("boards", [])
        if isinstance(r, dict)
    ):
        return meta, audit
    speech = statements(bundle.asr_items)
    audit.extend(conventional(sections, raw.get("boards", []), speech))
    meta["review_queue"].extend(e["image"] for e in audit if e["grade"] == "conflict")
    cache = load(directory / "math_views.json") if rows else {}
    if cache.get("mode") != level or any(
        not record.get("signature") or record["signature"] != signature(root, row)
        for row in rows
        if (record := cache.get("records", {}).get(row.get("image")))
    ):
        cache = {}
    meta["vision_seconds"] = cache.get("elapsed_s", 0)
    meta["local_reads"] = cache.get("reads", 0)
    by_board = defaultdict(list)
    for section in sections:
        for b in section["blocks"]:
            if b.get("board"):
                by_board[b["board"]].append((section, b))
    previous = {}
    history = {}
    for row in sorted(rows, key=lambda r: r.get("t_start") or 0):
        image = row.get("image")
        if image not in pages:
            continue
        page = pages[image]
        a, b = page.t_start, page.t_done
        if a is None or b is None:
            continue
        blocks = [blk for _, blk in by_board[image]]
        role = _block_role(blocks)
        slide = pages.get(row.get("slide"))
        ppt = "\n".join(l.text for l in slide.lines) if slide else ""
        nearby = [
            u for u in bundle.asr_items if a - 12 <= u.start <= b + 3 and u.end - u.start <= 30
        ]
        context = " ".join(u.text for u in nearby)
        spoken = [s for s in speech if a - 12 <= s["start"] <= b + 3]
        view = cache.get("records", {}).get(image, {})
        readings = _recognitions(
            root, image, "\n".join(l.text for l in page.lines), view, directory
        )
        if timeline_out is not None:
            timeline_out.append(timeline(row, role, nearby, readings["ocr"], history))
        if not blocks:
            # 去重或不可读的局部仅记入时间线，不能跨板插入正文。
            continue
        checks = decide(readings, spoken, ppt, context, role)
        if re.search(r"不一定\s*(?:相?等|等于)", context) and any(
            re.search(r"\\ne(?:q)?\b|≠", text) for text in readings.values()
        ):
            checks.append(
                dict(
                    grade="conflict",
                    source="modality",
                    issues=["教师说的是不一定相等，不能断言始终不等"],
                )
            )
        if not checks and not view and not spoken and not re.search(r"[=_^]", readings["ocr"]):
            continue
        evt = dict(
            image=image,
            slide=row.get("slide"),
            span=[a, b],
            role=role,
            context=context[:600],
            ppt_terms=_context(ppt, context),
            checks=checks,
            readings=readings,
            frames=view.get("frames", []),
            speech=spoken,
            inserted=[],
        )
        audit.append(evt)
        grade = (
            "conflict"
            if any(c["grade"] == "conflict" for c in checks)
            else (
                "high"
                if checks and all(c["grade"] == "high" for c in checks)
                else "medium" if any(c["grade"] == "medium" for c in checks) else "low"
            )
        )
        evt["grade"] = grade
        if grade in ("conflict", "low"):
            meta["review_queue"].append(image)
        compact = dict(
            image=image,
            slide=evt["slide"],
            span=[a, b],
            grade=grade,
            role=role,
            spoken_at=nearby[0].start if nearby else a,
            quote=context[:400],
            issues=sorted({x for c in checks for x in c["issues"]}),
        )
        compact["visible_at"] = row.get("t_picked")
        for block in blocks:
            if block.get("kind") != "speech":
                block["math_review"] = compact
        # 仅对原本回退到局部原图的部分添加可追溯的公式，避免覆盖已存在正文。
        anchor = next(
            (
                (s, z)
                for s, z in by_board[image]
                if z.get("kind") == "figure" and z.get("image") == image
            ),
            None,
        )
        if (
            not anchor
            and allow_figures
            and grade in ("low", "conflict")
            and re.fullmatch(r"boards/delta_\d+\.png", image)
            and (root / image).is_file()
        ):
            # 即使术语命中 ASR，等式仍有可能冲突。保留原图，避免原始错误等式流入写作。
            for sec, block in by_board[image]:
                if block.get("kind") not in ("formula", "text") or not re.search(
                    r"[=≠^_]|\\ne(?:q)?\b", block.get("text", "")
                ):
                    continue
                src = "figure:" + Path(image).stem
                fig = dict(
                    kind="figure",
                    image=image,
                    board=image,
                    text="板书待复核",
                    src=src,
                    sources=[src],
                    math_review=compact,
                    t=block.get("t"),
                    time_quality=block.get("time_quality"),
                    t_span=block.get("t_span"),
                )
                sec["blocks"].insert(sec["blocks"].index(block) + 1, fig)
                anchor = sec, fig
                meta["added_crops"] = meta.get("added_crops", 0) + 1
                break
        if anchor and grade in ("low", "conflict"):
            for block in blocks:
                if block.get("kind") in ("text", "formula") and re.search(
                    r"[=≠^_]|\\ne(?:q)?\b", block.get("text", "")
                ):
                    block["reference_only"] = True
        if not anchor or grade in ("low", "conflict") or role == "question":
            continue
        sec, fig = anchor
        for check in checks:
            if check["grade"] not in ("high", "medium"):
                continue
            eq = check["latex"]
            key = canonical(eq)
            if a - previous.get(key, -1000) < 60:
                continue
            previous[key] = b
            s = check.get("speech")
            t = s["start"] if s else a
            src = f"math:{page.key}:{len(evt['inserted'])+1}"
            rec = dict(
                kind="formula",
                text=eq,
                src=src,
                sources=[src],
                board=image,
                t=t,
                t_span=[s["start"], s["end"]] if s else [a, b],
                time_quality="phrase" if s else fig.get("time_quality"),
                math_review={
                    **compact,
                    "grade": check["grade"],
                    "spoken_at": t,
                    "quote": s["quote"] if s else context[:400],
                },
                teaching={src: dict(mode="classroom", role=role, slide=evt["slide"])},
            )
            sec["blocks"].insert(sec["blocks"].index(fig), rec)
            evt["inserted"].append(eq)
    meta["review_queue"] = list(dict.fromkeys(meta["review_queue"]))
    meta["events"] = len(audit)
    meta["recovered"] = sum(len(e["inserted"]) for e in audit)
    meta["seconds"] = round(time.monotonic() - start, 3)
    return meta, audit
