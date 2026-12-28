"""跨块上下文、复核引用和重试切分的离线回归。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as cr
import review_policy as policy


class BoundariesTest(unittest.TestCase):
    def scan(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"notes.tex"
            p.write_text(text, encoding="utf8")
            return cr.scan_notes(p)

    def test_withdrawal_that_assumes_a_correction_needs_literal_check(self):
        scan = self.scan("m,n>N 时有约束\n取 m=n、n=N+1，故 n 可任取。")
        for vote, proof, level, withdraw in [
            ("error", "L2 代入 m=n=N+1 推出 n 固定，与任取矛盾", "B", False),
            ("error", "L1 代入 m=n=N+1 推出 n 固定，与任取矛盾", "E", False),
            ("unknown", "L2 还无法核实变量之间的约束", "E", False),
            ("valid", "L2 确有符号笔误，但猜测原意正确", "E", False),
            ("valid", "L2 根据上下文可推出这是独立两组变量的重命名", "E", True),
        ]:
            answers = iter([("defend","L2 由对称可推出最后的结论成立"),
                            ("valid","L2 是下标笔误，改为 m=N+1 即可推出"),
                            (vote,proof)])
            seen = []
            def complete(messages):
                seen.append(json.loads(messages[-1]["content"]))
                decision, reason = next(answers)
                return json.dumps(dict(decision=decision,proof=reason))
            item = dict(tex_line=2,reason="推导不成立",check="代入 m=n 后变量取值矛盾")
            self.assertEqual(policy.challenge(item,{},complete,scan=scan),level)
            self.assertEqual(item.get("state")=="withdrawn",withdraw)
            self.assertEqual(item["literal_review"]["decision"],vote)
            self.assertNotIn("辩护",seen[2])
            self.assertNotIn("reason",seen[2]["指控"])

    def test_public_evidence_only_reaches_disputed_arbitration(self):
        scan = self.scan("连续型随机变量的概率密度是累积分布函数的导数。")
        scan["web_evidence"] = {"density": {"refs": [
            dict(title="参考资料", excerpt="公开的概率定义", url="https://math.pku.edu.cn/stats")]}}
        seen = []

        def complete(messages):
            seen.append(json.loads(messages[-1]["content"]))
            return json.dumps(dict(decision="defend" if len(seen) == 1 else "valid",
                                   proof="L1 在条件成立时可推出原稿中的结论。"))

        item = dict(tex_line=1, reason="定义错误", check="代入特殊值导致矛盾")
        policy.challenge(item, {}, complete, scan=scan)
        self.assertEqual(len(seen), 2)
        self.assertNotIn("外部旁证", seen[0])
        self.assertIn("公开的概率定义", seen[1]["外部旁证"])
        self.assertTrue(item["web_consulted"])
        self.assertEqual(item["state"], "withdrawn")

    def test_weighted_groups_use_column_not_neighboring_row(self):
        sample = r"""编号 & 能量分配 & \(n_0\) & \(W\) \\
1 & \(2\) & 2 & 3 \\
2 & \(1+1\) & 1 & 3 \\
\end{tabular}
\bar n_0
&=\frac{1}{6}\Big[
2(3)
+1(3)\Big]\\
&=\frac{9}{6}"""
        def proof(text):
            return policy.weighted_table_proof(text.splitlines(), 8, "加权求和错误")
        self.assertIn("加权和为 9", proof(sample))
        for invalid in [sample.replace("+1(3)", "+1(4)"), sample.replace("9", "8"),
                        sample.replace("& 2 &", "& 1 &"), sample.replace("1+1", "2")]:
            self.assertFalse(proof(invalid))
        self.assertFalse(policy.weighted_table_proof(sample.splitlines(), 8, "符号含义未定义"))

    def test_expanded_ground_state_weights(self):
        rows = [r"个人票数（降序） & \(W\) & \(n_0\) & \(n_0 W\) \\",
                r"\(2,0,0\) & 3 & 2 & 6 \\", r"\(1,1,0\) & 3 & 1 & 3 \\",
                r"合计（2 种） & 6 & & 9 \\", r"\end{tabular}",
                r"\overline{n}_0={}&2\left(\frac{3}{6}\right)",
                r"+1\left(\frac{3}{6}\right)", "=1.5"]
        proof = lambda data: policy.weighted_table_proof(data,7,"多项式系数算错")
        self.assertIn("9/6",proof(rows))
        self.assertFalse(proof(rows[:-1]))
        for j in (1,2,6):
            bad = rows.copy()
            bad[j] = bad[j].replace("3","4")
            self.assertFalse(proof(bad))

    def test_expansion_scope_closure_and_conflicting_claims(self):
        rows = [r"个人票数（降序） & \(W\) & \(n_0\) & \(n_0 W\) \\",
                r"\(3,0,0\) & 3 & 2 & 6 \\", r"\(2,1,0\) & 6 & 1 & 6 \\",
                r"\(1,1,1\) & 1 & 0 & 0 \\", r"合计（3 种） & 10 & & 12 \\",
                r"\end{tabular}", "", r"\overline{n}_0={}&2\left(\frac{3}{10}\right)",
                r"+1\left(\frac{6}{10}\right)\\", r"&+0\left(\frac{1}{10}\right)",
                r"=\frac{6}{5}\approx 1.200."]
        item = dict(tex_line=9, tex_line_end=9, quote=rows[8][1:-2], category="formula_error",
                    reason="宏观态的多项式系数计算错误，应为 3 而非 6。")
        proof = lambda data, **extra: policy.contextual_rebuttal(dict(item, **extra), self.scan("\n".join(data)))
        self.assertIn("12/10", proof(rows))
        self.assertIn("L3", proof(rows))
        same = rows.copy()
        same[6] = r"\subsection{求平均} 可区分粒子的微观态等可能，总微观态数 \(10\)。"
        self.assertIn("12/10", proof(same))
        same[6] = same[6].replace("10","11")
        self.assertFalse(proof(same))
        for index, bad in [(10, r"=\frac{3}{5}"),(10, r"=\frac{6}{5}\approx 1.210."),
                           (10, r"=1.2=4"),(5, ""), (6, r"\section{另一题}"),
                           (6,"改为不可区分粒子"),(6, r"\begin{example}"),
                           (8,rows[8].replace("{6}","{3}"))]:
            changed = rows.copy()
            changed[index] = bad
            with self.subTest(bad=bad):
                self.assertFalse(proof(changed))
        for change in (dict(quote=rows[9]),dict(tex_line_end=11),dict(rule="other"),
                       dict(category="missing_condition"),dict(reason="加权求和未给出等概率假设"),
                       dict(reason="多项式系数算错且末项符号未定义")):
            self.assertFalse(proof(rows,**change))

    def test_weighted_proof_reaches_review_report_and_carry(self):
        from unittest.mock import patch
        rows = [r"个人票数（降序） & \(W\) & \(n_0\) & \(n_0 W\) \\",
                r"\(2,0,0\) & 3 & 2 & 6 \\", r"\(1,1,0\) & 3 & 1 & 3 \\",
                r"合计（2 种） & 6 & & 9 \\", r"\end{tabular}",
                r"\overline{n}_0={}&2\left(\frac{3}{6}\right)",
                r"+1\left(\frac{3}{6}\right)", "=1.5"]
        issue = dict(tex_line=7, tex_line_end=7, quote=rows[6][1:], category="formula_error",
                     reason="多项式系数算错", confirmed=True, confidence="high", severity="A")
        stub = dict(status="ok", consensus=[issue.copy()], pending=[], failures=[],
                    score=dict(n_valid=2,n_failed=0,value=90,per_run=[90,90]))
        cfg = dict(mode="model", workflow="repeat-and-aggregate", runs=2, aggregate="mean",
                   model="offline", max_tokens=3000, id="offline", block_lines=80, block_chars=6000)
        with tempfile.TemporaryDirectory() as tmp, patch.object(cr.PGL,"review",return_value=stub):
            source = Path(tmp)/"notes.tex"
            source.write_text("\n".join(rows),encoding="utf8")
            scan = cr.scan_notes(source)
            result = cr.run_review(scan,[],complete=self.fail,cfg=cfg)
            self.assertEqual(result["failures"],[])
            self.assertFalse(result["confirmed"])
            doc = cr.build_report(notes_path=source, fuse_path=None, scan=scan, cfg=cfg,
                                  result=result, attempts=[], rewrite={}, fuse_found=False, fuse_sha="")
            self.assertIn("9/6",doc["withdrawn"][0]["rebuttal"])
            saved = dict(notes=doc["notes"], confirmed_errors=[], pending=[])
            old = dict(notes=doc["notes"], confirmed_errors=[issue])
            policy.carry(saved,old,scan,self.fail)
            self.assertIn("9/6",saved["withdrawn"][0]["rebuttal"])
            self.assertTrue(issue["confirmed"])

    def test_state_weight_is_not_the_marginal_energy_density(self):
        from unittest.mock import patch
        rows = [r"\subsection{相空间} \qquad E_k=mv^2/2",
                r"\tsmarkcopy{1:12}{相互独立时，联合分布为乘积：}",
                r"\[", r"p_{ab}(\vec u,\vec x)", r"=p_a(\vec u)p_b(\vec x)",
                r"=A\exp\!\left(-\frac{E_k+E_p}{k_BT}\right).",r"\]",
                r"记总能量",r"\[",r"E=E_k+E_p,",r"\]", "则",r"\[",
                r"p_{ab}(E)=A\exp\!\left(-\frac{E}{k_BT}\right).",r"\]",
                r"某一微观状态的概率与该状态的能量 \(E\) 有关，且与",
                r"\[",r"\mathrm{e}^{-E/(k_BT)}",r"\]",
                r"成正比；某一状态区间的粒子数还须乘以该区间的状态数（简并度或态密度）。"]
        item = dict(tex_line=14, tex_line_end=14, quote=rows[13], category="missing_condition",
                    reason="能量分布函数须含态密度（简并度）因子，缺失该因子。",
                    check_type="definition_violation",provenance="focus_review",agreement="focus",
                    independent_votes=1, verified_votes=1)
        def proof(data, **extra):
            with patch.dict("os.environ",L2T_GPU_ECONOMY="1"):
                return policy.contextual_rebuttal(dict(item,**extra),self.scan("\n".join(data)))
        self.assertIn("态密度", proof(rows))
        preface = rows.copy()
        preface[1] = r"\qquad E_k=mv^2/2 " + preface[1]
        self.assertIn("态密度", proof(preface))
        for index, bad in [(1,"能量分布函数为"), (3,"p(E)"),(5,rows[5].replace("E_k+","E_k-")),
                           (9,"E=E_p-E_k"), (11,"则单位能量的概率密度为"),
                           (15,r"\subsection{另一模型}"+rows[15]),
                           (15,rows[15].replace("微观状态","能量区间")),
                           (17,rows[17].replace("-E","E")), (19,"成正比。"),
                           (19,rows[19].replace("还须","不须")),
                           (19, rows[19]+"此式即能量概率密度。"),
                           (19, rows[19]+r"将 \(p_{ab}(E)\mathrm{d}E\) 积分归一。")]:
            changed = rows.copy()
            changed[index] = bad
            with self.subTest(bad=bad):
                self.assertFalse(proof(changed))
        for change in (dict(quote="E"),dict(tex_line_end=15),dict(independent_votes=2),
                       dict(reason="须含态密度且指数符号错误"),dict(reason="常数缺少单位")):
            self.assertFalse(proof(rows,**change))

    def test_daily_quota_stops_all_lanes_but_transient_limit_retries(self):
        import io
        from urllib.error import HTTPError
        from unittest.mock import patch
        import pgl_adapter as adapter
        for reason, calls in (("本设备今日生成量较多，请稍后重试", 1), ("请求较多，请稍后重试", 6)):
            def fail(*args, **kwargs):
                body = io.BytesIO(json.dumps({"error": reason}).encode())
                raise HTTPError("https://example.org", 429, "rate", {}, body)
            with patch.object(adapter, "gateway_for", return_value=True), \
                    patch.object(adapter, "gateway_open", side_effect=fail) as op:
                request = adapter.openai_complete("https://example.org", "mock",
                    retries=3, retry_wait=0, recorder=lambda **kw: None)
                for _ in range(2):
                    with self.assertRaises(adapter.Unavailable):
                        request([{"role": "user", "content": "test"}])
                self.assertEqual(op.call_count, calls)

    def test_budget_contention_reduces_parallel_requests(self):
        import io
        import time
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from urllib.error import HTTPError
        from unittest.mock import patch
        import pgl_adapter as adapter
        busy = peak = count = 0
        lock = threading.Lock()
        def send(*args, **kwargs):
            nonlocal busy, peak, count
            with lock:
                count += 1
                if count == 1:
                    data = json.dumps({"error": "今日团队模型预算不足（含进行中的请求预留金额）"})
                    raise HTTPError("https://example.org", 429, "rate", {}, io.BytesIO(data.encode()))
                busy += 1
                peak = max(peak,busy)
            time.sleep(0.02)
            with lock:
                busy -= 1
            return io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')
        with patch.object(adapter, "gateway_for", return_value=True), \
                patch.object(adapter, "gateway_open", side_effect=send):
            request = adapter.openai_complete("https://example.org","mock",retry_wait=0,recorder=lambda **kw:None)
            msg = [{"role":"user","content":"test"}]
            self.assertEqual(request(msg), "ok")
            with ThreadPoolExecutor(max_workers=4) as pool:
                self.assertEqual(list(pool.map(request, [msg]*4)), ["ok"]*4)
            self.assertEqual(peak,1)
            self.assertEqual(count,6)

    def test_lead_and_equation(self):
        for lead in (r"\tsmarkcopy{1:27:50}{例如非刚性双原子分子，有}",
                     r"\tsmarkcopy{1:31:05}{对刚性分子 $s=0$，有}"):
            s = self.scan("\n".join([r"\section{热容}", "甲", "乙", lead,
                                     r"\begin{equation}", "i=t+r", r"\end{equation}", "后记"]))
            blocks = cr.build_blocks(s, max_lines=4)
            target = next(b for b in blocks if any(x["line"] == 4 for x in b["lines"]))
            self.assertEqual([r["line"] for r in target["lines"]], [4, 5, 6, 7])
            self.assertIsNone(cr._retry_split(s, target["lines"], dict(block_lines=4, block_chars=500)))
            self.assertEqual([x["line"] for b in blocks for x in b["lines"]], list(range(1,9)))

    def test_solution_and_long_proof(self):
        lines = [r"\begin{example}", "问题", r"\end{example}", r"\begin{solution}",
                 "答案", r"\end{solution}", r"\begin{proof}"] + ["x"]*15 + [r"\end{proof}"]
        s = self.scan("\n".join(lines))
        blocks = cr.build_blocks(s, max_lines=6)
        self.assertEqual(blocks[0]["lines"][-1]["line"], 6)
        self.assertTrue(all(len(b["lines"]) <= 6 for b in blocks))
        self.assertEqual([r["text"] for b in blocks for r in b["lines"]], lines)

    def test_tail_preserves_its_own_evidence_even_when_first_part_is_full(self):
        source = [f"formula{n:04d}" for n in range(cr.MAX_EVIDENCE + 1)]
        index = [dict(kind="formula", norm=cr._norm(t), src=t, text=t, t=1, clock="00:01") for t in source]
        rows = [dict(line=i+1,text=t) for i,t in enumerate(source)]
        self.assertEqual(len(cr.attach_evidence(dict(lines=rows), index)), cr.MAX_EVIDENCE)
        evidence = cr.attach_evidence(dict(lines=rows, continuation_line=len(rows)), index)
        self.assertEqual([ev["src"] for ev in evidence], source)

    def test_short_conclusion_stays_with_derivation_only_within_budget(self):
        from unittest.mock import patch
        start = [r"\begin{example}", "求和", r"\end{example}"] + ["中间推导"]*47
        def split(tail, **limits):
            source = start + tail
            scan = self.scan("\n".join(source))
            blocks = cr.build_blocks(scan, **limits)
            self.assertEqual([r["line"] for b in blocks for r in b["lines"]], list(range(1,len(source)+1)))
            return [len(b["lines"]) for b in blocks]
        ending = [r"\tsmarkcopy{03:24}{故}", r"\[", "S=4.", r"\]"]
        with patch.dict("os.environ", {"L2T_AUTO_PDF":"1","L2T_GPU_ECONOMY":"1"}):
            self.assertEqual(split(ending), [54])
            self.assertEqual(split(ending, max_lines=50), [50,4])
            self.assertEqual(split(["因此得证。",r"\subsection{另一个问题}"]), [50,2])
            self.assertEqual(split(["从而得证。",r"\begin{problem}", "求证", r"\end{problem}"]), [50,4])
            self.assertEqual(split(["因此" + "x"*3300]), [50,1])
        with patch.dict("os.environ", {"L2T_GPU_ECONOMY":"0"}):
            self.assertEqual(split(ending), [50,4])

    def test_gpu_review_units_and_implication_hypothesis(self):
        from unittest.mock import patch
        s = self.scan("多项式\n不可约幂整除\n概率密度")
        with patch.dict("os.environ",{"L2T_GPU_ECONOMY":"1"}):
            ctx = cr._review_context(s,[dict(line=2,text="不可约幂整除")])
            self.assertIn("同为假不构成反例",ctx)
            self.assertNotIn("密度乘体积元",ctx)
            ctx = cr._review_context(s,[dict(line=3,text="概率密度")])
            self.assertIn("密度乘体积元",ctx)
        with patch.dict("os.environ",{"L2T_GPU_ECONOMY":"0"}):
            ctx = cr._review_context(s,[dict(line=3,text="概率密度")])
            self.assertNotIn("密度乘体积元",ctx)

    def test_read_only_cross_boundary(self):
        s = self.scan("无关内容\n\\section{热容}\n仅对刚性分子\n公式\n解答\n\\section{另一节}\n新条件")
        ctx = cr._review_context(s, [dict(line=4, text="公式")])
        self.assertIn("L3 仅对刚性分子", ctx)
        self.assertIn("L5 解答", ctx)
        self.assertNotIn("新条件", ctx)
        self.assertNotIn("无关内容", ctx)

    def test_reopen_original_before_correction(self):
        s = self.scan("刚性分子振动数 s=0\n系数 t+r\n后文计算")
        for line, expected in [(1, "E"), (99, "B")]:
            def reply(messages):
                req = json.loads(messages[-1]["content"])
                if "仲裁" not in messages[0]["content"]:
                    self.assertNotIn("check", req["指控"])
                    self.assertNotIn("reason", req["指控"])
                raw = req["原稿逐行复核"]
                self.assertIn("L1 刚性分子", raw)
                self.assertIn("L3 后文计算", raw)
                return json.dumps({"decision": "valid" if "仲裁" in messages[0]["content"] else "defend",
                                   "proof": f"L{line} 给定刚性，代入 s=0 则系数为 t+r"})
            issue = dict(tex_line=2, reason="条件不成立", check="反例：取 s=1 则不等")
            result = policy.challenge(issue, {"lines": []}, reply, scan=s)
            self.assertEqual(result, expected)
            self.assertEqual(issue.get("state") == "withdrawn", line == 1)
