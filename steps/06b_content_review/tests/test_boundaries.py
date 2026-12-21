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
