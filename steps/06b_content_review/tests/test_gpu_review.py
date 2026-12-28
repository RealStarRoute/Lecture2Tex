"""双裁判路由、严格复核缓存、相邻命题和证明。"""
import json
import sys
from pathlib import Path
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as review
import review_policy as policy


class ChangedReviewTests(unittest.TestCase):
    def test_gpu_proposes_on_text_lane_and_keeps_both_reviewers(self):
        from unittest.mock import patch
        cfg = dict(runs=2, second_judge="text", patch_proposer="text")
        def primary(messages):
            return "primary"
        def secondary(messages):
            return "text"
        with patch.dict(review.os.environ, L2T_GPU_ECONOMY="1"):
            self.assertIs(review._patch_proposer(primary, cfg), primary)
            primary.second_judge = secondary
            self.assertIs(review._patch_proposer(primary, cfg), secondary)
            self.assertIs(primary.second_judge, secondary)
            self.assertIs(review._patch_proposer(primary, dict(cfg, runs=1)), primary)
            self.assertIs(review._patch_proposer(primary, dict(cfg, patch_proposer="other")), primary)
        with patch.dict(review.os.environ, L2T_GPU_ECONOMY="0"):
            self.assertIs(review._patch_proposer(primary, cfg), primary)

    def test_parallel_challenges_bound_concurrency_and_propagate_failure(self):
        from threading import Barrier, Lock
        claims = [dict(line=n) for n in range(4)]
        pair = Barrier(2,timeout=4)
        lock = Lock()
        busy = peak = 0
        def verify(item):
            nonlocal busy, peak
            with lock:
                busy += 1
                peak = max(busy,peak)
            pair.wait()
            item["proof"] = item["line"]
            with lock:
                busy -= 1
        review._challenge_claims(claims,verify,parallel=True)
        self.assertEqual(peak,2)
        self.assertEqual([x["proof"] for x in claims],list(range(4)))
        def fail(item):
            if item["line"]==2:
                raise ValueError("invalid review")
        with self.assertRaises(ValueError):
            review._challenge_claims(claims,fail,parallel=True)

    def test_priority_preserves_source_order_and_failures(self):
        class Pool:
            map = staticmethod(map)
        blocks = [dict(lines=[dict(text="x"*size)]) for size in (20, 90, 10, 90)]
        for optimize, expected in ((False, [1, 2, 3, 4]), (True, [2, 4, 1, 3])):
            called = []
            def evaluate(pair):
                called.append(pair[0])
                return pair[0], pair[1], "failed" if pair[0] == 4 else "ok"
            result = review._dispatch_review(Pool(), evaluate, blocks, longest_first=optimize)
            self.assertEqual(called, expected)
            self.assertEqual([row[1] for row in result], blocks)
            self.assertEqual(result[-1][2], "failed")

    def test_subset_reuses_only_identical_complete_double_acceptance(self):
        cache, calls = {}, []
        def vote(messages):
            calls.append(1)
            return json.dumps(dict(decision="fixed", proof="L2 代入可知 1+1=2，结论正确"))
        def unsure(messages):
            calls.append(2)
            return json.dumps(dict(decision="unknown", proof="L2 缺少必要条件，仍然不能确定"))
        def check(before="1+1=1", context="前文", after="1+1=2"):
            return policy.acceptance({"quote":"1+1=1"}, {"lines":[context,after]},2,2,vote,
                                     previous_body=before,verified=cache)
        self.assertTrue(check()["accepted"])
        self.assertTrue(check()["reused"])
        self.assertEqual(len(calls),2)
        for kw in [dict(context="改动"), dict(before="1+1=3"), dict(after="2=1+1")]:
            self.assertFalse(check(**kw).get("reused"))
        self.assertEqual(len(calls),8)
        vote.second_judge=unsure
        for _ in range(2):
            self.assertFalse(check()["accepted"])
        self.assertEqual(len(calls),12)

    def test_recompute_diffusion_power_only_under_stated_assumptions(self):
        lines = ["刚球模型", r"\overline{\lambda}=\frac{1}{\sqrt{2}\,\pi d^2 n}",
                 r"D=\frac{1}{3}\overline{v}\,\overline{\lambda}.", r"D\propto T^{3/2}.",
                 r"其中 \(D\propto T^{3/2}\) 是在定压条件下得到的"]
        item = dict(quote=lines[3], category="formula_error", reason="定压下 n∝1/T，v∝T^{1/2}，指数应改成5/2")
        check = policy.diffusion_power_rebuttal
        self.assertIn("3/2", check(item, lines, 4))
        for old, new in (("刚球", "非理想"), ("定压", "定容"), ("3/2", "5/2"), ("d^2", "d")):
            self.assertFalse(check(item, [s.replace(old,new) for s in lines], 4))
        self.assertFalse(check(dict(item,quote="其他系数"), lines, 4))
        from unittest.mock import patch
        with patch.dict("os.environ", {"L2T_GPU_ECONOMY": "1"}):
            for prefix in ([], [r"\section{新模型}"], [r"现在 d(T)=a\sqrt T"]):
                body = lines[:3] + prefix + lines[3:]
                n = 4 + len(prefix)
                scan = dict(lines=body, section_at=lambda _: dict(line=1))
                # 即使命中条件性验算，仍须进入独立复核，不能直接撤销指控。
                self.assertFalse(policy.contextual_rebuttal(dict(item, tex_line=n), scan))
                if prefix:
                    self.assertFalse(check(item, body, n))
        self.assertFalse(check(item, lines[:4] + [r"\section{定压}"] + lines[4:], 4))

    def test_remote_acceptance_overlaps_calls_preserves_order_and_rejects_dissent(self):
        from threading import Barrier
        from unittest.mock import patch
        ready = Barrier(2, timeout=3)
        def primary(messages):
            ready.wait()
            return '{"decision":"fixed","proof":"原先加法算错，复算 L1 已是 2。"}'
        def secondary(messages):
            ready.wait()
            return '{"decision":"unknown","proof":"L1 上下文未给变量定义，未能确认。"}'
        primary.second_judge = secondary
        primary.is_remote_http = secondary.is_remote_http = True
        with patch.dict("os.environ", {"L2T_GPU_ECONOMY": "1"}):
            result = policy.acceptance({"quote": "1+1=1"}, {"lines": ["1+1=2"]}, 1, 1, primary)
        self.assertFalse(result["accepted"])
        self.assertEqual([v["decision"] for v in result["votes"]], ["fixed", "unknown"])

    def test_missing_condition_needs_two_votes_and_a_real_new_hypothesis(self):
        from unittest.mock import patch
        issue = dict(quote="μ=G/N", category="missing_condition", reason="需限定为单组分")
        previous = "化学势满足 μ=G/N"
        fixed = "对于单组分均匀体系，" + previous
        def check(body, second="fixed", item=issue):
            votes = []
            def judge(messages):
                self.assertIn(previous, messages[1]["content"])
                votes.append(1)
                return json.dumps({"decision": "fixed", "proof": "L1 已明确是单组分均匀体系"})
            def challenge(messages):
                votes.append(2)
                return json.dumps({"decision": second, "proof": "L1 单组分时有 G=μN，不能推广到混合物"})
            judge.second_judge = challenge
            result = policy.acceptance(item, {"lines": [body]}, 1, 1, judge, previous_body=previous)
            return votes, result["accepted"]
        with patch.dict("os.environ", {"L2T_GPU_ECONOMY": "1"}):
            self.assertEqual(check(fixed), ([1, 2], True))
            self.assertEqual(check(fixed, "unknown"), ([1, 2], False))
            self.assertEqual(check(previous), ([], False))
            self.assertEqual(check("由此可得" + previous), ([], False))
            self.assertEqual(check(fixed, item=dict(issue, category="calculation")), ([], False))

    def test_unchanged_quote_is_only_a_locator_for_verified_single_decimal_fix(self):
        from unittest.mock import patch
        issue = dict(quote="第一项为0.25", reason="第二项原文0.36与计数矛盾",
                     conclusion="第二项应为0.35，原文0.36有误")
        original = "第一项为0.25，第二项为0.36，第三项为0.40"
        new = original.replace("0.36", "0.35")
        def check(line, decision="fixed", item=issue):
            votes = []
            def first(messages):
                self.assertIn("改前行", messages[1]["content"])
                votes.append(1)
                return json.dumps({"decision":"fixed","proof":"L1 第二项由精确计数7/20复算确为0.35"})
            def second(messages):
                votes.append(2)
                return json.dumps({"decision":decision,"proof":"L1 归一化给出1-0.25-0.40=0.35"})
            first.second_judge = second
            result = policy.acceptance(item, {"lines":[line]}, 1, 1, first, previous_body=original)
            return votes, result["accepted"]
        with patch.dict("os.environ",{"L2T_GPU_ECONOMY":"1"}):
            self.assertEqual(check(new),([1,2],True))
            self.assertEqual(check(new,"unknown"),([1,2],False))
            for bad in (original, new.replace("0.35","0.33"),new.replace("0.40","0.42"),new+"另有说明"):
                self.assertEqual(check(bad),([],False))
            self.assertEqual(check(new,item=dict(issue,conclusion="复算第二个值")),([],False))
        with patch.dict("os.environ",{"L2T_GPU_ECONOMY":"0"}):
            self.assertEqual(check(new),([],False))


    def test_resume_requires_a_matching_full_success_and_changed_draft(self):
        from unittest.mock import patch
        cfg = dict(id="cfg", workflow="repeat-and-aggregate", runs=2)
        prior = dict(report_version=review.REPORT_VERSION, schema_version=review.SCHEMA_VERSION,
                     notes=dict(sha256="old"), fuse=dict(sha256="evidence"),
                     review=dict(config=cfg,engine=review.PGL.SCHEMA), status="pass", review_status="ok",
                     compile_status="allowed", coverage=dict(scope=dict(kind="full_document"),
                     review=dict(config_id="cfg",status="ok"),blocks=dict(failed=0)),
                     clean_votes=[dict(fingerprint="a",scores=[90,95],value=92.5)])
        resume = review.previous_clean_review
        with patch.dict("os.environ",{"L2T_GPU_ECONOMY":"1"}):
            self.assertIs(prior,resume(prior,cfg,"new","evidence"))
            self.assertIsNone(resume(prior,cfg,"old","evidence"))
            self.assertIsNone(resume(prior,cfg,"new","other"))
            self.assertIsNone(resume(prior,dict(cfg,id="other"),"new","evidence"))
            self.assertIsNone(resume(prior,dict(cfg,force_full_review=True),"new","evidence"))
            for change in (dict(confirmed_errors=[{}]),dict(status="errors"),dict(compile_status="blocked"),
                           dict(coverage={"scope":dict(kind="changed_regions")})):
                self.assertIsNone(resume(dict(prior,**change),cfg,"new","evidence"))
        with patch.dict("os.environ",{"L2T_GPU_ECONOMY":"0"}):
            self.assertIsNone(resume(prior,cfg,"new","evidence"))

    def test_outdated_line_numbers_need_two_located_proofs(self):
        from unittest.mock import patch
        old = {"notes":{"sha256":"old"}, "confirmed_errors":[{"tex_line":321,
               "reason":"旧推理不成立", "quote":"结论甲", "needs_relocation":True}]}
        scan = {"lines":["标题","命题","若 a=b 则 a+1=b+1。"],"body_start":2,
                "section_at":lambda n: {"line":2, "title":"命题"}}
        for proof,decision,valid in [("L3 由等式两边同时加一可得新结论","fixed",True),
                                    ("L321 原文推导改写后可以验证正确","fixed",False),
                                    ("L3 只有结论缺少原先需要的命题","unknown",False)]:
            votes = []
            def first(messages):
                votes.append(1)
                self.assertIn("a+1=b+1", messages[1]["content"])
                return json.dumps({"decision":"fixed","proof":"L3 由等式两边同时加一确实成立"})
            def second(messages):
                votes.append(2)
                return json.dumps({"decision":decision,"proof":proof})
            first.second_judge = second
            report = {"coverage":{"review":{"status":"ok"}},"notes":{"sha256":"new"},
                      "pending":[],"confirmed_errors":[]}
            with patch.dict("os.environ",{"L2T_GPU_ECONOMY":"1"}):
                policy.carry(report, old, scan, first)
            self.assertEqual([1,2],votes)
            self.assertEqual(not report["confirmed_errors"],valid)
            self.assertEqual(report["issue_history"][0]["state"],"resolved" if valid else "confirmed")

    def test_identity_requires_preceding_standard_columns(self):
        row = r"P=(\alpha_1\ \alpha_2\ \cdots\ \alpha_n)=E,"
        facts = [(5,r"\alpha_1=e_1,\alpha_2=e_2,\dots,\alpha_n=e_n,"),
                 (8,r"其中\(e_i\)表示第\(i\)个位置为\(1\)、其余位置为\(0\)的列向量。"),
                 (12,r"记\(E\)为\(n\)阶单位矩阵"),
                 (13,r"A\alpha_1=\alpha_2.")]
        self.assertIn("L5",policy.basis_identity_proof(policy.compact(row),facts))
        for incomplete in (facts[1:],facts[:2],facts+[(19,r"\alpha_1=e_n")],facts+[(15,"E=3I")]):
            self.assertFalse(policy.basis_identity_proof(policy.compact(row),incomplete))
        self.assertFalse(policy.basis_identity_proof(policy.compact(row.replace("1","3")),facts))

    def test_verify_complete_state_weights_and_both_totals(self):
        full = r"""个人票数（降序） & W & n_0 & n_0W \\
\midrule
\(2,0,0\) & 3 & 2 & 6 \\
\(1,1,0\) & 3 & 1 & 3 \\
\midrule
合计（2 种） & 6 & & 9 \\
\bottomrule
\end{tabular}"""
        self.assertIn("ΣW=C(4,2)=6",policy.composition_witness(full))
        for change in (full.replace("2,0,0","1,1,0"), full.replace("3 & 1","4 & 1"),
                       full.replace("& 9","& 8"), full.replace("3 & 2","3 & 1"),
                       full.replace("1,1,0","1,2,0"), full.replace("1,1,0","1,0,1")):
            self.assertEqual(policy.composition_witness(change),"")

    def test_cyclic_basis_defeats_invalid_nilpotent_counterexample(self):
        shared = r"\(n\) 次多项式 \(p(x)\in K[x]\) 及其友矩阵 \(B\)"
        source = shared + r"，\(v,Bv,\dots,B^{n-1}v\) 是 \(K^n\) 的一组基，不存在非零的低次零化多项式。"
        target = shared + r"，记 \(d=\deg t\)，则 \(d=n\)。"
        example = "n=2，B=[[0,-4],[1,4]]，(B-2I)^2=0，故 t(x)=x-2。"
        item = dict(reason="友矩阵有重根时极小多项式次数严格小于 n",counterexample=example)
        facts = [(8,policy.compact(source))]
        def test(entry, text=target, evidence=facts):
            return policy.cyclic_degree_rebuttal(entry,policy.compact(text),evidence)
        self.assertIn('L8',test(item))
        self.assertIn('[[-2,-4],[1,2]]',test(item))
        self.assertFalse(test(item, evidence=[]))
        self.assertFalse(test(item, text=target.replace("友矩阵","矩阵")))
        self.assertFalse(test(item, text=target.replace("d=n","d<n")))
        self.assertFalse(test(dict(item, counterexample=example.replace('1,4','1,5'))))
        self.assertFalse(test(dict(item, counterexample=example.replace('x-2','x-3'))))
        self.assertFalse(test(dict(item, reason=item["reason"]+"，另有零多项式问题")))

    def test_gpu_retries_non_object_findings_instead_of_counting_clean(self):
        from unittest.mock import patch
        calls = []
        def judge(msg):
            calls.append(msg)
            return '{"score":4,"findings":["条件缺失"]}' if len(calls)==1 else '{"score":7,"findings":[]}'
        block = dict(lines=[dict(line=1,text="x>0。")],title="例题")
        with patch.dict(review.os.environ, L2T_GPU_ECONOMY="1"):
            result = review.PGL._run_judge(judge, block, lane="judge-1", user="验证", independent=True)
        self.assertEqual(len(calls),2)
        self.assertEqual(result["score"],7)

    def test_gpu_verdict_asks_for_calculation_first(self):
        from unittest.mock import patch
        with patch.dict(review.os.environ,L2T_GPU_ECONOMY="1"):
            prompts = []
            def judge(msg):
                prompts.append(msg[0]["content"])
                return '{"proof":"L43，直接计算 (A-I)^2=0 且 A-I 非零。","decision":"defend"}'
            res = policy.decision(judge,"复算",{},("defend","error","unknown"))
            self.assertEqual(res['decision'],'defend')
            self.assertLess(prompts[0].index('"proof"'),prompts[0].index('"decision"'))
            sys1 = review.PGL._lane_system(review.PGL.JUDGE_SYSTEM,1,2)
            sys2 = review.PGL._lane_system(review.PGL.JUDGE_SYSTEM,2,2)
            self.assertNotEqual(sys1,sys2)
            for key in ("check","quote","missing_condition","formula_error","source_conflict","proof_gap"):
                self.assertIn(key,sys1)
                self.assertIn(key,sys2)

    def test_batch_independent_calls_use_both_judges(self):
        calls = []

        def primary(messages):
            calls.append("first")
            return '{"score":7,"findings":[]}'

        def secondary(messages):
            calls.append("second")
            return '{"score":7,"findings":[]}'

        primary.second_judge = secondary
        primary.is_remote_http = True
        payload = {"title":"例题","lines":[dict(line=1,text="零乘以任何实数等于零。")]}
        res = review.PGL.review(payload,complete=primary,workflow="repeat-and-aggregate",runs=2)
        self.assertEqual(sorted(calls), ["first","second"])
        self.assertEqual(res["score"]["n_valid"],2)

    def test_focus_retries_invalid_format_without_discarding_clue(self):
        block = dict(lines=[dict(line=1,text="f 是连续函数。")], title="函数", evidence=[])
        clues = [dict(tex_line=1, quote="连续函数", reasons=["是否成立"], checks=[], origins=[], categories=["proof_gap"])]
        def broken(messages):
            return '{"judgements":[]}'
        def other(messages):
            return '{"judgements":[{"id":1,"verdict":"reject","why":"连续性由题面第 1 行明确给出"}]}'
        def fail(messages):
            return "{}"
        broken.second_judge=other
        review_one = review.PGL.focus_review
        self.assertEqual(review_one(broken,block,clues,verify_upheld=False)["status"],"ok")
        from unittest.mock import patch
        with patch.dict(review.os.environ,L2T_GPU_ECONOMY="1"):
            first = {"id":"judge-1", "findings": [{"tex_line":1}]}
            second = {"id":"judge-2", "findings":[]}
            self.assertTrue(review.PGL._opposite_reviewer(broken,[first,second],clues))
            self.assertFalse(review.PGL._opposite_reviewer(broken,[first,second],[{"tex_line":8}]))
            other.second_judge=broken
            self.assertEqual(review_one(other,block,clues,prefer_other=True,verify_upheld=False)["status"],"ok")
        broken.second_judge=fail
        self.assertEqual(review_one(broken,block,clues,verify_upheld=False)["status"],"failed")

    def test_clock_elision_round_trips_verbatim_across_sentences(self):
        from unittest.mock import patch
        text = r"\tsmarkcopy{12:34}{温度固定。}\tsmarkcopy{1:13:04}{由 \(PV=nRT\) 可知}"
        lines = [dict(line=17, text=text)]
        with patch.dict("os.environ", L2T_GPU_ECONOMY="1"):
            view = review.PGL._body_text(dict(lines=lines))
            self.assertEqual(view, r"L17| {温度固定。}{由 \(PV=nRT\) 可知}")
            quote = r"温度固定。}{由 \(PV=nRT\)"
            restored = review.PGL._restore_inline_quote(lines, 17, quote)
            self.assertIn(r"\tsmarkcopy{1:13:04}", restored)
            self.assertIn(restored, text)
            altered = quote.replace("nRT", "2nRT")
            self.assertEqual(review.PGL._restore_inline_quote(lines, 17, altered), altered)
            self.assertEqual(review.PGL._restore_inline_quote(lines, 19, quote), quote)

    def test_inline_quote_only_restores_verified_delimiters(self):
        quote = review.PGL._restore_inline_quote
        lines = [{"line": 8, "text": r"由 \(Ae_1=e_2\)，得 \(x=1\)。"}]
        q = "由 $Ae_1=e_2$，得 $x=1$。"
        self.assertEqual(quote(lines,8,q),lines[0]["text"])
        self.assertEqual(quote(lines,7,q),q)
        for changed in (q.replace("e_2","e_3"), "$$x=1$$", r"\$x=1\$", "$x=1"):
            self.assertEqual(quote(lines,8,changed), changed)

    def test_recover_exact_math_span_only_on_unique_line(self):
        restore = review.PGL._restore_inline_quote
        src = r"取 \(\delta=1/2\) 时，\(x\in(1/2,3/2)\)。"
        lines = [dict(line=3,text=src)]
        q = "取 δ=1/2 时，x∈(1/2,3/2)。"
        self.assertEqual(restore(lines,3,q), src)
        self.assertEqual(restore(lines,2,q), q)
        self.assertEqual(restore([dict(line=3,text=src*2)],3,q),q)
        for bad in [q.replace("(","["),q.replace("δ","-δ"),q.replace("∈","∉"),
                    q.replace("δ",r"\deltax"), q.replace("3/2","2")]:
            self.assertEqual(restore(lines,3,bad),bad)

    def test_restore_unicode_operators_without_changing_inequality(self):
        restore = review.PGL._restore_inline_quote
        source = r"特别地，取 \(m=n\)、\(n=N+1\)，对任意 \(n\ge N+1\) 有"
        lines = [dict(line=8,text=source)]
        plain = "特别地，取 m=n、n=N+1，对任意 n≥N+1 有"
        for q in (plain,plain.replace("n≥N+1", "$n≥N+1$")):
            self.assertEqual(restore(lines,8,q),source)
            for op in (">","≤","≠",r"\geN"):
                bad = q.replace("≥",op)
                self.assertEqual(restore(lines,8,bad),bad)
            self.assertEqual(restore(lines*0,8,q),q)
            self.assertEqual(restore([dict(line=8,text=source*2)],8,q),q)

    def test_vote_reuse_requires_same_inputs(self):
        cfg = dict(workflow="repeat-and-aggregate",runs=2,id="cfg1")
        payload = dict(lines=[dict(line=1,text="公式")],context="L2 假设",evidence=["证据"])
        def fp(p):
            return review.review_fingerprint(p, cfg, None, None)
        key=fp(payload)
        self.assertEqual(key,fp(dict(payload,lines=[dict(line=4,text="公式")],context="L5 假设")))
        def shifted(n, title="条件", formula="L42"):
            return fp(dict(payload,context=f"前接：L{n} 假设\nL{n} [{title}，节起 L{n}] {formula}\n后接：L{n} 结论"))
        self.assertEqual(shifted(7),shifted(12))
        self.assertNotEqual(shifted(7),shifted(12,formula="L43"))
        self.assertNotEqual(shifted(7),shifted(12,title="另一条件"))
        self.assertNotEqual(key,fp(dict(payload,context="L2 另一假设")))
        self.assertNotEqual(key,fp(dict(payload,evidence=[])))
        self.assertNotEqual(key,fp(dict(payload,lines=[dict(line=1,text="新公式")])))
        entry = dict(fingerprint=key, scores=[7,7], value=7)
        report = dict(review_status="ok", report_version=review.REPORT_VERSION,
                      coverage={"review": {"config_id": "cfg1"}}, clean_votes=[entry])
        self.assertIn(key,review.reusable_votes(report,cfg))
        self.assertFalse(review.reusable_votes(dict(report,review_status="partial"),cfg))
        self.assertFalse(review.reusable_votes(report,dict(cfg,id="cfg2")))
        entry["scores"]=[7]
        self.assertFalse(review.reusable_votes(report,cfg))

    def test_only_repeated_formula_extends_patch(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"notes.tex"
            path.write_text("\\section{测试}\n\\begin{theorem}\n2x+3y+4z=20.\n\\end{theorem}\n\n"
                            "\\begin{proof}\n2x+3y+4z=20\nx+1=5\n\\end{proof}",encoding="utf8")
            scan=review.scan_notes(path)
            pair=review.LPATCH._paired_formula
            self.assertEqual(pair(scan,7,7,7,40),(2,9))
            errs = [dict(tex_line=7)]
            cand = review.LPATCH.plan_ranges(scan, errs)["candidates"][0]
            tier, targets = review.LPATCH.extract_patch_targets(scan,cand,errs)
            self.assertEqual(tier, "tier1_locked")
            self.assertEqual((targets[0]["start"],targets[0]["end"]),(2,9))
            self.assertEqual(pair(scan,8,8,8,40),(8,8))
            self.assertEqual(pair(scan,3,3,3,5),(3,3))
