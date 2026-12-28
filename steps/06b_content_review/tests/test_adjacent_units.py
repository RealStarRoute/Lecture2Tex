"""只在同量关系明确时联动修补，否决改稿新引入的换算冲突。"""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import review_policy as policy
import content_review as cr
import local_patch as lp


class OccupationTests(unittest.TestCase):
    def test_cancel_only_identical_population_weights(self):
        a, b = [rf"e^{{-\frac{{\varepsilon_{k}}}{{k_BT}}}}" for k in (1, 2)]
        lines = ["N_1=NA"+a, "N_2=NA"+b, "N_1+N_2=N", f"1=A({a}+{b})",
                 r"\[\overline{\varepsilon}=\frac{N_1\varepsilon_1+N_2\varepsilon_2}{N}",
                 r"=\frac{1}{" + a + "+" + b + "}",
                 r"(\varepsilon_1" + a + r"+\varepsilon_2" + b + r")\]"]
        item = {"category":"formula_error", "reason":"分母漏乘 A"}
        self.assertTrue(policy._normalized_pair_rebuttal(item,lines,6))
        for i in (0,1,3,5,6):
            modified = lines.copy()
            modified[i] = lines[i].replace("e^","2e^",1)
            self.assertFalse(policy._normalized_pair_rebuttal(item,modified,6))

    def test_total_entropy_needs_two_complete_tables_and_fixed_energy(self):
        text = r"""\begin{problem}
两个可区分的粒子，\(E=2\varepsilon\)。
\item 求总熵。
\item 添加一个可区分粒子，熵增大至 \(1.63\) 倍。
\end{problem}
\begin{tabular}{ccccc}
编号 & 0 & \varepsilon & 2\varepsilon & 微观态数目 \\
1 & 1 & 0 & 1 & 2 \\
2 & 0 & 2 & 0 & 1 \\
\end{tabular}
仍为 \(E=2\varepsilon\)。
\begin{tabular}{ccccc}
编号 & 0 & \varepsilon & 2\varepsilon & 微观态数目 \\
1 & 2 & 0 & 1 & 3 \\
2 & 1 & 2 & 0 & 3 \\
\end{tabular}
\frac{\ln 6}{\ln 3}\approx1.63"""
        item = {"quote":text.splitlines()[3], "reason":"熵比有误", "check":"ln"}
        check = lambda t: policy._entropy_ratio_rebuttal(item,t.splitlines(),4)
        self.assertTrue(check(text))
        for changed in (text.replace("总熵","熵"),text.replace("仍为","变为"),
                        text.replace("& 3","& 4"),text.replace("ln 6","ln 7")):
            self.assertFalse(check(changed))

    def test_weight_check_and_guard(self):
        table = r"""\begin{tabular}{ccccc}
编号 & 0 & \epsilon & 2\epsilon & 微观态数目 \\
1 & 2 & 0 & 1 & 3 \\
2 & 1 & 2 & 0 & 3 \\
\end{tabular}"""
        self.assertIn("3+3=6",policy.occupation_evidence("可区分粒子"+table))
        self.assertEqual("",policy.occupation_evidence("可区分粒子"+table.replace("2 & 0 & 3","2 & 1 & 3")))
        self.assertEqual("",policy.occupation_evidence("玻色子"+table))


class AdjacentUnitTests(unittest.TestCase):
    old = r"""\tsmarkcopy{12:15}{计算得}
\[
\omega=\omega_0\left(\frac{R_0}{R}\right)^2\approx 3\,\mathrm{rad/s} .
\]"""
    new = old.replace(" 3", " 18")
    after = r"\tsmarkcopy{12:22}{这一角速度对应的转速约为 \(0.5\,\mathrm{r/s}\)，即约每两秒转一圈。}"

    def check(self, old, new, prefix="", suffix=""):
        first = len(prefix.splitlines())+1
        rows = prefix.splitlines()+new.splitlines()+suffix.splitlines()
        scan = dict(lines=rows, body_start=1, section_at=lambda _: dict(line=1, title="换算"))
        vote = json.dumps({"decision": "fixed", "proof": "L3 主式数字已修改，后一行不在验收范围。"})
        a = Mock(return_value=vote)
        b = a.second_judge = Mock(return_value=vote)
        result = policy.acceptance({"quote": "原结果", "category":"formula_error"}, scan,
                                   first, first+len(new.splitlines())-1, a, previous_body=old)
        for judge in (a,b):
            self.assertEqual(judge.call_count, int(result["accepted"]), result)
        return result

    def test_last_display_and_the_following_conversion(self):
        check = self.check(self.old,self.new,suffix=self.after)
        self.assertFalse(check["accepted"])
        self.assertIn("r/s",check["reason"])
        self.assertIn("换算",check["reason"])
        self.assertFalse(self.check(self.old.splitlines()[2], self.new.splitlines()[2],
                                    prefix=r"\[",suffix="\\]\n"+self.after)["accepted"])
        self.assertFalse(self.check(self.old+"\n"+self.after, self.new+"\n"+self.after)["accepted"])

    def test_conversion_and_the_attached_period_are_separate_claims(self):
        old = self.old+"\n"+self.after
        stale = self.new+"\n"+self.after.replace("0.5","2.9")
        self.assertFalse(self.check(old,stale)["accepted"])
        fixed = stale.replace("两秒","0.35秒")
        self.assertTrue(self.check(old,fixed)["accepted"])
        self.assertTrue(self.check(self.new+"\n"+self.after, fixed)["accepted"])
        self.assertTrue(self.check(old, fixed.replace("2.9","3"))["accepted"])

    def test_do_not_link_questions_other_objects_or_numerical_ranges(self):
        for change in ("另一个转子的转速约为", "改用减速器后对应的转速约为", "这一角速度对应的转速不为",
                       "课件原列转速为", "作为反例，换算为", "初始转速为", "是否对应"):
            after = self.after.replace("这一角速度对应的转速约为", change)
            self.assertTrue(self.check(self.old,self.new,suffix=after)["accepted"],change)
        for after in (r"\section{另题}"+"\n"+self.after, "对第二个物体，\n"+self.after,
                      self.after.replace("0.5", "0.5～1.5"),self.after.replace("0.5","-0.5"),
                      self.after.replace("0.5","0.5或0.6"),self.after.replace("r/s","m/s"),
                      self.after.replace("0.5","0.5\\pi")):
            self.assertTrue(self.check(self.old,self.new,suffix=after)["accepted"],after)
        self.assertTrue(self.check(self.old,self.new.replace(r"\omega=",r"\omega_1="),suffix=self.after)["accepted"])

    def test_cross_course_and_rounding(self):
        for unit, a, b, other, c in (("m/s","10","20","km/h","36"), ("km","1.2","2.4","m","1200"),
                                     ("min","0.5","5","s","30"), ("r/min","60","120","rad/s","6.28")):
            old = "\\[\nv="+a+r"\,\mathrm{"+unit+"}\n\\]"
            link = "即约为 \\("+c+"\\,\\mathrm{"+other+"}\\)。"
            self.assertFalse(self.check(old,old.replace("="+a,"="+b),suffix=link)["accepted"])
        # 整数末尾的零可能仅表示量级，不能按小数点后的高精度对待。
        text = "\\[\nv=30\\,\\mathrm{m/s}\n\\]"
        self.assertTrue(self.check(text,text.replace("30","29"),suffix=r"换算为 \(100\,\mathrm{km/h}\)。")["accepted"])

    def test_unchanged_conflict_duplicate_objects_and_reversing_a_bad_conversion(self):
        # 已有指控仍须两人验收，不把每个旧错误都归咎于当次改动。
        self.assertTrue(self.check(self.new, self.new.replace("18","19"), suffix=self.after)["accepted"])
        self.assertTrue(self.check(self.new,self.old,suffix=self.after)["accepted"])
        pair = self.old+"\n"+self.after
        self.assertTrue(self.check(pair+"\n"+pair, pair+"\n"+self.new+"\n"+self.after)["accepted"])
        self.assertFalse(self.check(self.after, self.after.replace("0.5","4.5"), prefix=self.old)["accepted"])
        self.assertTrue(self.check(self.old,self.new,suffix=self.after.replace("r/s","Hz"))["accepted"])

    def test_only_disjoint_rounding_intervals_are_rejected(self):
        after = r"即 \(1.0\,\mathrm{m/s}\)。"
        origin = r"\[v=3.60\,\mathrm{km/h}\]"
        self.assertTrue(self.check(origin,origin.replace("3.60","3.75"),suffix=after)["accepted"])
        self.assertFalse(self.check(origin,origin.replace("3.60","4.20"),suffix=after)["accepted"])


class LinkedPatchTests(unittest.TestCase):
    old = AdjacentUnitTests.old
    after = AdjacentUnitTests.after
    err = dict(tex_line=5, category="formula_error", quote=r"\approx 3\,\mathrm{rad/s}")

    @staticmethod
    def scan(text):
        with patch.object(Path, "read_text", return_value=text):
            return cr.scan_notes(Path("notes.tex"))

    def setup_pair(self, *, gap="", note=None, old=None, errors=None, **kwargs):
        text = "\n".join([r"\begin{document}", r"\section{第一节}", old or self.old,
                          gap + (note or self.after), "", r"\section{第二节}", "另题", r"\end{document}"])
        scan = self.scan(text)
        errors = errors or [self.err]
        cand, = lp.plan_ranges(scan,errors,**kwargs)["candidates"]
        tier, targets = lp.extract_patch_targets(scan,cand,errors)
        return text,scan,cand,tier,targets

    @staticmethod
    def fix(original):
        return original.replace(" 3"," 18").replace("0.5","2.9").replace("两秒","0.35秒")

    def test_shared_target_approval_and_re_review_include_linked_sentence(self):
        text,scan,cand,tier,targets = self.setup_pair()
        self.assertEqual(cand["conversions"],[(4,7)])
        target, = targets
        self.assertEqual((tier,target["start"],target["end"]),("tier1_locked",4,7))
        for msg in (lp.build_messages(cand,[self.err]),
                    lp.build_tiered_messages(cand,targets,[self.err],tier=tier)):
            self.assertIn("联动换算",msg[1]["content"])
        new = self.fix(target["original"])
        patches = lp.validate_targeted_patches(scan,cand,targets,
                        [dict(target_id="T1",replacement=new)],tier=tier)
        direct = lp.validate(scan,cand,dict(start_line=4,end_line=7,quote=target["original"],replacement=new))
        self.assertEqual(patches[0]["replacement"],direct["replacement"])
        raw = lp.apply_patches(text.encode(),text,patches)
        self.assertEqual(lp.outside_unchanged(text.encode(),raw,patches),[])
        updated = self.scan(raw.decode())
        shifted = lp.shifted_ranges(patches)
        region, = lp.re_review_regions(updated,shifted,context=0)
        self.assertEqual((region["start"],region["end"]),(4,7))
        self.assertLess(lp.re_review_regions(updated,shifted)[0]["end"],9)
        vote = json.dumps(dict(decision="fixed",proof="L5 为 18 rad/s，L7 换算为 2.9 r/s，周期约 0.35 秒。"))
        a = Mock(return_value=vote)
        b = a.second_judge = Mock(return_value=vote)
        answer = policy.acceptance(self.err,updated,region["start"],region["end"],a,
                                   previous_body=target["original"])
        self.assertTrue(answer["accepted"],answer)
        for judge in (a,b):
            payload = json.JSONDecoder().raw_decode(judge.call_args.args[0][1]["content"])[0]
            self.assertEqual(payload["验收行范围"],[4,7])
            self.assertTrue(any(row.startswith("L7 ") and "0.35秒" in row for row in payload["正文"]))

    def test_cannot_cut_drop_reorder_or_overwrite_an_unreviewed_sentence(self):
        _,scan,cand,tier,targets = self.setup_pair()
        original = targets[0]["original"]
        fixed = self.fix(original)
        with self.assertRaises(lp.PatchError):
            display = original.rsplit("\n",1)[0]
            lp.validate(scan,cand,dict(start_line=4,end_line=6,quote=display,replacement=self.fix(display)))
        for bad in (original.replace(" 3"," 18"),fixed.replace("0.35秒","两秒"),
                    fixed.replace("，即约每0.35秒转一圈",""),fixed.replace("12:22","12:23"),
                    fixed.replace("这一角速度","另一角速度"),fixed.rsplit("\n",1)[0]):
            with self.assertRaises(lp.PatchError):
                lp.validate_targeted_patches(scan,cand,targets,[dict(target_id="T1",replacement=bad)],tier=tier)
            with self.assertRaises(lp.PatchError):
                lp.validate(scan,cand,dict(start_line=4,end_line=7,quote=original,replacement=bad))
        with self.assertRaisesRegex(lp.PatchError,"未完成审稿"):
            lp.validate_targeted_patches(scan,cand,targets,[dict(target_id="T1",replacement=fixed)],
                                         tier=tier,unreviewed_ranges=[(7,7)])

    def test_new_section_example_or_other_quantity_keeps_old_targets(self):
        for gap in ("\\section{下节}\n","\\subsection{下题}\n","\\paragraph{另题}\n",
                    "\\begin{example}\n","% 注释\n","\n\n","另一物体\n"):
            _,_,cand,_,targets = self.setup_pair(gap=gap)
            self.assertNotIn("conversions",cand,gap)
            self.assertEqual(targets[0]["end"],6)
        for args in (dict(max_lines=3), dict(note=self.after.replace("这一角速度","起始角速度")),
                     dict(note=self.after.replace("0.5","4.5")),dict(note=self.after.replace("r/s","m/s")),
                     dict(errors=[dict(self.err,quote=r"\omega_0")]),
                     dict(errors=[dict(self.err,category="missing_condition")])):
            _,_,cand,_,targets = self.setup_pair(**args)
            self.assertNotIn("conversions",cand,args)
            self.assertEqual(targets[0]["end"],6)

    def test_blank_line_and_two_issues_have_one_joint_target(self):
        errors = [self.err,dict(self.err,tex_line=8,quote="0.5")]
        _,_,cand,_,targets = self.setup_pair(gap="\n",errors=errors)
        self.assertEqual(cand["conversions"],[(4,8)])
        target, = targets
        self.assertEqual((target["start"],target["end"],target["errors"]),(4,8,[0,1]))

    def test_linear_speed_is_also_eligible(self):
        source = "解得\n\\[\nv=10\\,\\mathrm{m/s}\n\\]"
        _,scan,cand,tier,targets = self.setup_pair(old=source,note=r"即 \(36\,\mathrm{km/h}\)。",
                                                   errors=[dict(self.err,quote=r"10\,\mathrm{m/s}")])
        self.assertEqual(cand["conversions"],[(4,7)])
        new = targets[0]["original"].replace("10","20").replace("36","72")
        self.assertTrue(lp.validate_targeted_patches(scan,cand,targets,[dict(target_id="T1",replacement=new)],tier=tier))
