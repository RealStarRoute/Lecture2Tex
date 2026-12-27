"""同一向量的取模候选，以及末轮全文复核中的独立原稿问题。"""
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as cr
import review_policy as policy
from tests.test_local_patch import _Workdir, _cli_cfg, _err, _notes


@patch.dict(os.environ, L2T_AUTO_PDF="1", L2T_GPU_ECONOMY="1", CONTENT_REVIEW_PARALLEL="0")
class IndependentRepairs(unittest.TestCase):
    body = r"""\section{力的合成}
\[
\vec F=\vec a+2\vec b.
\]
\tsmarkcopy{2:20}{取大小即得}
\[
F=a+2b.
\]
\section{另一章}
一般有 q=1=2。
"""

    def fixture(self, wd):
        scan = cr.scan_notes(wd.notes)
        err = _err(9, quote="F=a+2b.", reason="矢量和的模不等于两模的和，方向相反时错误",
                   source_window=[3,10], defense=dict(proof="L5 已给出叠加公式"),section="力的合成")
        err["review_refs"] = policy.review_refs(err,scan)
        return scan,err

    def test_verified_vector_expression_is_a_proposal_only(self):
        with _Workdir(_notes(self.body)) as wd:
            scan,err = self.fixture(wd)
            before = wd.sha()
            client = Mock(side_effect=AssertionError("不应调用写稿端"))
            prep = cr.prepare_local_patches(notes_path=wd.notes,report=wd.report([err]),
                                           scan=scan,complete=client,repair_round_no=1)
            edit, = prep["applied"]
            self.assertEqual(wd.sha(),before)
            self.assertEqual(edit["proposal"],"vector_norm")
            self.assertEqual(edit["replacement"],"\\[\nF=\\left|\\vec a+2\\vec b\\right|.\n\\]")
            judge = Mock(return_value=json.dumps(dict(decision="fixed",proof="L9 取整体的模，反向时相消。")))
            judge.second_judge = Mock(return_value=json.dumps(dict(decision="open",proof="L9 与边界条件矛盾，待核实。")))
            verdict = policy.acceptance(err,cr.scan_notes(prep["staged"]),8,10,judge,previous_body=edit["quote"])
            self.assertFalse(verdict["accepted"])
            self.assertEqual([judge.call_count,judge.second_judge.call_count],[1,1])
            self.assertEqual(wd.sha(),before)

    def test_no_vector_copy_from_another_claim_or_unreviewed_text(self):
        with _Workdir(_notes(self.body)) as wd:
            scan,err = self.fixture(wd)
            self.assertTrue(policy.vector_norm_candidate(scan,err))
            for change in (dict(review_refs=[]),dict(category="proof_gap"),dict(confirmed=False),
                           dict(reason="指数计算错"),dict(quote="F=a+2b")):
                self.assertFalse(policy.vector_norm_candidate(scan,dict(err,**change)))
            for src,rep in ((r"\vec F",r"\vec G"),(r"\vec b","b"),("取大小即得","同向时可得"),
                            ("取大小即得",r"\subsection{另一题}"),(r"\vec b",r"\vec b\quad t>0")):
                with _Workdir(_notes(self.body.replace(src,rep))) as other:
                    changed,x = self.fixture(other)
                    self.assertFalse(policy.vector_norm_candidate(changed,x))
            with _Workdir(_notes(self.body.replace("2\\vec b","3\\vec b"))) as changed:
                self.assertFalse(policy.vector_norm_candidate(cr.scan_notes(changed.notes),err))
            doc = wd.report([err])
            doc["coverage"]["blocks"]["unreviewed_ranges"] = [[5,5]]
            prepared = cr.prepare_local_patches(notes_path=wd.notes,report=doc,scan=scan,
                complete=lambda _: '{"start_line":0,"end_line":0,"why":"无修改"}',repair_round_no=1)
            self.assertFalse(prepared["performed"])

    def test_putting_bars_around_the_old_sum_or_inventing_an_example_is_not_a_fix(self):
        with _Workdir(_notes(self.body)) as wd:
            scan,err = self.fixture(wd)
            judge = Mock(side_effect=AssertionError("不应交给模型开绿灯"))
            old = "\n".join(scan["lines"][6:10])
            for bad in (old.replace("a+2b",r"\bigl|\,a+2b\,\bigr|").replace("取大小","方向相同，取大小"),
                        old.replace("a+2b",r"\left|a+2b\right|"),
                        old.replace("a+2b","a-2b").replace("取大小","例如两方向相反。取大小")):
                staged = dict(scan,lines=scan["lines"][:6]+bad.splitlines()+scan["lines"][10:])
                self.assertFalse(policy.acceptance(err,staged,7,10,judge,previous_body=old)["accepted"])
            judge.assert_not_called()

    def run_wide(self, wd, *, kind="independent", vote="fixed"):
        scan,err = self.fixture(wd)
        cfg = dict(_cli_cfg("http://127.0.0.1:1/v1","primary"), workflow="repeat-and-aggregate",
                   runs=2,second_judge="secondary")
        doc = wd.report([err],review_status="ok",compile_status="blocked")
        doc["review"]["config"] = cfg
        policy.track(doc,{})
        out = wd.path/cr.REPORT_NAME
        cr._write_report(doc,out,markdown=False)
        def complete(messages):
            if "独立验收员" in messages[0]["content"]:
                return json.dumps(dict(decision="fixed",proof="L9 两边按整体取模，方向不再受限。"))
            target = "\n".join(scan["lines"][3:10]).replace("F=a+2b.",r"F=\left|\vec a+2\vec b\right|.")
            if kind=="declaration":
                target = target.replace("取大小即得","定义新量，取大小即得")
            return "<<<TEX\n"+target+"\n>>>END"
        complete.second_judge = lambda _: json.dumps(dict(decision=vote,proof="L9 代入 a=1,b=0 得 F=1。"))
        def review(payload, **kwargs):
            findings = []
            for row in payload["lines"]:
                if "q=1=2" in row["text"]:
                    findings.append(dict(tex_line=row["line"],quote="q=1=2",category="formula_error",
                             reason="数字不等",check="1≠2" if kind!="depends" else "L9 与本行协同，1≠2",rule="calculation"))
                if kind=="related" and "F=" in row["text"]:
                    findings.append(dict(tex_line=row["line"],quote=row["text"],category="formula_error",
                                    reason="仍与新式矛盾",check="1≠2",rule="calculation"))
            return dict(status="ok",consensus=findings,pending=[],failures=[],
                        score=dict(value=7,per_run=[7,7],n_valid=1 if kind=="single" else 2,n_failed=0))
        args = cr._parser().parse_args([str(wd.path)])
        write = cr._write_report
        with patch.object(cr,"_make_complete",return_value=(complete,"")),patch.object(cr.PGL,"review",review),\
             patch.object(cr,"_write_report",lambda d,p:write(d,p,markdown=False)),redirect_stdout(io.StringIO()):
            rc = cr._patch_main(args,repair_round_no=3,notes_path=wd.notes,out_path=out,cfg=cfg,
                 notes_sha=wd.sha(),fuse_path=wd.path/"fuse.json",fuse_found=False,fuse_sha="")
        return rc,cr._load_report(out)

    def test_unrelated_old_error_stays_confirmed_after_full_review(self):
        with _Workdir(_notes(self.body)) as wd:
            before = wd.sha()
            rc,report = self.run_wide(wd)
            self.assertTrue(report["patch"]["partial_commit"],report["patch"])
            self.assertNotEqual(before,wd.sha())
            self.assertEqual(rc,1)
            self.assertEqual((report["status"],report["compile_status"]),("errors","blocked"))
            self.assertEqual(report["patch"]["retained_findings"],[12])
            self.assertEqual([x["quote"] for x in report["confirmed_errors"]],["q=1=2"])
            self.assertEqual([x["state"] for x in report["issue_history"]],["resolved","confirmed"])

    def test_related_or_uncertain_edits_still_block_commit(self):
        for mode in ("related","depends","single","rejected","declaration","symbol"):
            body = self.body.replace("一般有","由 F 可知") if mode=="symbol" else self.body
            with self.subTest(mode=mode), _Workdir(_notes(body)) as wd:
                before = wd.sha()
                rc,doc = self.run_wide(wd,kind=mode,vote="open" if mode=="rejected" else "fixed")
                self.assertNotEqual(rc,0)
                self.assertEqual(wd.sha(),before)
                self.assertFalse(doc["patch"]["committed"])
