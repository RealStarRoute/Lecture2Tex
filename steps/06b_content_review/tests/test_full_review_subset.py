"""末轮拆分须在原稿坐标重建，所有检查都针对将要提交的稿件。"""
import hashlib
import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as cr
from tests.test_local_patch import _Workdir, _cli_cfg, _err, _notes


@patch.dict(os.environ, L2T_AUTO_PDF="1", L2T_GPU_ECONOMY="1", CONTENT_REVIEW_PARALLEL="0")
class FullReviewSubset(unittest.TestCase):
    body = (r"\section{数列}" + "\n一处 q=1=2。\n另有推论。\n算得 a=3。\n"
            + r"\section{矩阵}" + "\n又有 p=2=3。\n" + "继续讨论矩阵。\n"*32
            + r"\section{几何}" + "\n另设一圆。\n算得 b=5。\n")

    def simulate(self, wd, mode=""):
        raw = wd.notes.read_bytes()
        src = raw.decode("utf-8")
        cfg = dict(_cli_cfg("http://127.0.0.1:1/v1","one"), workflow="repeat-and-aggregate",
                   runs=2, second_judge="two")
        errors = [_err(6, quote="a=3", section="数列"), _err(43, quote="b=5", section="几何")]
        edits = [dict(start=n, end=n, quote=src.splitlines()[n-1], errors=[i], replacement=s)
                 for i,(n,s) in enumerate(((6,"分步求和。\n代入。\n算得 a=4。"),(43,"取半径。\n算得 b=6。")))]
        if mode=="already_independent":
            edits[0]["replacement"]="a=4."
            edits[1]["replacement"]="算得 b=6。"
        if mode == "group":
            for edit in edits:
                edit["tx_group"] = "pair"
        if mode == "definition":
            errors[1]["defense"] = {"proof":"由 L6 定义决定后式。"}
        if mode == "heading":
            edits[1]["replacement"] += "\n" + r"\subsection{偷换小节}"
        staged = wd.path/"notes.patch.tex"
        new = cr.LPATCH.apply_patches(raw,src,edits)
        if mode == "outside":
            new = new.replace(b"q=", b"z=")
        staged.write_bytes(new)
        prep = dict(performed=True, staged=str(staged), before_raw=raw, before_text=src,
                    before_sha256=wd.sha(), after_sha256=hashlib.sha256(new).hexdigest(),
                    applied=edits, refused=[], reason="暂存", regions=cr.LPATCH.shifted_ranges(edits))
        if mode == "drift":
            prep["regions"][-1]["start"] -= 1
        doc = wd.report(errors, review_status="ok", compile_status="blocked")
        doc["review"]["config"] = cfg
        cr.policy.track(doc,{})
        out = wd.path/cr.REPORT_NAME
        cr._write_report(doc,out,markdown=False)
        checks, passes = [], []
        def accept(issue,scan,start,end,*args,**kwargs):
            checks.append((start,end))
            ok = not (mode == "veto" and start == 43)
            return dict(accepted=ok, reason="双验", votes=[dict(decision="fixed",proof=s) for s in ("复算","验算")])
        def review(payload, **kwargs):
            if payload["title"] == "数列":
                passes.append(payload["title"])
            second = len(passes) >= 2
            findings = []
            for row in payload["lines"]:
                quote = next((s for s in ("q=1=2","p=2=3") if s in row["text"]), None)
                if mode.startswith("introduced"):
                    quote = "a=4" if "a=4" in row["text"] else None
                    if mode=="introduced_mixed" and "p=2=3" in row["text"]:
                        quote = "p=2=3"
                    if mode=="introduced_fresh" and second and "b=6" in row["text"]:
                        quote = "b=6"
                if mode=="silent" and second:
                    quote = None
                if mode=="new" and second and "b=6" in row["text"]:
                    quote = row["text"]
                if quote:
                    findings.append(dict(tex_line=row["line"],quote=quote,category="formula_error",
                          reason="数值矛盾", check="L46 与本行协同，1≠2" if mode in ("linked","introduced_link") else "1≠2",rule="calculation"))
            return dict(status="ok",consensus=findings,pending=[],failures=[],
                        score=dict(value=7,per_run=[7,7],n_valid=1 if mode==("single2" if second else "single")
                                   or (second and mode=="introduced_single") else 2,n_failed=0))
        args = cr._parser().parse_args([str(wd.path)])
        write = cr._write_report
        with patch.object(cr,"_make_complete",return_value=(object(),"")),\
             patch.object(cr,"prepare_local_patches", return_value=prep),\
             patch.object(cr.policy,"acceptance",accept), patch.object(cr.PGL,"review",review),\
             patch.object(cr,"_write_report",lambda d,p:write(d,p,markdown=False)),redirect_stdout(io.StringIO()):
            rc = cr._patch_main(args,repair_round_no=3,notes_path=wd.notes,out_path=out,cfg=cfg,
                 notes_sha=wd.sha(),fuse_path=wd.path/"fuse.json",fuse_found=False,fuse_sha="")
        self.assertIn(rc,(1,6))
        return cr._load_report(out),checks

    def test_recheck_rebuilt_draft_at_exact_new_coordinates(self):
        with _Workdir(_notes(self.body)) as wd:
            doc,checks = self.simulate(wd)
            self.assertEqual(checks,[(6,8),(45,46),(43,44)])
            self.assertEqual(wd.notes.read_text("utf-8"),_notes(self.body).replace("算得 b=5。","取半径。\n算得 b=6。"))
            self.assertEqual((doc["status"],doc["repair_status"]),("errors","repaired_partial"))
            self.assertEqual(doc["patch"]["retained_findings"],[4,8])
            self.assertEqual([x["tex_line"] for x in doc["confirmed_errors"]],[6,4,8])
            self.assertEqual([x["tex_line"] for x in doc["candidate_reviews"][0]["findings"]],[4,10])
            self.assertEqual(doc["notes"]["sha256"],wd.sha())

    def test_no_silent_loss_of_unrepeated_diagnosis(self):
        with _Workdir(_notes(self.body)) as wd:
            doc,_ = self.simulate(wd,"silent")
            self.assertTrue(doc["patch"]["partial_commit"])
            self.assertEqual([x["tex_line"] for x in doc["confirmed_errors"]],[6])
            self.assertEqual(sorted(x["tex_line"] for x in doc["pending"]),[4,8])
            self.assertTrue(all(not x["confirmed"] for x in doc["pending"]))
            old = next(x for x in doc["pending"] if x["tex_line"] == 8)
            self.assertEqual(old["candidate_tex_line"],10)
            self.assertEqual(old["candidate_sha256"],doc["candidate_reviews"][0]["sha256"])
            self.assertNotIn("block",old)

    def test_rejected_new_sentence_stays_in_candidate_only(self):
        for mode in ("introduced","introduced_mixed"):
            with self.subTest(mode=mode), _Workdir(_notes(self.body)) as wd:
                doc,checks = self.simulate(wd,mode)
                self.assertEqual(checks,[(6,8),(45,46),(43,44)])
                self.assertEqual(wd.notes.read_text("utf-8"),_notes(self.body).replace("算得 b=5。","取半径。\n算得 b=6。"))
                self.assertEqual(doc["compile_status"],"blocked")
                self.assertEqual([x["tex_line"] for x in doc["confirmed_errors"]],
                                 [6,8] if mode=="introduced_mixed" else [6])
                self.assertEqual(doc["candidate_reviews"][0]["findings"][0]["quote"],"a=4")
                self.assertFalse(any(x["quote"]=="a=4" for x in doc["pending"]))

    def test_no_second_full_pass_if_both_fixes_are_independent(self):
        body = (r"\section{数列}" + "\n即得\n\\[\na=3.\n\\]\n"
                + r"\section{矩阵}" + "\n" + "继续讨论矩阵。\n"*16
                + "另有 p=2=3。\n" + "继续讨论矩阵。\n"*15
                + r"\section{几何}" + "\n另设一圆。\n算得 b=5。\n")
        with _Workdir(_notes(body)) as wd:
            doc,checks = self.simulate(wd,"already_independent")
            self.assertEqual(checks,[(6,6),(43,43)])
            self.assertTrue(doc["patch"]["partial_commit"])
            self.assertEqual(doc["patch"]["retained_findings"],[25])
            self.assertEqual(wd.notes.read_text("utf-8"),_notes(body).replace("a=3","a=4").replace("b=5","b=6"))
            self.assertEqual(doc["compile_status"],"blocked")

    def test_introduced_sentence_cannot_hide_dependencies_or_incomplete_recheck(self):
        for mode in ("introduced_link","introduced_fresh","introduced_single"):
            with self.subTest(mode=mode), _Workdir(_notes(self.body)) as wd:
                before = wd.sha()
                doc,checks = self.simulate(wd,mode)
                self.assertFalse(doc["patch"]["committed"])
                self.assertEqual(wd.sha(),before)
                self.assertEqual(len(checks),2 if mode=="introduced_link" else 3)

    def test_no_commit_if_not_isolated_or_reverified(self):
        for mode in ("group","definition","linked","heading","outside","drift","single","single2","new","veto"):
            with self.subTest(mode=mode), _Workdir(_notes(self.body)) as wd:
                before = wd.sha()
                doc,checks = self.simulate(wd,mode)
                self.assertFalse(doc["patch"]["committed"])
                self.assertEqual(wd.sha(),before)
                self.assertEqual(len(checks),3 if mode in ("veto","new","single2") else 2)
