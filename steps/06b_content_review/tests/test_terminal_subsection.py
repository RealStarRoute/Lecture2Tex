"""末章内不同题的整节修订，严格复验、保留分歧、不可仅按距离拆分。"""
import hashlib
import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import content_review as cr
from tests.test_local_patch import _Workdir,_cli_cfg,_err,_notes


@patch.dict(os.environ,L2T_AUTO_PDF="1",L2T_GPU_ECONOMY="1",CONTENT_REVIEW_PARALLEL="0")
class TerminalSubsection(unittest.TestCase):
    body = (r"\section{数列}" + "\n" + r"\subsection{求和}" + "\n设整数序列。\n算得 a=3。\n"
            + r"\section{几何}" + "\n" + r"\subsection{面积}" + "\n于是 p=2=3。\n"
            + "讨论面积的定义和单位。\n"*32 + r"\subsection{体积}" + "\n"
            + "考虑长方体的边长。\n"*24 + "计算可得 b=5。\n")

    def run_case(self,mode="ok"):
        with _Workdir(_notes(self.body)) as wd:
            src = wd.notes.read_bytes()
            lines = src.decode().splitlines()
            n = len(lines)-1
            lo = lines.index(r"\subsection{体积}")+2
            cfg = dict(_cli_cfg("http://127.0.0.1:1/v1","left"),workflow="repeat-and-aggregate",
                       runs=2, second_judge="right", block_lines=80 if mode=="shared_block" else 12)
            if mode=="same_judge":
                cfg["second_judge"]="left"
            errors = [_err(6,quote="a=3",section="数列"),_err(n,quote="b=5",section="几何")]
            if mode=="link":
                errors[1]["review_refs"] = [dict(line=9)]
            edits = []
            for i,(start,stop) in enumerate(((5,6),(lo,n))):
                quote = "\n".join(lines[start-1:stop])
                replacement = quote.replace("a=3","a=4").replace("b=5","b=6")
                if mode=="definition" and i==1:
                    replacement = replacement.replace("计算可得","沿用上题定义，计算可得")
                if mode=="indirect" and i==1:
                    replacement = replacement.replace("计算可得",r"由 \eqref{area} 计算可得")
                if mode=="shift" and i==1:
                    replacement += "\n其中单位不变。"
                edits.append(dict(start=start,end=stop,quote=quote,replacement=replacement,
                                  errors=[i],kind="subsection",tier="tier3_wide_rewrite"))
            if mode=="pair":
                for e in edits:
                    e["tx_group"]="both"
            path = wd.path/"notes.patch.tex"
            new = cr.LPATCH.apply_patches(src,src.decode(),edits)
            path.write_bytes(new)
            prep = dict(performed=True,staged=str(path),before_raw=src,before_text=src.decode(),
                        before_sha256=wd.sha(),after_sha256=hashlib.sha256(new).hexdigest(),
                        applied=edits,refused=[],reason="待验收",regions=cr.LPATCH.shifted_ranges(edits))
            doc = wd.report(errors,review_status="ok",compile_status="blocked")
            if mode=="silent":
                doc["pending"]=[_err(9,quote="p=2=3",section="几何",confirmed=False,confidence="medium")]
            doc["review"]["config"]=cfg
            cr.policy.track(doc,{})
            out=wd.path/cr.REPORT_NAME
            cr._write_report(doc,out,markdown=False)
            checked=[]
            def accept(issue,scan,start,end,*args,**kwargs):
                checked.append(start)
                ok=not (mode=="veto" and len(checked)>2)
                return dict(accepted=ok,reason="示例",votes=[dict(decision="fixed",proof=s) for s in ("复算","代回")])
            calls=[]
            run=cr.run_review
            def review(scan,*a,**kw):
                calls.append(scan["lines"])
                result=run(scan,*a,**kw)
                def finding(line,quote,**extras):
                    block=next(b for b in result["per_block"] if b["line_start"]<=line<=b["line_end"])
                    return _err(line,quote=quote,section="几何",severity="A",reason="数值矛盾",check="2≠3",
                                block=dict(line_start=block["line_start"],line_end=block["line_end"]),**extras)
                result["confirmed"]=[finding(9,"p=2=3",source_window=[8,lo] if mode=="overlap" else [8,12])]
                if len(calls)==1 or mode=="late_dispute":
                    issue=finding(n,"b=6",focus_verdict="reject",focus_why="代入正确，原线索错误")
                    issue.update(confirmed=False,severity="E",confidence="low")
                    if mode=="dispute" or (mode=="late_dispute" and len(calls)>1):
                        issue.pop("focus_verdict")
                    result["pending"].append(issue)
                if len(calls)>1:
                    if mode=="silent":
                        result["confirmed"]=[]
                    if mode=="single":
                        result["per_block"][-1]["n_valid"]=1
                    if mode=="fresh":
                        result["confirmed"].append(finding(n,"b=6"))
                return result
            args=cr._parser().parse_args([str(wd.path)])
            write=cr._write_report
            with patch.object(cr,"_make_complete",return_value=(object(),"")),\
                 patch.object(cr,"prepare_local_patches",return_value=prep),\
                 patch.object(cr.policy,"acceptance",accept),patch.object(cr,"run_review",review),\
                 patch.object(cr.PGL,"review",return_value=dict(status="ok",consensus=[],pending=[],failures=[],
                              score=dict(value=7,per_run=[7,7],n_valid=2,n_failed=0))),\
                 patch.object(cr,"_write_report",lambda d,p:write(d,p,markdown=False)),redirect_stdout(io.StringIO()):
                rc=cr._patch_main(args,repair_round_no=3,notes_path=wd.notes,out_path=out,cfg=cfg,
                    notes_sha=wd.sha(),fuse_path=wd.path/"fuse.json",fuse_found=False,fuse_sha="")
            self.assertIn(rc,(1,6))
            return cr._load_report(out),checked,calls,wd.notes.read_bytes().decode()

    def test_only_the_independently_reviewed_subsection_can_commit(self):
        doc,checked,calls,body=self.run_case()
        self.assertEqual(len(checked),3)
        self.assertEqual(len(calls),2)
        self.assertEqual(body,_notes(self.body).replace("b=5","b=6"))
        self.assertTrue(doc["patch"]["partial_commit"])
        self.assertEqual(doc["patch"]["retained_findings"],[9])
        self.assertEqual([x["tex_line"] for x in doc["confirmed_errors"]],[6,9])
        self.assertEqual((doc["status"],doc["repair_status"]),("errors","repaired_partial"))
        self.assertIn("b=6",[x["quote"] for x in doc["pending"]])

    def test_no_cross_scope_unverified_or_unresolved_changes(self):
        for mode in ("shared_block","veto","fresh","single","same_judge","pair","definition","indirect",
                     "dispute","late_dispute","link","overlap","shift"):
            with self.subTest(mode=mode):
                doc,checked,calls,body=self.run_case(mode)
                self.assertEqual(body,_notes(self.body))
                self.assertFalse(doc["patch"]["committed"])
                self.assertEqual(len(checked),3 if mode in ("veto","fresh","single","late_dispute") else 2)

    def test_preexisting_pending_identity_is_not_lost_on_silent_recheck(self):
        doc,_,_,_=self.run_case("silent")
        self.assertEqual([x["tex_line"] for x in doc["confirmed_errors"]],[6])
        self.assertEqual(sorted(x["quote"] for x in doc["pending"]),["b=6","p=2=3"])
