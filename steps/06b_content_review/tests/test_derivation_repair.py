"""局部目标之间的条件、同题联立约束与双路拒绝后的有界重试。"""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import content_review as cr
import local_patch as lp
from tests.test_local_patch import _Workdir,_notes,_err


@patch.dict(os.environ,L2T_GPU_ECONOMY="1",L2T_AUTO_PDF="1")
class DerivationRepair(unittest.TestCase):
    body = r"""\section{参数关系}
\subsection{联立条件}
\[
p_1 x + y = q z,
\]
\[
p_1 x - y = r z.
\]
\subsection{另解}
上述做法可换一种消元顺序。整理得
\[
p_1x=qz-y.
\]
将参数代回可得
\[
z^3+p_1x^2=qx^2.
\]
令 u=z^2，根据所列方程有
\[
u^2+p_1x^2+qz=0.
\]
对应的判别式为
\[
\Delta=p_1^2-4qz.
\]
判别式非负时有解。
\subsection{下一题}
独立条件。
"""
    index = [dict(src="ocr:B003L005",kind="formula",text="$A=p_1 x+y=qz$"),
             dict(src="ocr:B003L006",kind="formula",text="$B=p_1 x-y=rz$")]

    def fixture(self,wd):
        scan = cr.scan_notes(wd.notes)
        row = scan["lines"]
        n = row.index("u^2+p_1x^2+qz=0.")+1
        lo = row.index("上述做法可换一种消元顺序。整理得")+1
        hi = row.index("判别式非负时有解。")+1
        ref = row.index("z^3+p_1x^2=qx^2.")+1
        issue = _err(n,section="参数关系",quote=row[n-1],issue_id="ERR-1",severity="A",
                     reason="换元后含分数幂，不能作为二次方程",source_window=[lo,hi],
                     review_refs=[dict(line=ref,sha256=cr.policy._reference_hash(scan,ref,n))])
        votes = [dict(decision="open",proof=s) for s in ("前式不能求判别式","L999 判别式仍不能用")]
        prior = dict(issue,acceptance=dict(accepted=False,candidate_sha256="a"*64,votes=votes))
        cand, = lp.plan_ranges(scan,[issue])["candidates"]
        return scan,cand,issue,prior

    def test_uneditable_gaps_are_visible_and_immutable(self):
        with _Workdir(_notes(self.body)) as wd:
            scan,cand,issue,_ = self.fixture(wd)
            tier,targets = lp.extract_patch_targets(scan,cand,[issue])
            self.assertEqual(tier,"tier2_math_env")
            prompt = lp.build_tiered_messages(cand,targets,[issue],tier=tier)[1]["content"]
            self.assertIn("令 u=z^2",prompt)
            self.assertIn("z^3+p_1x^2",prompt)
            self.assertNotIn("令 u=z^2",targets[0]["original"])
            copy = dict(target_id="T1",replacement="令 u=z^2，根据所列方程有\n"+targets[0]["original"])
            with self.assertRaisesRegex(lp.PatchError,"只读上下文"):
                lp.validate_targeted_patches(scan,cand,targets,[copy],tier=tier)

    def test_two_original_equations_only_when_same_board_and_continuation(self):
        with _Workdir(_notes(self.body)) as wd:
            scan,_,issue,_ = self.fixture(wd)
            eqs = cr._derivation_sources(scan,issue,self.index)
            self.assertEqual([e["original_line"] for e in eqs],[6,9])
            for change in (dict(src="ocr:B004L006"),dict(text="$B=p_1 x-y=rzz$"),
                           dict(text="$B=p_1 x-y=-rz$"),dict(kind="speech")):
                self.assertFalse(cr._derivation_sources(scan,issue,[self.index[0],dict(self.index[1],**change)]))
        for heading in (r"\section{另解}",r"\subsection{其他习题}"):
            with _Workdir(_notes(self.body.replace(r"\subsection{另解}",heading))) as wd:
                scan,_,issue,_ = self.fixture(wd)
                self.assertFalse(cr._derivation_sources(scan,issue,self.index))

    def test_scoped_retry_preserves_anchors_and_uses_current_lines(self):
        with _Workdir(_notes(self.body)) as wd:
            scan,cand,issue,prior = self.fixture(wd)
            ext = lp.retry_derivation(scan,cand,issue,prior)
            self.assertEqual([ext["start"],ext["end"]],issue["source_window"])
            self.assertNotIn("下一题",ext["quote"])
            tier,targets = lp.extract_patch_targets(scan,ext,[issue])
            self.assertEqual(tier,"tier1_locked")
            self.assertEqual(targets[0]["original"],ext["quote"])
            with self.assertRaisesRegex(lp.PatchError,"未完成审稿"):
                lp.validate_targeted_patches(scan,ext,targets,[dict(target_id="T1",replacement="改动")],
                                             tier=tier,unreviewed_ranges=[(12,12)])
            for vote in ("unknown","fixed"):
                votes = [prior["acceptance"]["votes"][0],dict(decision=vote,proof="判别式")]
                bad = dict(prior,acceptance=dict(prior["acceptance"],votes=votes))
                self.assertFalse(lp.retry_derivation(scan,cand,issue,bad))
            for changed in (dict(review_refs=[]),dict(review_conflict=True),dict(issue_id="ERR-2"),
                            dict(source_window=[12,30]),dict(severity="C"),
                            dict(review_refs=[dict(line=18,sha256="stale")])):
                self.assertFalse(lp.retry_derivation(scan,cand,dict(issue,**changed),prior))

    def test_no_permission_from_old_votes_or_from_blind_area(self):
        for variant in ("normal","stale","unreviewed","first"):
            with self.subTest(variant=variant), _Workdir(_notes(self.body)) as wd:
                scan,cand,issue,prior = self.fixture(wd)
                doc = wd.report([issue],patch=dict(acceptance=[prior]))
                if variant=="stale":
                    doc["notes"]["sha256"] = "b"*64
                if variant=="unreviewed":
                    doc["coverage"]["blocks"]["unreviewed_ranges"] = [[12,12]]
                fn = Mock(return_value="",is_remote_http=True,max_tokens=0)
                before = wd.sha()
                prep = cr.prepare_local_patches(notes_path=wd.notes,report=doc,scan=scan,
                    repair_round_no=1 if variant=="first" else 2,complete=fn)
                self.assertFalse(prep["performed"])
                prompt = fn.call_args_list[0].args[0][1]["content"]
                self.assertEqual("同一推导的关联复算" in prompt,variant=="normal")
                self.assertNotIn("正弦、余弦",prompt)
                self.assertEqual(wd.sha(),before)
