#!/usr/bin/env python3
"""steps/06_dsh_writer 单元测试（全离线、零 API 调用）。"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import os
import shutil
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "steps/06_dsh_writer"))
sys.path.insert(0, str(ROOT / "steps/06_json_to_tex"))
import dsh_writer as DW  # noqa: E402
import figure_render as FR  # noqa: E402
import figure_selection as FS  # noqa: E402


class ConciseTest(unittest.TestCase):
    def test_only_distinct_teaching_diagrams_become_slots(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=pathlib.Path(tmp)
            (d/"pictures").mkdir()
            roles=[{},{"role":"装饰"},{"reference_only":True},{},{}]
            blocks=[]
            pics=[]
            for i,role in enumerate(roles):
                name=f"pictures/fig_{i:04}.png"
                (d/name).write_bytes(b"same" if i<4 else b"new")
                blocks.append(dict(kind="figure",image=name,text="坐标图"))
                pics.append(dict(id=i,image=name,source_image="boards/1.png",refine=role))
            (d/"pictures.json").write_text(json.dumps(dict(pictures=pics)),"utf8")
            (d/"fuse.json").write_text(json.dumps(dict(sections=[dict(blocks=blocks)])),"utf8")
            selected, refs = FS.collect_candidate_figures(d)
            self.assertEqual([f["image"] for f in selected],[pics[0]["image"],pics[4]["image"]])
            self.assertEqual([f["image"] for f in refs],[pics[2]["image"]])

    def test_preserves_proof_and_questions(self):
        s = r"""\begin{document}
\maketitle
\section{条件}
我们可以看到，变量为 \(x_1\)。
\begin{proof}
我们可以看到，变量为 \(x_1\)。
\end{proof}
也就是说，能否约分？
\end{document}"""
        out = DW.concise_lecture(s)
        self.assertIn('% jixue:dense', out)
        self.assertEqual(out.count(r"\tableofcontents"), 1)
        self.assertEqual(out.count("我们可以看到"), 1)
        self.assertEqual(out.split(r"\begin{proof}")[1], s.split(r"\begin{proof}")[1])
        self.assertEqual(DW.concise_lecture(out), out)


class DshWriterConfigAndUtilsTest(unittest.TestCase):
    def test_fixed_default_patch_parameters(self):
        patch_txt = (ROOT / "steps/06_dsh_writer/dsh_patch.yml").read_text(encoding="utf-8")
        for needle in (
            "contextWindow: 131072",
            "maxTokens: 32768",
            "thresholdRatio: 0.80",
            "headroomTokens: 8192",
            "retainRatio: 0.20",
            "compactionRetries: 1",
            "- id: session-title-llm\n  disabled: true",
        ):
            self.assertIn(needle, patch_txt)
        self.assertEqual(DW.DEFAULT_TIMEOUT_S, 1800)

    def test_rewrite_tex_for_lecture_dir(self):
        src = (
            r"\graphicspath{{../source/pictures/}{../source/}}" "\n"
            r"\includegraphics[width=0.8\linewidth]{../source/pictures/fig_01.png}" "\n"
            r"\includegraphics{../source/boards/b01.png}"
        )
        out = DW.rewrite_tex_for_lecture_dir(src)
        self.assertIn(r"\graphicspath{{pictures/}{./}}", out)
        self.assertIn("{pictures/fig_01.png}", out)
        self.assertIn("{boards/b01.png}", out)
        self.assertNotIn("../source/", out)

    def test_extract_session_id_and_reason(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "ev.ndjson"
            p.write_text(
                '{"type":"session","sessionId":"session-abc-123"}\n'
                '{"type":"final","sessionId":"session-abc-123","reason":{"kind":"max-tokens"}}\n',
                encoding="utf-8",
            )
            sid, reason = DW.extract_session_id_and_reason(p)
            self.assertEqual(sid, "session-abc-123")
            self.assertEqual(reason, "max-tokens")

    def test_auto_resume_same_session_on_max_tokens(self):
        with tempfile.TemporaryDirectory() as td:
            lec = pathlib.Path(td) / "lec"
            lec.mkdir()
            (lec / "fuse.json").write_text('{"sections": []}', encoding="utf-8")
            out_tex = lec / "notes.tex"
            calls: list[list[str]] = []

            def fake_run(cmd, stdout=None, stderr=None, cwd=None, env=None, timeout=None, **_kwargs):
                calls.append(cmd)
                dsh_work = pathlib.Path(cwd)
                if len(calls) == 1:
                    stdout.write('{"type":"session","sessionId":"session-resume-99"}\n')
                    stdout.write('{"type":"final","sessionId":"session-resume-99","reason":{"kind":"max-tokens"}}\n')
                    return mock.Mock(returncode=1)
                stdout.write('{"type":"session","sessionId":"session-resume-99"}\n')
                stdout.write('{"type":"final","sessionId":"session-resume-99","reason":{"kind":"completed"}}\n')
                (dsh_work / "output/notes.tex").write_text(
                    r"\documentclass{ctexart}\begin{document}" + "内容" * 150 + r"\includegraphics{../source/pictures/a.png}\end{document}",
                    encoding="utf-8",
                )
                return mock.Mock(returncode=0)

            with mock.patch("shutil.which", side_effect=lambda x: "/usr/bin/dsh" if x == "dsh" else None), \
                 mock.patch.object(DW, "_resolve_api_config", return_value=("https://api.example/v1", "deepseek", "sk-test")), \
                 mock.patch("subprocess.run", side_effect=fake_run), \
                 mock.patch.object(DW, "finalize_dsh_tex", wraps=DW.finalize_dsh_tex) as finalize:
                rc = DW.run_dsh_writer(lec, out_tex, timeout_s=1800, max_resumes=2)
                finalize.assert_called_once()
                raw = (lec / "dsh_work/output/notes.tex").read_text(encoding="utf-8")
                expected, _ = DW.finalize_dsh_tex(raw, lec, lec / "dsh_work", mark_mode="copy")
                self.assertEqual(out_tex.read_text(encoding="utf-8"), expected)

            self.assertEqual(rc, 0)
            self.assertEqual(len(calls), 2)
            self.assertNotIn("--session-id", calls[0])
            self.assertIn("--session-id", calls[1])
            self.assertIn("session-resume-99", calls[1])
            self.assertTrue(out_tex.is_file())
            self.assertIn("{pictures/a.png}", out_tex.read_text(encoding="utf-8"))
            st = json.loads((lec / "dsh_work/session_state.json").read_text(encoding="utf-8"))
            self.assertEqual(st["status"], "completed")
            self.assertEqual(st["session_id"], "session-resume-99")

    def test_apply_node_tls_env_forwards_ca_and_system_ca(self):
        with tempfile.TemporaryDirectory() as td:
            pem = pathlib.Path(td) / "ca.pem"
            pem.write_text("dummy", encoding="utf-8")
            env = {"SSL_CERT_FILE": str(pem)}
            DW._apply_node_tls_env(env)
            self.assertEqual(env["NODE_EXTRA_CA_CERTS"], str(pem))
            self.assertIn("--use-system-ca", env["NODE_OPTIONS"])
            # 幂等不重复追加
            DW._apply_node_tls_env(env)
            self.assertEqual(env["NODE_OPTIONS"].count("--use-system-ca"), 1)

    def test_stalled_tail_requires_ordered_distinct_slides_and_matching_prose(self):
        text = "\\section{计数}\n"+"原句。\n"*11
        for i,time in enumerate(("08:00","11:00")):
            text += rf"\tstamp{{{time}}}{{图 · {time} · figure:fig\_00{i}}}"+"\n"
            text += "\\subsection{推导}\n"+"原句。\n"*4
        marked=text.replace("原句。",r"\tsmarkcopy{01:00}{原句。}")
        speech=[{"start":s,"text":"原句。"} for s in range(0,780,10)]
        def align(txt,seg,clock,mode):
            time=clock(seg["speech"][0]["start"])
            return txt.replace("原句。",rf"\tsmarkcopy{{{time}}}{{原句。}}")
        def recover(source,tagged):
            return DW._recover_stalled_tail(tagged,source,speech,lambda n:f"{n//60:02}:00","copy")
        with mock.patch.object(DW.J2T,"add_sentence_marks",side_effect=align):
            out=recover(text,marked)
            for t,n in (("01:00",11),("08:00",4),("11:00",4)):
                self.assertEqual(out.count(r"\tsmarkcopy{"+t+"}"),n)
            for other in ("08:00","06:00","08:15"):
                old=marked.replace("11:00",other)
                self.assertEqual(recover(text.replace("11:00",other),old),old)
            self.assertEqual(recover(text+"额外内容",marked),marked)
            self.assertEqual(recover(text,out),out)

    def test_inject_linked_timestamps_adds_macros_and_marks(self):
        with tempfile.TemporaryDirectory() as td:
            lec = pathlib.Path(td)
            fuse = {
                "sections": [{
                    "blocks": [
                        {"kind": "speech", "t": 65.0, "text": "我们先回顾第一换元法的基本思想，也就是凑微分法。"},
                        {"kind": "speech", "t": 180.0, "text": "接下来看第二换元法，通过逆代换消除根号。"},
                    ]
                }]
            }
            (lec / "fuse.json").write_text(json.dumps(fuse, ensure_ascii=False), encoding="utf-8")
            tex = (
                "\\documentclass{ctexart}\n\\begin{document}\n"
                "\\section{换元法}\n"
                "我们先回顾第一换元法的基本思想，也就是凑微分法。\n\n"
                "接下来看第二换元法，通过逆代换消除根号。\n"
                "\\end{document}\n"
            )
            marked, cnt = DW.inject_linked_timestamps(tex, lec, mark_mode="copy")
            self.assertIn(r"\tsmarkcopy", marked)
            self.assertGreaterEqual(cnt, 1)
            # 幂等：再次注入不重复翻倍
            marked2, cnt2 = DW.inject_linked_timestamps(marked, lec, mark_mode="copy")
            self.assertEqual(cnt2, cnt)
            self.assertEqual(marked2, marked)

    def test_resolve_api_config_skips_l2t_student_gateway(self):
        with tempfile.TemporaryDirectory() as td:
            fake_root = pathlib.Path(td)
            (fake_root / "client").mkdir()
            (fake_root / "client/config.json").write_text(
                json.dumps({"llm": {
                    "base_url": "https://api.qnaigc.com/v1",
                    "model": "deepseek-v4.1-flash-1017",
                    "api_key": "sk-direct-ok",
                }}),
                encoding="utf-8",
            )
            fake_env = {
                "L2T_GATEWAY_URL": "https://10.129.246.27",
                "DEEPSEEK_BASE_URL": "https://10.129.246.27/api/model/v1",
                "DEEPSEEK_MODEL": "DeepSeek-V4.1-Flash",
                "DEEPSEEK_API_KEY": "gw-token-ignored",
            }
            with mock.patch.object(DW, "ROOT", fake_root), mock.patch.dict("os.environ", fake_env, clear=True):
                url, mdl, key = DW._resolve_api_config("", "")
            self.assertEqual(url, "https://api.qnaigc.com/v1")
            self.assertEqual(mdl, "deepseek-v4.1-flash-1017")
            self.assertEqual(key, "sk-direct-ok")

    def test_real_dsh_patch_dump_config_if_installed(self):
        import shutil
        if not shutil.which("dsh"):
            self.skipTest("dsh not installed")
        with tempfile.TemporaryDirectory() as td:
            lec = pathlib.Path(td) / "lec"
            lec.mkdir()
            (lec / "fuse.json").write_text('{"sections": []}', encoding="utf-8")
            rc = DW.run_dsh_writer(lec, lec / "notes.tex", dry_run=True)
            self.assertEqual(rc, 0)


class DshFigureSelectionAndNoSummaryTest(unittest.TestCase):
    def test_missing_picture_time_uses_proven_ppt_frame_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            page = dict(image="boards/p.png",mode="ppt",t_start=151,t_done=190.7,t_picked=190.7,
                        time_spans=[[151,190.7]])
            pic = dict(id=4,figure_mode="ppt-direct",source_image=r"boards\p.png")
            label = r"\tstamp{02:35}{图 · 02:35 · figure:fig\_0004}"
            speech = r"\tsmarkcopy{02:35}{话语}"
            for pages, photos, expected in [
                    ([page],[pic],"03:10"),
                    ([dict(page,t_start=180,time_spans=[[150,160],[180,190.7]])],[pic],"03:10"),
                    ([page,page],[pic],"02:35"), ([page],[pic,pic],"02:35"),
                    ([dict(page,t_picked=191)],[pic],"02:35"),
                    ([dict(page,mode="classroom")],[pic],"02:35"),
                    ([dict(page,time_spans=[[151,160],[180,190.7]])],[pic],"02:35"),
                    ([dict(page,time_spans=[None])],[pic],"02:35"),
                    ([page],[dict(pic,t_start=153,t_done=170)],"02:35")]:
                (root/"pictures.json").write_text(json.dumps(dict(pictures=photos)),"utf8")
                (root/"boards.json").write_text(json.dumps(dict(boards=pages)),"utf8")
                result = FS.align_captured_frames(root,label+speech)
                self.assertEqual(result,label.replace("02:35",expected)+speech)
                self.assertEqual(FS.align_captured_frames(root,result),result)

    def test_slide_time_requires_matching_source_and_time_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            page = dict(image="boards/b.png", mode="ppt", t_picked=17)
            pic = dict(image="pictures/f.png", source_image=page["image"], t_start=11, t_done=20)
            (root / "pictures.json").write_text(json.dumps(dict(pictures=[pic])), "utf8")
            for changes, expected in [({},17), (dict(mode="classroom"),None),
                                      (dict(t_picked=25),None), (dict(image="other.png"),None)]:
                data = dict(boards=[dict(page, **changes)])
                (root / "boards.json").write_text(json.dumps(data), "utf8")
                self.assertEqual(FS._load_pictures_index(root)["f.png"].get("_slide_time"), expected)

    """覆盖全部 18 项选图复用、版本优选、排版兼容与取消小结自动化测试场景。"""

    def test_question_does_not_prove_the_requested_label_is_on_an_empty_peer(self):
        import cv2
        import numpy as np
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root/"pictures").mkdir()
            name = "pictures/fig_0001.png"
            cap = r"PPT：薄片运动示意图，左图标注速度 $u$，右图标明交点位置。"
            question = "如何确定交点的位置？"
            block = dict(kind="figure", image=name, text=cap, anchor_text=question)
            (root/"fuse.json").write_text(json.dumps({"sections":[{"blocks":[block]}]}))
            page = np.full((310, 770, 3), 238, np.uint8)
            for x in (160, 610):
                cv2.circle(page, (x,155), 110, (5,5,5), 4)
            cv2.arrowedLine(page, (160,155), (230,155), (0,0,0), 3)
            def collect(img):
                cv2.imencode(".png", img)[1].tofile(str(root/name))
                return FS.collect_candidate_figures(root)[0][0]
            cand = collect(page)
            self.assertEqual(cand["caption"], cap.replace("标明交点位置", "给出相同的轮廓"))
            self.assertFalse(FS._panel_check(root, dict(cand, caption=cap, anchor_text="实验说明")))
            sel = root/"selected.json"
            sel.write_text(json.dumps([dict(id="FIG001", selected=True, caption=cap)]))
            prose = r"左图表示速度，右图标出相应的交点位置。可由 $u$ 求出交点。"
            tex = prose+"\n%%FIG1%%\n\n"+prose+"\n"+prose
            out, _ = FS.render_dsh_figures_in_tex(tex,[cand],sel,root)
            self.assertEqual(out.count(prose), 2)
            self.assertIn(r"右图给出相同的轮廓。可由 $u$ 求出交点。", out)
            self.assertEqual(FS._panel_text("右图标注圆心位置。", cand["panel_check"]), "右图标注圆心位置。")
            # 真正的内部标注、外部实点和引线均保留，不能把任何红点都当成光标。
            for x, color in ((622,(20,20,20)), (602,(30,30,235)), (755,(0,0,255))):
                marked = page.copy()
                cv2.circle(marked, (x,120), 6, color, -1)
                self.assertEqual(collect(marked)["caption"], cap)
            cv2.line(page, (610,155), (720,155), (0,0,0), 3)
            self.assertEqual(collect(page)["caption"], cap)

    def test_cached_caption_is_recovered_before_selection_and_rendering(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            raw = "图例" + "、".join(rf"$r_{i}=\frac{{s_{i}}}{{t_{i}}}$" for i in range(7))
            img = "pictures/fig_0001.png"
            cut = "PPT：" + raw[:80]
            pic = dict(image=img, caption=raw[:80], refine={"answer": {"caption": raw}})
            (root/"pictures.json").write_text(json.dumps({"pictures": [pic]}))
            block = dict(kind="figure", image=img, text=cut, src="figure:fig_0001")
            (root/"fuse.json").write_text(json.dumps({"sections":[{"blocks":[block]}]}))
            candidates, _ = FS.collect_candidate_figures(root)
            self.assertEqual(candidates[0]["caption"], "PPT：" + raw)
            self.assertEqual(candidates[0]["fuse_caption"], cut)
            self.assertEqual(FS._restore_caption("PPT：改写后的题名", pic), "PPT：改写后的题名")
            self.assertEqual(FS._restore_caption("板书：" + raw[:40], dict(anchor_text=raw)), "板书：" + raw)
            sel = root/"selected_figures.json"
            for caption in (cut, "另写的开头 $z_1", "简洁图注 $z_1$"):
                sel.write_text(json.dumps([dict(id="FIG001", selected=True, caption=caption)]))
                out, _ = FS.render_dsh_figures_in_tex("%%FIG1%%", candidates, sel, root)
                self.assertNotIn(r"\$", out)
                self.assertIn(caption if caption.startswith("简洁") else r"\frac{s_6}{t_6}", out)

    def _make_sample_lecture(self, root: pathlib.Path) -> pathlib.Path:
        lec = root / "lec"
        (lec / "pictures").mkdir(parents=True)
        (lec / "boards").mkdir(parents=True)
        # 创建占位图片文件（用于存在性回退测试）
        for name in (
            "fig_0001.png",
            "fig_0001_clean.png",
            "fig_0001_vec.pdf",
            "fig_0002.png",
            "fig_0002_clean.png",
            "fig_0003.png",
            "fig_0003_redraw.png",
        ):
            (lec / "pictures" / name).write_bytes(b"PNGDATA")
        (lec / "pictures/fig_0003.tikz").write_text(
            r"\begin{tikzpicture}\draw (0,0) -- (1,1);\end{tikzpicture}",
            encoding="utf-8",
        )
        (lec / "boards/delta_0001.png").write_bytes(b"DELTA")
        (lec / "boards/b00001_s01.png").write_bytes(b"BOARD")

        fuse = {
            "sections": [
                {
                    "title": "凸函数与几何意义",
                    "blocks": [
                        {"kind": "speech", "t": 120.0, "text": "如图 9 所示，严格凸函数的割线斜率单调递增。"},
                        {
                            "kind": "figure",
                            "src": "figure:fig_0001",
                            "image": "pictures/fig_0001.png",
                            "image_clean": "pictures/fig_0001_clean.png",
                            "image_vec": "pictures/fig_0001_vec.pdf",
                            "text": "严格凸函数割线斜率示意",
                            "t": 125.0,
                        },
                        {
                            "kind": "figure",
                            "src": "figure:fig_0002",
                            "image": "pictures/fig_0002.png",
                            "image_clean": "pictures/fig_0002_clean.png",
                            "image_vec": "pictures/fig_0002_missing_vec.pdf",
                            "text": "导数切线示意",
                            "t": 210.0,
                        },
                        {
                            "kind": "figure",
                            "src": "figure:fig_0003",
                            "image": "pictures/fig_0003.png",
                            "image_redraw": "pictures/fig_0003_redraw.png",
                            "image_redraw_score": 0.95,
                            "text": "区间划分示意",
                            "t": 310.0,
                        },
                        {
                            "kind": "figure",
                            "src": "figure:delta_0001",
                            "image": "boards/delta_0001.png",
                            "text": "补充板书",
                            "t": 320.0,
                            "reference_only": True,
                        },
                        {
                            "kind": "figure",
                            "src": "board:b00001_s01",
                            "image": "boards/b00001_s01.png",
                            "text": "整板黑板",
                            "t": 330.0,
                        },
                    ],
                }
            ]
        }
        (lec / "fuse.json").write_text(json.dumps(fuse, ensure_ascii=False), encoding="utf-8")
        return lec

    def test_01_to_04_candidate_vs_reference_separation(self):
        """场景 1-4：正式图进 candidate_figures，delta_* 与 boards/b*.png 进 reference_crops 供查错。"""
        with tempfile.TemporaryDirectory() as td:
            lec = self._make_sample_lecture(pathlib.Path(td))
            cands, refs = FS.collect_candidate_figures(lec)
            self.assertEqual([c["id"] for c in cands], ["FIG001", "FIG002", "FIG003"])
            self.assertEqual([c["placeholder"] for c in cands], ["%%FIG1%%", "%%FIG2%%", "%%FIG3%%"])
            ref_imgs = {r["image"] for r in refs}
            self.assertIn("boards/delta_0001.png", ref_imgs)
            self.assertIn("boards/b00001_s01.png", ref_imgs)
            for c in cands:
                self.assertFalse(c["image"].startswith("boards/"))
                self.assertNotIn("delta_", c["image"])

            # prepare_dsh_workspace 同步写出 candidate_figures.json 与 reference_crops.json
            ws = DW.prepare_dsh_workspace(lec, lec / "dsh_work")
            cand_doc = json.loads((ws / "workspace/candidate_figures.json").read_text(encoding="utf-8"))
            ref_doc = json.loads((ws / "workspace/reference_crops.json").read_text(encoding="utf-8"))
            self.assertEqual(cand_doc["total"], 3)
            self.assertEqual(cand_doc["inspection_strategy"], "individual")
            self.assertGreaterEqual(ref_doc["total"], 2)

    def test_05_reject_all_candidates_yields_zero_figures(self):
        """场景 5：DSH 全部拒绝候选图时，最终讲义输出 0 张插图。"""
        with tempfile.TemporaryDirectory() as td:
            lec = self._make_sample_lecture(pathlib.Path(td))
            cands, _ = FS.collect_candidate_figures(lec)
            sel_p = lec / "selected_figures.json"
            sel_p.write_text(
                json.dumps({"figures": [{"id": c["id"], "selected": False, "reason": "纯公式"} for c in cands]}),
                encoding="utf-8",
            )
            tex = "\\documentclass{ctexart}\n\\begin{document}\n\\section{测试}\n正文公式 $a^2+b^2=c^2$。\n%%FIG1%%\n\\end{document}\n"
            out, rep = FS.render_dsh_figures_in_tex(tex, cands, sel_p, lec)
            self.assertEqual(rep["placed_count"], 0)
            self.assertEqual(rep["rejected_placeholders_ignored"], [1])
            self.assertNotIn(r"\includegraphics", out)
            self.assertNotIn("%%FIG1%%", out)

    def test_06_partial_selection_never_appends_unused_figures(self):
        """场景 6：部分选中时绝不把未选中或未放占位符的图自动补到末尾（append_unused=False）。"""
        with tempfile.TemporaryDirectory() as td:
            lec = self._make_sample_lecture(pathlib.Path(td))
            cands, _ = FS.collect_candidate_figures(lec)
            sel_p = lec / "selected_figures.json"
            sel_p.write_text(
                json.dumps({
                    "figures": [
                        {"id": "FIG001", "selected": True, "reason": "几何图", "caption": "严格凸函数割线"},
                        {"id": "FIG002", "selected": True, "reason": "忘记放占位符"},
                        {"id": "FIG003", "selected": False, "reason": "排除"},
                    ]
                }),
                encoding="utf-8",
            )
            tex = "\\documentclass{ctexart}\n\\begin{document}\n前文。\n\n%%FIG1%%\n\n后文。\n\\end{document}\n"
            out, rep = FS.render_dsh_figures_in_tex(tex, cands, sel_p, lec)
            self.assertEqual(rep["placed_count"], 1)
            self.assertEqual(rep["selected_but_unplaced"], ["FIG002"])
            self.assertIn("fig_0001_vec.pdf", out)
            self.assertNotIn("fig_0002", out)
            self.assertNotIn("fig_0003", out)

    def test_07_and_08_image_version_priority_and_missing_fallback(self):
        """场景 7-8：遵循 image_vec > image_clean > image；高优先级文件缺失时安全回退。"""
        with tempfile.TemporaryDirectory() as td:
            lec = self._make_sample_lecture(pathlib.Path(td))
            cands, _ = FS.collect_candidate_figures(lec)
            sel_p = lec / "selected_figures.json"
            sel_p.write_text(
                json.dumps({
                    "figures": [
                        {"id": "FIG001", "selected": True},
                        {"id": "FIG002", "selected": True},
                    ]
                }),
                encoding="utf-8",
            )
            tex = "\\documentclass{ctexart}\n\\begin{document}\n%%FIG1%%\n\n%%FIG2%%\n\\end{document}\n"
            out, rep = FS.render_dsh_figures_in_tex(tex, cands, sel_p, lec)
            self.assertEqual(rep["placed_count"], 2)
            # FIG001 的 vec 存在 -> 用 vec
            self.assertIn("pictures/fig_0001_vec.pdf", out)
            # FIG002 的 vec 不存在 -> 安全回退到存在的 clean
            self.assertNotIn("fig_0002_missing_vec.pdf", out)
            self.assertIn("pictures/fig_0002_clean.png", out)

    def test_09_tikz_and_redraw_display_rendering(self):
        """场景 9：复用 figure_render.py 的 TIKZ_DISPLAY / REDRAW_DISPLAY 逻辑并自动注入 tikz 宏包。"""
        with tempfile.TemporaryDirectory() as td:
            lec = self._make_sample_lecture(pathlib.Path(td))
            ws = DW.prepare_dsh_workspace(lec, lec / "dsh_work")
            (ws / "workspace/selected_figures.json").write_text(
                json.dumps({"figures": [{"id": "FIG003", "selected": True, "caption": "区间划分"}]}),
                encoding="utf-8",
            )
            raw_tex = "\\documentclass{ctexart}\n\\begin{document}\n正文。\n\n%%FIG3%%\n\\end{document}\n"
            # 1) REDRAW_DISPLAY=auto + score=0.95 -> 自动使用出版级重绘图
            with mock.patch.dict(os.environ, {"TIKZ_DISPLAY": "0", "REDRAW_DISPLAY": "auto"}, clear=False):
                out_redraw, rep_redraw = DW.finalize_dsh_tex(raw_tex, lec, ws)
            self.assertEqual(rep_redraw["figure_report"]["placed_count"], 1)
            self.assertIn("pictures/fig_0003_redraw.png", out_redraw)

            # 2) 当候选图带有真实 tikz 文件且 TIKZ_DISPLAY=replace -> 渲染 tikzpicture 并自动补齐 \usepackage{tikz}
            fuse_doc = json.loads((lec / "fuse.json").read_text(encoding="utf-8"))
            fuse_doc["sections"][0]["blocks"][3]["tikz"] = "pictures/fig_0003.tikz"
            (lec / "fuse.json").write_text(json.dumps(fuse_doc, ensure_ascii=False), encoding="utf-8")
            with mock.patch.dict(os.environ, {"TIKZ_DISPLAY": "replace", "REDRAW_DISPLAY": "0"}, clear=False):
                out_tikz, rep_tikz = DW.finalize_dsh_tex(raw_tex, lec, ws)
            self.assertIn(r"\begin{tikzpicture}", out_tikz)
            self.assertTrue(rep_tikz["tikz_package_injected"])
            self.assertIn(r"\usepackage{tikz}", out_tikz)

    def test_10_and_11_duplicate_and_unknown_placeholders(self):
        """场景 10-11：重复占位符仅渲染一次；未知占位符不静默放行并记录告警。"""
        with tempfile.TemporaryDirectory() as td:
            lec = self._make_sample_lecture(pathlib.Path(td))
            cands, _ = FS.collect_candidate_figures(lec)
            sel_p = lec / "selected_figures.json"
            sel_p.write_text(json.dumps({"figures": [{"id": "FIG001", "selected": True}]}), encoding="utf-8")
            tex = "\\documentclass{ctexart}\n\\begin{document}\n%%FIG1%%\n\n%%FIG1%%\n\n%%FIG99%%\n\\end{document}\n"
            out, rep = FS.render_dsh_figures_in_tex(tex, cands, sel_p, lec)
            self.assertEqual(rep["placed_count"], 1)
            self.assertEqual(rep["duplicate_placeholders_ignored"], [1])
            self.assertEqual(rep["unknown_placeholders"], [99])
            self.assertEqual(out.count("fig_0001_vec.pdf"), 1)
            self.assertNotIn("%%FIG99%%", out)

    def test_12_and_18_figure_numbering_sync_and_timestamps_preserved(self):
        """场景 12 & 18：复用 figure_numbering 同步图号与 \\label{fig:K}，同时完整保留数学正文与联动时间戳。"""
        with tempfile.TemporaryDirectory() as td:
            lec = self._make_sample_lecture(pathlib.Path(td))
            ws = DW.prepare_dsh_workspace(lec, lec / "dsh_work")
            (ws / "workspace/selected_figures.json").write_text(
                json.dumps({"figures": [{"id": "FIG001", "selected": True, "caption": "严格凸函数割线斜率"}]}),
                encoding="utf-8",
            )
            raw_tex = (
                "\\documentclass{ctexart}\n\\begin{document}\n"
                "\\section{凸函数与几何意义}\n"
                "如图 9 所示，严格凸函数的割线斜率单调递增，满足 $f'(x_1) \\le \\frac{f(x_*)-f(x_1)}{x_*-x_1}$。\n\n"
                "%%FIG1%%\n\n"
                "\\end{document}\n"
            )
            final_tex, post_rep = DW.finalize_dsh_tex(raw_tex, lec, ws, mark_mode="copy")
            # 图 9 自动同步为 图 1，图块内有 \label{fig:1} 和 图 1
            self.assertIn(r"\label{fig:1}", final_tex)
            self.assertIn(r"\textbf{图 1}", final_tex)
            self.assertIn("如图 1", final_tex)
            self.assertNotIn("如图 9", final_tex)
            # 数学公式和联动时间戳均完整保留
            self.assertIn(r"f'(x_1) \le \frac{f(x_*)-f(x_1)}{x_*-x_1}", final_tex)
            self.assertGreaterEqual(post_rep["linked_timestamps"], 1)
            self.assertIn(r"\tsmarkcopy", final_tex)

    def test_13_zero_figure_lecture_compiles_with_tectonic(self):
        """场景 13：零插图讲义经 finalize_dsh_tex 后可被本地 tectonic 干净编译为 PDF。"""
        tectonic = shutil.which("tectonic") or str(pathlib.Path.home() / "bin/tectonic")
        if not pathlib.Path(tectonic).is_file():
            self.skipTest("tectonic not installed")
        with tempfile.TemporaryDirectory() as td:
            lec = pathlib.Path(td) / "lec0"
            lec.mkdir()
            (lec / "fuse.json").write_text('{"sections": []}', encoding="utf-8")
            ws = DW.prepare_dsh_workspace(lec, lec / "dsh_work")
            (ws / "workspace/selected_figures.json").write_text('{"figures": []}', encoding="utf-8")
            preamble = (ws / "template/preamble.tex").read_text(encoding="utf-8")
            raw_tex = (
                preamble
                + "\n\\section{零插图测试}\n"
                + "\\begin{theorem}[带余除法]\n设 $F$ 为域，$f, g \\in F[x]$ 且 $g \\neq 0$，则存在唯一的 $q, r \\in F[x]$ 使得 $f = qg + r$。\n\\end{theorem}\n"
                + "\\end{document}\n"
            )
            final_tex, rep = DW.finalize_dsh_tex(raw_tex, lec, ws)
            self.assertEqual(rep["figure_report"]["placed_count"], 0)
            tex_p = lec / "notes.tex"
            tex_p.write_text(final_tex, encoding="utf-8")
            out_dir = lec / "build"
            out_dir.mkdir()
            proc = subprocess.run([tectonic, "-o", str(out_dir), str(tex_p)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr[-600:])
            self.assertTrue((out_dir / "notes.pdf").is_file())

    def test_14_and_15_no_summary_instructions_and_no_regex_body_stripping(self):
        """场景 14-15：取消小结仅通过指令层约束，不粗暴正则删正文；全部入口指令同步一致。"""
        for label, txt in (
            ("INITIAL_TASK", DW.INITIAL_TASK),
            ("RESUME_TASK", DW.RESUME_TASK),
            ("prod AGENTS.md", (ROOT / "steps/06_dsh_writer/AGENTS.md").read_text(encoding="utf-8")),
            ("eval AGENTS.md", (ROOT / "eval/experiment_dsh_writer/AGENTS.md").read_text(encoding="utf-8")),
        ):
            self.assertNotIn("插图全量保留", txt, msg=f"{label} still has old all-figures rule")
            self.assertIn("selected_figures.json", txt, msg=f"{label} missing selected_figures.json")
            self.assertIn("%%FIGk%%", txt, msg=f"{label} missing %%FIGk%% placeholder rule")
            self.assertIn("分节小结", txt, msg=f"{label} missing no-summary rule")

        # 确认 finalize_dsh_tex 不删减正常定理/证明/注记正文
        with tempfile.TemporaryDirectory() as td:
            lec = self._make_sample_lecture(pathlib.Path(td))
            ws = DW.prepare_dsh_workspace(lec, lec / "dsh_work")
            body_text = "本定理在后续小结性质的讨论中也会用到，注记：此处要求 $g \\neq 0$。"
            raw_tex = f"\\documentclass{{ctexart}}\n\\begin{{document}}\n{body_text}\n\\end{{document}}\n"
            out, _ = DW.finalize_dsh_tex(raw_tex, lec, ws)
            self.assertIn(body_text, out)

    def test_16_legacy_insert_figures_append_unused_true_no_regression(self):
        """场景 16：原有非 DSH 流程 insert_figures(..., append_unused=True) 保持自动补图行为零回归。"""
        with tempfile.TemporaryDirectory() as td:
            lec = self._make_sample_lecture(pathlib.Path(td))
            figs = [{"image": "pictures/fig_0001.png", "text": "测试图", "_n": 1}]
            out_legacy, placed = FR.insert_figures("纯正文无占位符。", figs, lec, append_unused=True)
            # 原 insert_figures 返回按占位符放进去的图数（0），但 append_unused=True 会自动补图到正文末尾
            self.assertEqual(placed, 0)
            self.assertIn("pictures/fig_0001.png", out_legacy)

            out_dsh, placed_dsh = FR.insert_figures("纯正文无占位符。", figs, lec, append_unused=False)
            self.assertEqual(placed_dsh, 0)
            self.assertNotIn("pictures/fig_0001.png", out_dsh)

    def test_17_final_tex_ignores_stale_dsh_internal_pdf(self):
        """场景 17：最终 notes.tex 为统一后处理产物，遥测明确标记不复用 DSH 内部试编译 PDF。"""
        with tempfile.TemporaryDirectory() as td:
            lec = self._make_sample_lecture(pathlib.Path(td))
            out_tex = lec / "notes.tex"

            def fake_run(cmd, stdout=None, stderr=None, cwd=None, env=None, timeout=None, **kwargs):
                dsh_work = pathlib.Path(cwd)
                stdout.write('{"type":"session","sessionId":"sid-17"}\n')
                stdout.write('{"type":"final","sessionId":"sid-17","reason":{"kind":"completed"}}\n')
                (dsh_work / "workspace/selected_figures.json").write_text(
                    json.dumps({"figures": [{"id": "FIG001", "selected": True}]}),
                    encoding="utf-8",
                )
                (dsh_work / "output/notes.tex").write_text(
                    "\\documentclass{ctexart}\n\\begin{document}\n" + "正文" * 120 + "\n\n%%FIG1%%\n\\end{document}\n",
                    encoding="utf-8",
                )
                # 模拟 DSH 内部提前试编译的旧 PDF
                (dsh_work / "output/notes.pdf").write_bytes(b"%PDF-stale")
                return mock.Mock(returncode=0)

            with mock.patch("shutil.which", side_effect=lambda x: "/usr/bin/dsh" if x == "dsh" else None), \
                 mock.patch.object(DW, "_resolve_api_config", return_value=("https://api.example/v1", "deepseek", "sk-test")), \
                 mock.patch("subprocess.run", side_effect=fake_run):
                rc = DW.run_dsh_writer(lec, out_tex, pdf_dir=lec / "build", timeout_s=600, max_resumes=0)

            self.assertEqual(rc, 0)
            final_txt = out_tex.read_text(encoding="utf-8")
            self.assertIn("pictures/fig_0001_vec.pdf", final_txt)
            self.assertNotIn("%%FIG1%%", final_txt)
            # build/notes.pdf 绝不应直接拷贝 DSH 内部旧 PDF
            self.assertFalse((lec / "build/notes.pdf").exists())
            tele = json.loads((lec / "dsh_work/dsh_telemetry.json").read_text(encoding="utf-8"))
            self.assertTrue(tele["dsh_internal_pdf_ignored"])
            self.assertEqual(tele["figure_report"]["placed_count"], 1)

    def test_19_timestamps_never_wrap_maketitle_toc_headings_or_figures(self):
        """回归测试：\\maketitle / \\tableofcontents / 章节标题 / 插图环境绝不被 \\tsmarkcopy 包裹，正文联动正常。"""
        with tempfile.TemporaryDirectory() as td:
            lec = self._make_sample_lecture(pathlib.Path(td))
            tex = (
                "\\documentclass{ctexart}\n\\title{测试讲义}\n\\begin{document}\n"
                "\\maketitle\n"
                "\\tableofcontents\n"
                "\\newpage\n"
                "\\section{凸函数与几何意义}\n"
                "\\subsection{割线斜率}\n"
                "\\subsubsection{基本性质}\n"
                "如图 1 所示，严格凸函数的割线斜率单调递增。\n\n"
                "\\begin{figure}[htbp]\n\\centering\n"
                "\\includegraphics[width=0.6\\linewidth]{pictures/fig_0001.png}\n"
                "\\end{figure}\n"
                "\\end{document}\n"
            )
            marked, cnt = DW.inject_linked_timestamps(tex, lec, mark_mode="copy")
            self.assertGreaterEqual(cnt, 1)
            self.assertIn("\n\\maketitle\n", marked)
            self.assertIn("\n\\tableofcontents\n", marked)
            self.assertIn("\n\\newpage\n", marked)
            self.assertNotRegex(marked, r"\\tsmark(?:copy)?\{[^}]*\}\{\\maketitle\}")
            self.assertNotRegex(marked, r"\\tsmark(?:copy)?\{[^}]*\}\{\\tableofcontents\}")
            self.assertNotRegex(marked, r"\\tsmark(?:copy)?\{[^}]*\}\{\\(?:sub)*section")
            self.assertNotRegex(marked, r"\\tsmark(?:copy)?\{[^}]*\}\{\\includegraphics")
            self.assertIn(r"\tsmarkcopy{", marked)

    def test_20_anti_over_inspection_instructions_and_preserved_budget(self):
        """P1 回归：正式/实验指令均禁止 pdftotext/pdfinfo 逐页查版面与普通 Overfull 反复改稿，且未缩减上下文预算。"""
        for label, txt in (
            ("INITIAL_TASK", DW.INITIAL_TASK),
            ("RESUME_TASK", DW.RESUME_TASK),
            ("prod AGENTS.md", (ROOT / "steps/06_dsh_writer/AGENTS.md").read_text(encoding="utf-8")),
            ("eval AGENTS.md", (ROOT / "eval/experiment_dsh_writer/AGENTS.md").read_text(encoding="utf-8")),
        ):
            self.assertIn("pdftotext", txt, msg=f"{label} missing pdftotext restriction")
            self.assertIn("Overfull", txt, msg=f"{label} missing Overfull restriction")
        patch_txt = (ROOT / "steps/06_dsh_writer/dsh_patch.yml").read_text(encoding="utf-8")
        self.assertIn("contextWindow: 131072", patch_txt)
        self.assertIn("maxTokens: 32768", patch_txt)

    def test_21_prepare_workspace_without_agent_files_in_slim_engine(self):
        """回归测试：精简 Mac 引擎目录不含 AGENTS.md 时，efficient_writer 与默认 prepare 不崩溃；原生 DSH 仍强制要求。"""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            lec = self._make_sample_lecture(root)
            slim_here = root / "slim_06_dsh_writer"
            slim_here.mkdir()

            with mock.patch.object(DW, "HERE", slim_here):
                ws_no_agent = DW.prepare_dsh_workspace(lec, lec / "dsh_no_agent", include_agent_files=False)
                self.assertTrue((ws_no_agent / "template/preamble.tex").is_file())
                self.assertTrue((ws_no_agent / "workspace/candidate_figures.json").is_file())
                self.assertFalse((ws_no_agent / "AGENTS.md").exists())
                self.assertFalse((ws_no_agent / "workspace/assemble.py").exists())

                ws_default = DW.prepare_dsh_workspace(lec, lec / "dsh_default")
                self.assertTrue((ws_default / "template/preamble.tex").is_file())
                self.assertFalse((ws_default / "AGENTS.md").exists())

                with self.assertRaises(FileNotFoundError):
                    DW.prepare_dsh_workspace(lec, lec / "dsh_strict", require_agent_files=True)


if __name__ == "__main__":
    unittest.main()
