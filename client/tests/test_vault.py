# -*- coding: utf-8 -*-
"""验证 Local-First Vault 索引、本地免密客户端模式与防目录穿越。"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import server


class VaultClientTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.old_env = dict(os.environ)
        vault = Path(cls.td.name) / "vault"
        lec1 = vault / "1"
        lec1.mkdir(parents=True, exist_ok=True)
        (lec1 / "1.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42LECTURE1DATA")
        (lec1 / "fuse.json").write_text(json.dumps({
            "sections": [{"id": 1, "title": "第一讲导论", "t_start": 0.0, "t_end": 10.0, "blocks": []}]
        }), encoding="utf-8")

        lec = vault / "3" / "8"
        (lec / "boards").mkdir(parents=True, exist_ok=True)
        (lec / "build").mkdir(parents=True, exist_ok=True)
        (lec / "8.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42LECTURE8DATA")
        (lec / "build" / "notes.pdf").write_bytes(b"%PDF-1.4 demo")
        (lec / "boards" / "b00e00_s00.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        (lec / "boards.json").write_text(json.dumps({
            "boards": [{"stem": "b00e00_s00", "image": "boards/b00e00_s00.png",
                        "mode": "ppt", "t_start": 5.0, "t_done": 15.0}]
        }), encoding="utf-8")
        (lec / "fuse.json").write_text(json.dumps({
            "sections": [{"id": 1, "title": "动量定理", "t_start": 5.0, "t_end": 15.0,
                          "blocks": [{"kind": "formula", "text": "$F=ma$", "t": 8.0}]}]
        }), encoding="utf-8")

        os.environ["LECTURE_LOCAL_CLIENT"] = "1"
        os.environ["LECTURE_VAULT_DIR"] = str(vault)
        os.environ["WEBUI_QUEUE"] = "1"
        os.environ["WEBUI_QUEUE_DB"] = str(Path(cls.td.name) / "q.sqlite3")

        cls.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.th = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.th.start()
        cls.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        os.environ.clear()
        os.environ.update(cls.old_env)
        cls.td.cleanup()

    def _get(self, path: str, headers: dict | None = None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", headers=headers or {})
        try:
            with self.opener.open(req, timeout=5) as r:
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read()

    def test_startup_checks_vault_without_listing_lectures(self):
        from unittest.mock import patch
        from launch_client import _local_client_ready
        vault = Path(os.environ["LECTURE_VAULT_DIR"]).resolve()
        base = f"http://127.0.0.1:{self.port}"
        with patch("app.vault.list_lectures") as scan:
            self.assertTrue(_local_client_ready(base, vault))
            self.assertFalse(_local_client_ready(base, vault / "other"))
            scan.assert_not_called()

    def test_local_client_lists_and_reads_vault_without_login(self):
        st, _, raw = self._get("/api/vault/lectures")
        self.assertEqual(st, 200)
        doc = json.loads(raw.decode("utf-8"))
        self.assertTrue(doc["local_client"])
        lids = [x["id"] for x in doc["lectures"]]
        self.assertEqual(lids, ["1", "3__8"])

        # 验证不同讲次返回各自独立的 media_url / prepare_media_url 与不同视频字节流
        seen_bytes = set()
        for lid, expected_vname in (("1", "1.mp4"), ("3__8", "8.mp4")):
            st2, _, raw2 = self._get(f"/api/vault/lectures/{lid}/reader")
            self.assertEqual(st2, 200)
            rd = json.loads(raw2.decode("utf-8"))
            self.assertTrue(rd["has_video"])
            self.assertTrue(rd["video_ready"])
            self.assertEqual(rd["video_name"], expected_vname)
            self.assertEqual(rd["media_url"], f"/api/vault/lectures/{lid}/media")
            self.assertEqual(rd["prepare_media_url"], f"/api/vault/lectures/{lid}/prepare-media")

            st_p, _, raw_p = self._get(rd["prepare_media_url"])
            self.assertEqual(st_p, 200)
            pm = json.loads(raw_p.decode("utf-8"))
            self.assertTrue(pm["ready"])
            self.assertEqual(pm["media_url"], rd["media_url"])

            st3, hdr3, raw3 = self._get(rd["media_url"], {"Range": "bytes=0-23"})
            self.assertEqual(st3, 206)
            self.assertIn("bytes 0-23/24", hdr3.get("Content-Range", ""))
            seen_bytes.add(raw3)
        self.assertEqual(len(seen_bytes), 2)

        st4, _, raw4 = self._get("/api/vault/lectures/3__8/pdf")
        self.assertEqual(st4, 200)
        self.assertTrue(raw4.startswith(b"%PDF-1.4"))

        st5, _, _ = self._get("/api/vault/lectures/..__etc/reader")
        self.assertEqual(st5, 404)

    def test_audio_notes_appear_in_course_and_can_coexist_with_full_notes(self):
        from app import vault
        from urllib.parse import quote

        with tempfile.TemporaryDirectory(dir=vault.vault_root(), prefix="audio-check-") as directory:
            course = Path(directory)
            lecture = course / "1"
            lecture.mkdir()
            video = lecture / "1.mp4"
            video.write_bytes(b"\x00\x00\x00\x18ftypmp42TEST")
            request = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/api/jobs",
                data=json.dumps({"path": str(video), "mode": "notes", "input_source": "audio",
                                 "backend": "local"}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with self.opener.open(request, timeout=5) as result:
                self.assertEqual(result.status, 202)
                job = json.load(result)["job"]
            work = Path(job["work_dir"])
            self.assertEqual(work, lecture / "audio-only")
            (work / "build").mkdir(parents=True)
            (work / "build" / "notes.pdf").write_bytes(b"%PDF audio")
            (work / "fuse.json").write_text(json.dumps({"sections": [{"title": "语音分节"}]}),
                                            encoding="utf-8")

            lid = course.name + "__1"
            base = "/api/vault/lectures/" + quote(lid)
            index = json.loads(self._get("/api/vault/lectures")[2])
            entry = next(item for item in index["lectures"] if item["id"] == lid)
            self.assertEqual(entry["course"], course.name)
            self.assertTrue(entry["has_pdf"] and entry["has_audio_pdf"] and entry["has_fuse"])
            self.assertFalse(entry["has_full_pdf"])
            reader = json.loads(self._get(base + "/reader")[2])
            self.assertEqual(reader["sections"][0]["title"], "语音分节")
            self.assertEqual(reader["video_name"], "1.mp4")
            self.assertEqual(self._get(reader["pdf_url"])[2], b"%PDF audio")

            (lecture / "build").mkdir()
            (lecture / "build" / "notes.pdf").write_bytes(b"%PDF full")
            self.assertEqual(self._get(base + "/pdf")[2], b"%PDF full")
            variant = json.loads(self._get(base + "/reader?variant=audio")[2])
            self.assertEqual(variant["sections"][0]["title"], "语音分节")
            self.assertEqual(self._get(variant["pdf_url"])[2], b"%PDF audio")
            index = json.loads(self._get("/api/vault/lectures")[2])
            entry = next(item for item in index["lectures"] if item["id"] == lid)
            self.assertTrue(entry["has_full_pdf"] and entry["has_audio_pdf"])

    def test_link_unlink_and_save_reading_state(self):
        from urllib.parse import quote, urlencode

        def post(path, body):
            request = urllib.request.Request(
                f"http://127.0.0.1:{self.port}" + path,
                json.dumps(body).encode(), {"Content-Type": "application/json"},
            )
            with self.opener.open(request, timeout=5) as response:
                return response.status, json.load(response)

        self.assertEqual(json.loads(self._get("/api/auth/me")[2])["local_client"], True)
        root = Path(self.td.name)
        pdf = root / "original.pdf"
        video = root / "original.mp4"
        pdf.write_bytes(b"%PDF-1.4 source")
        video.write_bytes(b"\x00\x00\x00\x18ftypmp42abcd")
        status, result = post("/api/vault/import", {"title": "本地关联", "pdf": str(pdf), "video": str(video)})
        self.assertEqual(status, 201)
        lid = result["id"]
        base = "/api/vault/lectures/" + quote(lid)
        self.assertEqual(self._get(base + "/pdf")[2], pdf.read_bytes())
        doc = json.loads(self._get(base + "/reader")[2])
        self.assertEqual(doc["title"], "本地关联")
        self.assertTrue(doc["media_url"])
        state = {"seconds": 9, "marks": [{"sec": 9, "page": 1, "text": "本地笔记"}]}
        self.assertEqual(post("/api/vault/reading-state", {"key": base, "state": state})[1], state)
        self.assertEqual(json.loads(self._get("/api/vault/reading-state?" + urlencode({"key": base}))[2]), state)
        self.assertEqual(post("/api/vault/unlink", {"id": lid})[0], 200)
        self.assertEqual(self._get(base + "/reader")[0], 404)
        self.assertTrue(pdf.is_file() and video.is_file())

    def test_reader_html_no_stale_vault_id_in_load_payload(self):
        html = (Path(__file__).resolve().parent.parent / "web" / "reader.html").read_text(encoding="utf-8")
        self.assertIn("vaultId = vaultSelect.value;", html)
        self.assertNotIn("cdn.jsdelivr.net", html)
        self.assertIn("/assets/vendor/pdfjs/pdf.min.js", html)
        self.assertIn("/assets/vendor/katex/katex.min.css", html)
        start = html.index("function loadPayload(")
        end = html.index("async function boot()", start)
        load_body = html[start:end]
        self.assertNotIn("vaultId", load_body)

    def test_media_cache_lru_prune_and_clear_endpoints(self):
        import time
        from app import vault as vaultmod

        cdir = Path(self.td.name) / "media_cache"
        cdir.mkdir(parents=True, exist_ok=True)
        old_dir = vaultmod._REMUX_CACHE_DIR
        vaultmod._REMUX_CACHE_DIR = cdir
        try:
            f1 = cdir / "a.mp4"
            f2 = cdir / "b.mp4"
            f3 = cdir / "c.mp4"
            for i, f in enumerate((f1, f2, f3)):
                f.write_bytes(b"x" * 2048)
                os.utime(f, (time.time() - (30 - i * 10), time.time() - (30 - i * 10)))

            # 限制为 4500 字节且保护最旧的 f1，应淘汰次旧的 f2
            pruned = vaultmod.prune_media_cache(keep=f1, max_bytes=4500, cache_dir=cdir)
            self.assertEqual(pruned["evicted"], 1)
            self.assertTrue(f1.exists())
            self.assertFalse(f2.exists())
            self.assertTrue(f3.exists())

            st, _, raw = self._get("/api/vault/cache")
            self.assertEqual(st, 200)
            stats = json.loads(raw.decode("utf-8"))
            self.assertEqual(stats["count"], 2)
            self.assertEqual(stats["total_bytes"], 4096)

            req = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/api/vault/cache/clear",
                method="POST",
                data=b"{}",
                headers={"Content-Type": "application/json"},
            )
            with self.opener.open(req, timeout=5) as r:
                self.assertEqual(r.status, 200)
                cleared = json.loads(r.read().decode("utf-8"))
            self.assertEqual(cleared["removed"], 2)
            self.assertEqual(cleared["freed_bytes"], 4096)
        finally:
            vaultmod._REMUX_CACHE_DIR = old_dir

    def test_custom_course_upload_sequential_numbering_inplace_and_merge(self):
        # 1. 新建自定义中文课程目录并顺序上传两讲（分块上传 + 流式上传）
        import shutil
        from urllib.parse import quote
        from app import vault as vaultmod

        vroot = vaultmod.vault_root()
        try:
            req_mk = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/api/vault/course-dirs",
                method="POST",
                data=json.dumps({"name": "高等代数"}, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with self.opener.open(req_mk, timeout=5) as r:
                self.assertEqual(r.status, 201)
                mk = json.loads(r.read().decode("utf-8"))
            self.assertEqual(mk["course"]["name"], "高等代数")
            self.assertEqual(mk["course"]["next_no"], 1)

            import datetime as _dt
            today = _dt.date.today().strftime("%Y-%m-%d")

            # 2. 分块上传（无日期文件名）→ 按当天日期落盘 data/高等代数/YYYY-MM-DD/YYYY-MM-DD.mp4
            payload1 = b"FAKE-MP4-LEC1" * 16
            req_up1 = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/api/upload/chunk",
                method="POST",
                data=payload1,
                headers={
                    "Content-Type": "application/octet-stream",
                    "X-Upload-Id": "testupload_0001",
                    "X-Upload-Name": quote("第一讲.mp4"),
                    "X-Upload-Offset": "0",
                    "X-Upload-Total": str(len(payload1)),
                    "X-Upload-Course": quote("高等代数"),
                },
            )
            with self.opener.open(req_up1, timeout=5) as r:
                self.assertEqual(r.status, 200)
                up1 = json.loads(r.read().decode("utf-8"))
            self.assertTrue(up1["complete"])
            self.assertEqual(up1["course"], "高等代数")
            self.assertEqual(up1["lecture_tag"], today)
            p1 = Path(up1["path"])
            self.assertTrue(p1.is_file())
            self.assertEqual(p1.parent.name, today)
            self.assertEqual(p1.parent.parent.name, "高等代数")
            self.assertEqual(p1.name, f"{today}.mp4")

            # 3. 同日再上传无日期文件 → 自动追加 _2：data/高等代数/YYYY-MM-DD_2/YYYY-MM-DD_2.mp4
            req_up2 = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/api/upload/chunk",
                method="POST",
                data=payload1,
                headers={
                    "Content-Type": "application/octet-stream",
                    "X-Upload-Id": "testupload_0002",
                    "X-Upload-Name": quote("第二讲.mp4"),
                    "X-Upload-Offset": "0",
                    "X-Upload-Total": str(len(payload1)),
                    "X-Upload-Course": quote("高等代数"),
                },
            )
            with self.opener.open(req_up2, timeout=5) as r:
                self.assertEqual(r.status, 200)
                up2 = json.loads(r.read().decode("utf-8"))
            self.assertEqual(up2["lecture_tag"], f"{today}_2")
            self.assertEqual(Path(up2["path"]).parent.name, f"{today}_2")

            # 3b. 文件名带日期 → 优先提取该日期
            ldir_dated, _, tag_dated = vaultmod.allocate_lecture_dir(
                "高等代数", source_name="高代_20260914_录屏.mp4"
            )
            self.assertEqual(tag_dated, "2026-09-14")
            self.assertEqual(ldir_dated.name, "2026-09-14")

            # 4. 检测已在 data/ 内的视频：原地运行不重复拷贝
            det = vaultmod.detect_vault_lecture_dir(p1)
            self.assertIsNotNone(det)
            self.assertEqual(det[0], p1.parent.resolve())
            self.assertEqual(det[1], "高等代数")
            self.assertIsNone(det[2])

            # 5. 写入 fuse.json 与日期 PDF 后，Vault 索引应识别日期目录与日期 PDF，下载名为 <课程>_<日期>.pdf
            (p1.parent / "fuse.json").write_text(json.dumps({"sections": []}, ensure_ascii=False), encoding="utf-8")
            (p1.parent / "build").mkdir(exist_ok=True)
            pdf1 = p1.parent / "build" / f"{today}.pdf"
            pdf1.write_bytes(b"%PDF-1.4 dated")
            self.assertEqual(vaultmod.find_built_pdf(p1.parent), pdf1)
            self.assertEqual(
                vaultmod.pdf_download_name("高等代数", p1.parent, pdf1),
                f"高等代数_{today}.pdf",
            )
            lecs = vaultmod.list_lectures()
            ga = [x for x in lecs if x["course"] == "高等代数"]
            self.assertEqual(len(ga), 1)
            self.assertTrue(ga[0]["has_pdf"])
            self.assertEqual(ga[0]["title"], f"高等代数 · {today}")

            # 6. 合并课程：把临时课程「LinearAlgebra」合并进「高等代数」，保留日期并自动去重
            ldir_tmp, _, _ = vaultmod.allocate_lecture_dir("LinearAlgebra", date_str="2026-09-20")
            (ldir_tmp / "2026-09-20.mp4").write_bytes(b"FAKE-MP4-LA")
            req_mg = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/api/vault/course-dirs/merge",
                method="POST",
                data=json.dumps({"source": "LinearAlgebra", "target": "高等代数"}, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with self.opener.open(req_mg, timeout=5) as r:
                self.assertEqual(r.status, 200)
                mg = json.loads(r.read().decode("utf-8"))
            self.assertEqual(mg["moved_count"], 1)
            self.assertEqual(mg["moved"][0]["to"], "高等代数/2026-09-20")
            self.assertTrue((vroot / "高等代数" / "2026-09-20" / "2026-09-20.mp4").is_file())
            self.assertFalse((vroot / "LinearAlgebra").exists())
        finally:
            shutil.rmtree(vroot / "高等代数", ignore_errors=True)
            shutil.rmtree(vroot / "LinearAlgebra", ignore_errors=True)

    def test_wsl_unc_path_chinese_parens_and_safe_prepare_media(self):
        import shutil
        from unittest import mock
        from urllib.parse import quote
        from app import vault as vaultmod

        # 1. WSL UNC 路径与盘符路径转换（含中文、空格、括号）
        distro, lpath = vaultmod._wsl_distro_and_path(
            Path(r"\\wsl.localhost\Ubuntu\home\tichec\ai\Lecture2Tex\data\高等代数 (1)\1\1.mp4")
        )
        self.assertEqual(distro, "Ubuntu")
        self.assertEqual(lpath, "/home/tichec/ai/Lecture2Tex/data/高等代数 (1)/1/1.mp4")

        distro2, lpath2 = vaultmod._wsl_distro_and_path(Path(r"\\wsl$\Debian\tmp\a b.mp4"))
        self.assertEqual(distro2, "Debian")
        self.assertEqual(lpath2, "/tmp/a b.mp4")

        distro3, lpath3 = vaultmod._wsl_distro_and_path(Path(r"D:\CS230\my-project\data\1.mp4"))
        self.assertIsNone(distro3)
        self.assertEqual(lpath3, "/mnt/d/CS230/my-project/data/1.mp4")

        # 2. 含中文+空格+括号的课程目录：prepare-media 返回的 media_url 必须正确 URL 编码且可 206 播放
        vroot = vaultmod.vault_root()
        cdir = vroot / "高等代数 (1)"
        try:
            l1 = cdir / "1"
            l1.mkdir(parents=True, exist_ok=True)
            (l1 / "1.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42ALGEBRA1")
            (l1 / "fuse.json").write_text(json.dumps({"sections": []}), encoding="utf-8")

            lid1 = "高等代数 (1)__1"
            qlid1 = quote(lid1)
            st_r, _, raw_r = self._get(f"/api/vault/lectures/{qlid1}/reader")
            self.assertEqual(st_r, 200)
            rd = json.loads(raw_r.decode("utf-8"))
            self.assertEqual(rd["media_url"], f"/api/vault/lectures/{qlid1}/media")

            st_p, _, raw_p = self._get(rd["prepare_media_url"])
            self.assertEqual(st_p, 200)
            pm = json.loads(raw_p.decode("utf-8"))
            self.assertTrue(pm["ready"])
            self.assertEqual(pm["media_url"], f"/api/vault/lectures/{qlid1}/media")

            st_m, _, raw_m = self._get(pm["media_url"], {"Range": "bytes=0-15"})
            self.assertEqual(st_m, 206)
            self.assertTrue(raw_m.startswith(b"\x00\x00\x00\x18ftyp"))

            # 3. MPEG-TS 视频在转封装超时或缺少 ffmpeg 时不抛出 HTTP 500，而返回明确错误 JSON
            l2 = cdir / "2"
            l2.mkdir(parents=True, exist_ok=True)
            (l2 / "2.mp4").write_bytes(b"G@\x11\x10" + b"\x00" * 2048)
            (l2 / "fuse.json").write_text(json.dumps({"sections": []}), encoding="utf-8")
            qlid2 = quote("高等代数 (1)__2")
            import subprocess as _sp
            with mock.patch.object(vaultmod, "_find_ffmpeg", return_value="fake-ffmpeg"), \
                 mock.patch.object(vaultmod.subprocess, "run", side_effect=_sp.TimeoutExpired("ffmpeg", 600)):
                st_ts, _, raw_ts = self._get(f"/api/vault/lectures/{qlid2}/prepare-media")
            self.assertEqual(st_ts, 502)
            err_doc = json.loads(raw_ts.decode("utf-8"))
            self.assertFalse(err_doc["ready"])
            self.assertIn("超时", err_doc["error"])
        finally:
            shutil.rmtree(cdir, ignore_errors=True)

    def test_resolve_lecture_dir_handles_trailing_and_double_underscores(self):
        import shutil
        from app import vault
        from urllib.parse import quote

        created = []
        try:
            for cname in ("audio-check-trailing_", "audio-check-mid__name"):
                cdir = vault.vault_root() / cname
                created.append(cdir)
                lec = cdir / "1"
                (lec / "audio-only" / "build").mkdir(parents=True, exist_ok=True)
                (lec / "audio-only" / "build" / "notes.pdf").write_bytes(b"%PDF-1.4 ok")
                (lec / "audio-only" / "fuse.json").write_text(
                    json.dumps({"sections": [{"title": "下划线回归"}]}), encoding="utf-8"
                )
                lid = f"{cname}__1"
                self.assertEqual(vault.resolve_lecture_dir(lid), lec.resolve())
                st, _, raw = self._get(f"/api/vault/lectures/{quote(lid)}/reader")
                self.assertEqual(st, 200)
                payload = json.loads(raw.decode("utf-8"))
                self.assertEqual(payload["sections"][0]["title"], "下划线回归")
        finally:
            for cdir in created:
                shutil.rmtree(cdir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
