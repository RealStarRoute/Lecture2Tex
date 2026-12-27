"""本地缓存与远端网关流程整合后的入口契约，不访问外部服务。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import cloud_sync, pipeline

class CloudMergeTest(unittest.TestCase):
    def test_cli_reuses_managed_publish_policy_for_vault_lecture(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); work=root/'课程'/'1'; pdf=work/'build'/'notes.pdf'
            pdf.parent.mkdir(parents=True); pdf.write_bytes(b'%PDF-test')
            with patch.object(cloud_sync.vault,'vault_root',return_value=root), patch.object(cloud_sync,'publish_generated_notes') as publish:
                cloud_sync.auto_publish_notes(work,pdf)
                self.assertEqual(publish.call_args.args[:2],(work,{'course':'课程'}))
                publish.reset_mock()
                cloud_sync.auto_publish_notes(root/'other',pdf)
                publish.assert_not_called()

    def test_cli_waits_for_service_publish_while_worker_stays_async(self):
        from app import pku_sync
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "course" / "1"
            pdf = work / "build" / "notes.pdf"
            pdf.parent.mkdir(parents=True)
            pdf.write_bytes(b"%PDF-test")
            with (
                patch.object(cloud_sync.vault, "vault_root", return_value=root),
                patch.dict(cloud_sync.os.environ, L2T_GENERATED_HUB_URL="https://example.invalid",
                           L2T_GENERATED_HUB_TOKEN="test"),
                patch.object(pku_sync, "load_index", return_value={}),
                patch.object(cloud_sync, "publish_course", return_value={}) as publish,
                patch.object(cloud_sync.threading, "Thread") as thread,
            ):
                cloud_sync.auto_publish_notes(work, pdf, wait=True, on_log=lambda line: None)
                thread.assert_not_called()
                publish.assert_called_once()
                self.assertTrue(publish.call_args.kwargs["service_publish"])
                cloud_sync.publish_generated_notes(work, {"course": "course"}, on_log=lambda line: None)
                thread.return_value.start.assert_called_once()

    def test_prefetch_uses_booklet_and_single_lecture_readers(self):
        class InlineThread:
            def __init__(self, target, **kw): self.target=target
            def start(self): self.target()
        catalog={'online':True,'courses':{'course':{'booklet_signature':'version'}}}
        with patch.object(cloud_sync.threading,'Thread',InlineThread), patch.object(cloud_sync,'_pack_lecture_list',return_value=[{'lecture_key':'1','up_to_date':False}]), patch.object(cloud_sync,'pull_booklet') as booklet, patch.object(cloud_sync,'pull_lecture_pdf') as lecture:
            cloud_sync.prefetch_course({},catalog,'course')
            booklet.assert_called_once_with({},'course')
            lecture.assert_called_once_with({},'course','1',catalog=catalog)
            self.assertNotIn('course',cloud_sync._PREFETCH_ACTIVE)

    def test_quarantined_lecture_does_not_prevent_local_generation(self):
        from app import cloud_study, generation_lease, pku_sync
        bad = {"lecture_key": "key", "needs_replacement": True, "sha256": "old"}
        catalog = {"online": True, "courses": {"course": {"lectures": {"key": bad}}}}
        view = {"videos": [{"video_id": "vid", "cloud_lecture": bad}]}
        with (patch.object(cloud_sync.threading, "Thread") as thread,
              patch.object(cloud_sync, "_cached_lecture_state", return_value={"up_to_date": False}),
              patch.object(cloud_sync, "fetch_catalog", return_value=catalog),
              patch.object(pku_sync, "build_course_view", return_value=view)):
            cloud_sync.prefetch_course({}, catalog, "course")
            thread.assert_not_called()
            self.assertFalse(cloud_study._needs_download(view["videos"][0]))
            with self.assertRaisesRegex(ValueError, "没有匹配"):
                cloud_study.prepare({}, "course", "vid", snapshot=view)
            with patch.object(cloud_study, "prepare") as prepare:
                self.assertFalse(generation_lease.reuse({}, Path("."), "course", "vid"))
                prepare.assert_not_called()

    def test_offline_prefetch_is_quiet(self):
        with patch.object(cloud_sync.threading,'Thread') as thread:
            cloud_sync.prefetch_course({}, {'online':False,'courses':{'c':{}}},'c')
            thread.assert_not_called()

    def test_wsl_keeps_tls_and_client_publish_environment(self):
        env={'WSLENV':'EXISTING', 'SSL_CERT_FILE':'cert.pem','REQUESTS_CA_BUNDLE':'cert.pem','NO_PROXY':'localhost','LECTURE_CLOUD_PUBLISH_IN_CLIENT':'1'}
        pipeline._wsl_environment(env)
        names={x.split('/')[0] for x in env['WSLENV'].split(':')}
        self.assertTrue({'EXISTING','SSL_CERT_FILE','REQUESTS_CA_BUNDLE','NO_PROXY','LECTURE_CLOUD_PUBLISH_IN_CLIENT'} <= names)

    def test_shared_publisher_reaches_upstream_policy(self):
        import json
        from app import pku_sync
        settings={'enabled':True,'auto_publish':True,'student':True,'admin_token':''}
        with tempfile.TemporaryDirectory() as td:
            work=Path(td)/'course'/'1';work.mkdir(parents=True)
            (work/'pku_meta.json').write_text(json.dumps({'pku_course_id':'course'}))
            with patch.object(cloud_sync.cfgmod,'load',return_value={}), patch.object(cloud_sync,'cloud_settings',return_value=settings), patch.object(pku_sync,'load_course_record',return_value={}), patch.object(cloud_sync,'publish_course',return_value={'total_lectures':1,'uploaded_lectures':0,'existing_lectures':1}) as publish:
                logs=[]
                cloud_sync.publish_generated_notes(work,{'course':'course'},on_log=logs.append)
                publish.assert_called_once()
                self.assertEqual(publish.call_args.kwargs['pku_course_id'],'course')
                self.assertTrue(any('已有 1 讲' in x for x in logs))

    def test_failed_writing_never_reaches_publishing_bindings(self):
        from contextlib import nullcontext
        from app import pku_sync
        with patch.object(cloud_sync,'cloud_settings',return_value={'enabled':True,'student':True,'base_url':'http://invalid.local'}), patch.object(pku_sync,'load_course_record',return_value={'pku_course_id':'course','videos':[{'video_id':'1'}]}), patch.object(cloud_sync,'_http_open') as http, patch.object(cloud_sync,'_publish_lock',return_value=nullcontext()), patch.object(cloud_sync.vault,'list_lectures',return_value=[{'id':'bad','has_pdf':True,'writing_failed':True}]), patch.object(pku_sync,'publishable_lectures',return_value={}) as bind, patch.object(cloud_sync,'fetch_catalog') as catalog:
            result=cloud_sync.publish_course({},pku_course_id='course',clean_name='course')
            self.assertEqual(bind.call_args.args[2],[])
            self.assertEqual(result['total_lectures'],0)
            catalog.assert_not_called()
