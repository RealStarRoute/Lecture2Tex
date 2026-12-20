import unittest
from deploy import student_publisher as publisher


class ReleaseTests(unittest.TestCase):
    def test_gate(self):
        run = dict(head_sha="abc", event="push", head_branch="main",
                   head_repository=dict(full_name=publisher.REPO), id=5,
                   status="completed", conclusion="success")
        for changes in [dict(event="pull_request"), dict(head_branch="other"),
                        dict(status="in_progress"), dict(conclusion="cancelled"),
                        dict(conclusion="failure"), dict(head_sha="other"),
                        dict(head_repository=dict(full_name="fork/repo"))]:
            self.assertIsNone(publisher.successful(lambda _: dict(workflow_runs=[run | changes]), "abc"))
        self.assertEqual(publisher.successful(lambda _: dict(workflow_runs=[run]), "abc"), 5)
        rerun = run | dict(id=6, conclusion="failure")
        self.assertIsNone(publisher.successful(lambda _: dict(workflow_runs=[run, rerun]), "abc"))

    def test_reject_bad_digest_before_unpack(self):
        def get(url, binary=False):
            if binary:
                return b"tampered"
            return dict(artifacts=[dict(name="student-abc", expired=False, id=7, digest="sha256:bad")])

        with self.assertRaisesRegex(ValueError, "artifact digest"):
            publisher.download(get, "abc", 5, None)
