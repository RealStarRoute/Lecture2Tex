import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import student_storage as storage
from app.routes.tools_routes import _downloads_dir
from app.config import data_root


class StudentStorageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.drive = Path(temp.name)
        self.runtime = self.drive / 'Jixue' / 'runtime'
        self.runtime.mkdir(parents=True)
        self.home = self.drive / '记学'
        for name in storage.NAMES.values():
            (self.home / name).mkdir(parents=True)
        (self.runtime / '.storage-v2').write_text(str(self.home), encoding='utf-8-sig')
        for ctx in (patch.dict(os.environ), patch.object(storage, 'ROOT', self.runtime),
                    patch.object(storage, 'PREFS', self.runtime / 'folders.json')):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_switch_and_restore(self):
        storage.configure()
        self.assertEqual(data_root(), self.home / '课程资料')
        self.assertEqual(_downloads_dir(), self.home / '导出讲义')
        folder = self.drive / '其他 课程'
        folder.mkdir()
        storage.save_choice('vault', folder)
        self.assertNotEqual(data_root(), folder)
        storage.configure()
        self.assertEqual(data_root(), folder)
        storage.save_choice('vault', None)
        storage.configure()
        self.assertEqual(data_root(), self.home / '课程资料')

    def test_reject_overlap(self):
        for path in (self.home, self.home / '课程资料', self.runtime):
            with self.assertRaises(ValueError):
                storage.save_choice('exports', path)
        self.assertFalse(storage.PREFS.exists())
