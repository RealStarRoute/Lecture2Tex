import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from client.app import startup_screen


class StartupTests(unittest.TestCase):
    def test_progress_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            startup_screen.sys, "platform", "win32"
        ), patch.object(startup_screen.atexit, "register"):
            root = Path(tmp)
            folder = root / ".updates" / f"startup-{startup_screen.os.getppid()}"
            folder.mkdir(parents=True)
            first = startup_screen.Screen(folder)
            (folder / "running").touch()
            first.download(65)
            first.download(25)
            self.assertEqual(json.loads((folder / "progress").read_text())[0], 19)
            first.handoff = True
            first.finish()
            self.assertFalse((folder / "done").exists())
            with patch.object(startup_screen.subprocess, "Popen") as spawn:
                second = startup_screen.connect(root, True)
                spawn.assert_not_called()
            second.update(33, "login")
            second.finish()
            second.finish()
            self.assertTrue((folder / "done").exists())
            self.assertEqual(json.loads((folder / "progress").read_text()), [33, "login"])

    def test_helper_failure_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            startup_screen.sys, "platform", "win32"
        ), patch.object(startup_screen.subprocess, "Popen") as spawn:
            spawn.return_value.poll.return_value = 1
            self.assertIsNone(startup_screen.connect(Path(tmp), False))
