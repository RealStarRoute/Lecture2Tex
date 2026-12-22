"""测试 macOS 残留孤儿 worker/server 回收与父进程退出自动停止机制。"""
from __future__ import annotations

import os
from pathlib import Path
import signal
import sys
import unittest
from unittest.mock import Mock, patch

CLIENT = Path(__file__).resolve().parents[1]
if str(CLIENT) not in sys.path:
    sys.path.insert(0, str(CLIENT))

import launch_client
import worker


SAMPLE_PS = """
  101     1 /Applications/记学.app/Contents/Resources/python/bin/python3.11 /Applications/记学.app/Contents/Resources/client/worker.py
  102     1 /Applications/记学.app/Contents/Resources/python/bin/python3.11 /Applications/记学.app/Contents/Resources/client/server.py --host 127.0.0.1 --port 8322
  103     1 /Applications/记学.app/Contents/Resources/python/bin/python3.11 /Users/nth/Library/Application Support/记学/热更新/20010/client/worker.py
  104   555 /Applications/记学.app/Contents/Resources/python/bin/python3.11 /Users/nth/Library/Application Support/记学/热更新/team/20012/client/worker.py
  105     1 /usr/bin/python3 /tmp/other_app/client/worker.py
  106     1 /Applications/记学.app/Contents/MacOS/Jixue
  999     1 /Applications/记学.app/Contents/Resources/python/bin/python3.11 /Applications/记学.app/Contents/Resources/client/worker.py
"""


class MacOrphanCleanupTests(unittest.TestCase):
    def test_find_orphaned_mac_children_filters_strictly(self):
        found = launch_client._find_orphaned_mac_children(SAMPLE_PS, self_pid=999)
        self.assertEqual(found, [101, 102, 103])

    def test_reap_orphaned_mac_children_sends_term_then_kill(self):
        killed: list[tuple[int, int]] = []
        alive = {101, 102}

        def fake_kill(pid, sig):
            killed.append((pid, sig))
            if sig == signal.SIGTERM and pid == 101:
                alive.discard(101)
            elif sig == 0 and pid not in alive:
                raise ProcessLookupError
            elif sig == getattr(signal, "SIGKILL", 9):
                alive.discard(pid)

        fake_ps = Mock(returncode=0, stdout="\n".join(SAMPLE_PS.splitlines()[:3]))
        with patch.object(launch_client.sys, "platform", "darwin"), \
                patch.object(launch_client.os, "getuid", return_value=501, create=True), \
                patch.object(launch_client.os, "getpid", return_value=999), \
                patch.object(launch_client.subprocess, "run", return_value=fake_ps), \
                patch.object(launch_client.os, "kill", side_effect=fake_kill), \
                patch.object(launch_client.time, "sleep"), \
                patch.object(launch_client.time, "monotonic", side_effect=[0.0, 0.2, 2.0]), \
                patch.object(launch_client.signal, "SIGKILL", 9, create=True):
            reaped = launch_client._reap_orphaned_mac_children()

        self.assertEqual(reaped, [101, 102])
        self.assertIn((101, signal.SIGTERM), killed)
        self.assertIn((102, signal.SIGTERM), killed)
        self.assertIn((102, 9), killed)
        self.assertNotIn((101, 9), killed)

    def test_stop_is_idempotent_on_exited_or_oserror(self):
        proc = Mock()
        proc.poll.return_value = 0
        launch_client._stop(proc)
        proc.terminate.assert_not_called()

        proc2 = Mock()
        proc2.poll.return_value = None
        proc2.terminate.side_effect = OSError("already gone")
        launch_client._stop(proc2)

    def test_worker_parent_exited_detection(self):
        with patch.object(worker.os, "name", "posix"), \
                patch.object(worker.os, "getppid", return_value=1, create=True):
            self.assertTrue(worker._parent_exited(4321))
            self.assertFalse(worker._parent_exited(0))
            self.assertFalse(worker._parent_exited(1))
        with patch.object(worker.os, "name", "posix"), \
                patch.object(worker.os, "getppid", return_value=4321, create=True):
            self.assertFalse(worker._parent_exited(4321))
        with patch.object(worker.os, "name", "nt"):
            self.assertFalse(worker._parent_exited(4321))


if __name__ == "__main__":
    unittest.main()
