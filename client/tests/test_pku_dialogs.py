"""桌面脚本加载契约；实际布局由 test_pku_dialogs.cjs 在 Edge 中验证。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import launch_client

class DialogScriptsTest(unittest.TestCase):
    def test_desktop_includes_dialog_guard(self):
        bridge, art = launch_client._load_pku_scripts('http://127.0.0.1:8322')
        self.assertIn('__L2T_PKU_DIALOGS_LOADED__', bridge)
        self.assertIn('__L2T_PKU_BRIDGE_LOADED__', bridge)
        self.assertTrue(art)

    def test_optional_assets_do_not_break_script_loader(self):
        with tempfile.TemporaryDirectory() as td, patch.object(launch_client, 'CLIENT', Path(td)):
            bridge, art = launch_client._load_pku_scripts('http://127.0.0.1:8322')
            self.assertIn('__L2T_LOCAL_BASE__', bridge)
            self.assertNotIn('__L2T_PKU_DIALOGS_LOADED__', bridge)
            self.assertEqual(art, '')
