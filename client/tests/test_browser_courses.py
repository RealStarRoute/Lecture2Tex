"""课程讲义右上角的目录入口。使用真实页面与模拟的桌面桥接，不访问外网。"""
import os
from pathlib import Path
import sys
import unittest
from urllib.parse import urlsplit
from unittest.mock import Mock, patch

CLIENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLIENT))
import launch_client
from app import student_storage
from macos import desktop

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None


@unittest.skipIf(sync_playwright is None, "未安装 Playwright")
class CoursesSourceTest(unittest.TestCase):
    def setUp(self):
        pw = self.enterContext(sync_playwright())
        try:
            browser = pw.chromium.launch(executable_path=os.getenv("PLAYWRIGHT_CHROMIUM_EXECUTABLE"))
        except Exception as exc:
            raise unittest.SkipTest(f"Chromium 不可用：{exc}")
        self.addCleanup(browser.close)
        self.page = browser.new_page()
        self.page.set_default_timeout(4000)
        self.vault = "/Users/test/我的 课程 & 资料"
        self.local = True
        self.page.route("**/*", self.respond)
        self.page.goto("http://127.0.0.1:8322/#/courses")
        self.source = self.page.locator("#coursesSource")
        self.page.wait_for_function(
            "document.querySelector('#coursesSource').textContent.includes('本地讲义')")

    def respond(self, route):
        path = urlsplit(route.request.url).path
        if path == "/":
            return route.fulfill(path=CLIENT / "web/index.html")
        if path.startswith("/assets/"):
            return route.fulfill(path=CLIENT / "web" / path[len("/assets/"):])
        if path == "/api/vault/lectures":
            return route.fulfill(json=dict(lectures=[], local_client=self.local, vault_dir=self.vault))
        return route.fulfill(json={})

    def test_delayed_bridge_opens_active_vault_and_keyboard_works_after_refresh(self):
        self.assertIn(self.vault, self.source.inner_text())
        self.assertEqual(self.source.locator("button").count(), 0)
        actions = launch_client.DesktopActions()
        window = Mock()
        window.get_current_url.return_value = self.page.url
        api = desktop.bridge(actions, lambda: window)
        self.page.expose_function("openFolder", api.pku_storage)
        self.page.evaluate("""() => {
            window.pywebview = {api: {pku_storage: window.openFolder}};
            window.dispatchEvent(new Event('pywebviewready'));
        }""")
        button = self.source.get_by_role("button", name="打开课程资料文件夹")
        with patch.object(sys, "platform", "darwin"), patch.dict(os.environ, {
                "LECTURE_VAULT_DIR": self.vault, "JIXUE_EXPORT_DIR": "/Users/test/导出讲义"}), \
                patch.object(student_storage, "selected", return_value={}), patch("subprocess.run") as run:
            button.click()
            self.page.wait_for_selector("#coursesSource button:enabled")
            run.assert_called_once_with(["/usr/bin/open", self.vault], check=True)
            run.reset_mock()
            self.vault = os.environ["LECTURE_VAULT_DIR"] = "/Volumes/我的硬盘/<课程资料>"
            self.page.evaluate("async () => (await import('/assets/js/hub.js')).loadCoursesHub()")
            self.assertIn(self.vault, button.inner_text())
            button.press("Enter")
            self.page.wait_for_selector("#coursesSource button:enabled")
            run.assert_called_once_with(["/usr/bin/open", self.vault], check=True)

    def test_failed_open_can_retry(self):
        self.page.evaluate("""() => {
            window.toast = (msg, ok) => { window.notice = {msg, ok}; };
            window.pywebview = {api: {pku_storage: async () => ({error: '文件夹不可用'})}};
            window.dispatchEvent(new Event('pywebviewready'));
        }""")
        self.source.locator("button").click()
        self.page.wait_for_function("window.notice?.ok === false")
        self.assertEqual(self.page.evaluate("window.notice.msg"), "文件夹不可用")
        self.assertTrue(self.source.locator("button").is_enabled())

    def test_web_and_cloud_do_not_offer_native_open(self):
        self.local = False
        self.page.evaluate("""async () => {
            window.pywebview = {api: {pku_storage: () => {throw Error('unexpected')}}};
            await (await import('/assets/js/hub.js')).loadCoursesHub();
        }""")
        self.assertEqual(self.source.locator("button").count(), 0)
        self.assertIn(self.vault, self.source.inner_text())
        self.page.evaluate("async () => (await import('/assets/js/hub.js')).loadCloudCourses()")
        self.assertEqual(self.source.inner_text(), "云端讲义")
        self.assertEqual(self.source.locator("button").count(), 0)
