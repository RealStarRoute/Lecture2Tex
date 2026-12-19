"""在无头浏览器中重放教学网首页的异步更新，无需登录。"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class HomeOrganizerTest(unittest.TestCase):
    def test_async_course_list(self):
        browser = os.getenv("CHROME_BIN") or shutil.which("chromium") or shutil.which("msedge")
        browser = browser or r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
        desktop = os.getenv("JIXUE_DESKTOP_PYTHON")
        if not desktop and not Path(browser).is_file():
            self.skipTest("需要 Chromium 或 Edge")
        src = (Path(__file__).resolve().parents[1] / "web/js/pku_bridge.js").read_text("utf8")
        organizer = src[src.index("function cleanHomeCourseName"):src.index("// ======================== 8.")]
        html = """<!doctype html><meta charset=utf-8><div class=collapsible></div><script>
        const host=document.querySelector('.collapsible'), errors=[];
        const row=n=>'<li><a href="?course_id=_'+n+'_1">课程'+n+'</a></li>';
        const list=()=>host.innerHTML='<ul class="courseListing">'+row(1)+'</ul>';
        const board=()=>document.getElementById('l2tHomeCourseBoard');
        const check=(ok,msg)=>{if(!ok)errors.push(msg)};
        const esc=String, absUrl=s=>s, parseCourseIdFromUrl=s=>s.split('=')[1];
        let api=null, calls=0;
        const waitPyApi=async()=>api;
        """ + organizer + """
        list();
        const ready=location.hash==='#ready';
        const connect=()=>{api={pku_get_home_layout:async()=>{
          if(++calls===1&&!ready)throw Error('temporary');
          return {categories:['其他'],course_category:{_1_1:'其他',_2_1:'其他'},
            replay_status:{_1_1:{checked_at:Date.now()},_2_1:{checked_at:Date.now()}}};
        }}};
        if(ready)connect(); else setTimeout(connect,200);
        watchHomeCourseOrganizer();
        setTimeout(()=>check(ready || host.querySelector('ul.courseListing').style.display!=='none','fallback'),250);
        setTimeout(()=>check(board()?.querySelector('[data-home-cid]'),'retry'),4000);
        setTimeout(()=>board()?.querySelector('[data-home-toggle-orig]')?.click(),4100);
        setTimeout(()=>{list()},4200);
        setTimeout(()=>check(board()?.querySelector('[data-home-cid]'),'replace'),5000);
        setTimeout(()=>host.querySelector('.courseListing').insertAdjacentHTML('beforeend',row(2)),5100);
        setTimeout(()=>check(document.querySelectorAll('[data-home-cid]').length===2,'append'),6000);
        setTimeout(()=>{
          const ul=host.querySelector('ul.courseListing');
          check(ul.style.display!=='none','keep-original');
          board()?.querySelector('[data-home-toggle-orig]')?.click();
          check(ul.style.display==='none','hide-original');
        },6200);
        setTimeout(()=>board()?.remove(),16500);
        setTimeout(()=>{
          check(document.querySelectorAll('#l2tHomeCourseBoard').length===1,'restore');
          check(document.querySelectorAll('[data-home-cid]').length===2,'rows');
          check(calls<10,'loop');
          document.title=errors.join(',')||'PASS';
        },18000);
        </script>"""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            page = Path(tmp) / "test.html"
            page.write_text(html, encoding="utf8")
            for mode in ("ready", "late"):
                url = page.as_uri()+"#"+mode
                if desktop:
                    # 学生版实际使用的 WebView2。独立进程和临时页面，避免依赖 Edge 的 stdout。
                    command = [desktop, "-Es", "-X", "utf8", "-c", _WEBVIEW_TEST, url]
                else:
                    command = [browser, "--headless=new", "--disable-gpu", "--no-first-run",
                               "--disable-background-networking", f"--user-data-dir={tmp}/profile-{mode}",
                               "--virtual-time-budget=19000", "--dump-dom", url]
                run = subprocess.run(command, capture_output=True, timeout=45, encoding="utf8", errors="replace")
                with self.subTest(mode=mode):
                    self.assertEqual(run.returncode, 0, run.stderr[-500:])
                    self.assertIn("<title>PASS</title>", run.stdout, run.stdout[:200] or run.stderr[-300:])


_WEBVIEW_TEST = """
import os, sys, time
os.environ["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] = (
    "--disable-background-timer-throttling --disable-renderer-backgrounding "
    "--disable-backgrounding-occluded-windows")
import webview
window = webview.create_window("首页测试", sys.argv[1], hidden=True)
def check():
    try:
        for _ in range(140):
            title = window.evaluate_js("document.title")
            if title:
                print("<title>" + title + "</title>", flush=True)
                break
            time.sleep(.2)
    finally:
        window.destroy()
webview.start(check, gui="edgechromium")
"""
