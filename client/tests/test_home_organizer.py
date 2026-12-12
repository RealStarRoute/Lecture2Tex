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
        if not Path(browser).is_file():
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
                run = subprocess.run([browser, "--headless", "--disable-gpu", "--no-first-run",
                                  "--disable-background-networking", f"--user-data-dir={tmp}/profile",
                                  "--virtual-time-budget=19000", "--dump-dom", page.as_uri()+"#"+mode],
                                 capture_output=True, timeout=40, encoding="utf8", errors="replace")
                with self.subTest(mode=mode):
                    self.assertTrue("<title>PASS</title>" in run.stdout, run.stdout[:165] or run.stderr[-300:])
