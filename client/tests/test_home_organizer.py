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
        organizer += src[src.index("function parseCourseIdFromUrl"):src.index("function parseAnnouncementsDoc")]
        organizer += src[src.index("function replayTotal"):src.index("async function syncSingleCourseDeep")]
        # file:// 测试页用课程站点的 origin 解析模拟响应，不发外部请求。
        organizer = organizer.replace("location.origin", "'https://course.pku.edu.cn'")
        html = """<!doctype html><meta charset=utf-8><h2>当前学期课程</h2><div class=collapsible></div>
        <h2>历史课程</h2><div id=old><ul class=courseListing><li><a href="?course_id=_3_1">旧课</a></li></ul></div><script>
        const host=document.querySelector('.collapsible'), errors=[];
        const row=n=>'<li><a href="?course_id=_'+n+'_1">课程'+n+'</a></li>';
        const list=()=>host.innerHTML='<ul class="courseListing">'+row(1)+'</ul>';
        const board=()=>document.getElementById('l2tHomeCourseBoard');
        const check=(ok,msg)=>{if(!ok)errors.push(msg)};
        const esc=String;
        // 教学网使用的旧 Array.from 仅复制元素，忽略 mapFn。
        const nativeFrom=Array.from;
        Array.from=items=>nativeFrom(items);
        const probes=new Set();
        const pageUrl='https://course.pku.edu.cn/videoList.action?course_id=_1_1';
        const makePage=(day,link)=>new DOMParser().parseFromString(
          '<table><tbody id=listContainer_databody><tr><td>2026-12-'+day+'第1-2节</td><td>2026-12-'+day+
          '</td><td>王立中</td><td><a href="playVideo.action?id='+day+'">观看</a></td></tr>'+
          '<tr><td>暂无数据</td></tr></tbody></table><div class=inventory_paging>'+link+'</div>','text/html');
        const fetchDoc=async url=>{
          if (url.includes('/webapps/')) {
            probes.add(new URL(url).searchParams.get('course_id'));
            if (url.includes('_2_1')) return {finalUrl:url,doc:new DOMParser().parseFromString(
              '<div id=listContainer>找不到条目。</div>', 'text/html')};
          }
          const first=url.includes('page=1');
          const link=first?'<a href="?course_id=_1_1&page=2">下一页</a>':'<a href="?course_id=_1_1&page=1">上一页</a>';
          return {finalUrl:url,doc:makePage(first?'17':'15',link)};
        };
        let paging=false;
        let api=null, calls=0;
        const waitPyApi=async()=>api;
        """ + organizer + """
        fetchAllReplayPages(pageUrl).then(r=>{
          paging=r.complete && r.videos.map(v=>v.date).join(',')==='2026-12-17,2026-12-15';
        });
        list();
        const ready=location.hash==='#ready';
        const connect=()=>{api={pku_get_home_layout:async()=>{
          if(++calls===1&&!ready)throw Error('temporary');
          return {categories:['其他'],course_category:{_1_1:'其他',_2_1:'其他'},
            replay_status:{}};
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
          check(paging,'rewind');
          check(probes.has('_1_1') && probes.has('_2_1'),'missing-probe');
          check(document.querySelector('#old ul').style.display!=='none','history-hidden');
          check(board()?.querySelectorAll('.l2t-replay-btn').length===1,'replay-count');
          check(board()?.querySelector('[data-home-cid="_1_1"] .l2t-replay-btn'),'wrong-replay');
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
