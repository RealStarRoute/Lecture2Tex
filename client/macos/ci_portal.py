"""在原生 WKWebView 用离线 Blackboard 页面检查门户布局和原生链接。"""
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import Mock, patch
import AppKit
import WebKit
from Foundation import NSDate, NSRunLoop, NSURL

HTML = """
<!doctype html><html><head>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">
<style>
body {margin:30px}
#globalNavPageNavArea, #topTabs, .tabWrapper-right {background:#333;height:60px}
.global-nav-bar-wrap {top:72px;position:absolute}
#quick_links_wrap {display:block}
#column1,#column2 {width:39%;margin-top:60px}
#column0 {width:300px}
</style></head><body>
<div id="globalNavPageNavArea"><div id="topTabs"><div class="tabWrapper-right"></div></div>
<div id="quick_links_wrap">link</div>
<div id="global-nav-bar-wrap" class="global-nav-bar-wrap">
<div class="global-nav-bar"><a id="global-nav-link" href="#notice">消息</a></div>
<div class="global-nav-bar logout"><a href="#exit" class="logout-link">退出</a></div>
</div></div>
<div id="globalNavPageContentArea"><div class="containerPortal">
<div id="column0"><div class="portlet"><h2>工具</h2></div></div>
<div id="column1"><div class="portlet"><h2>当前学期课程</h2><button>检测回放</button></div></div>
<div id="column2"> <div></div> </div>
</div></div></body></html>
"""

CHECK = """
(() => {
 const el = s => document.querySelector(s);
 const box = s => el(s).getBoundingClientRect();
 const bar = '#globalNavPageNavArea', capsule = '#l2tCapsuleBar';
 if (!el('#jxMacPortal') || !el(capsule)) return [location.href, !!el('#jxMacPortal'), !!el(capsule)];
 const results = [];
 const assert = (ok, id) => {if (!ok) results.push(id)};
 assert(box(bar).top === 0 && box(bar).height === 60, 'header');
 assert(getComputedStyle(el(bar)).backgroundColor === 'rgb(255, 255, 255)', 'background');
 assert(getComputedStyle(el(bar),'::before').backgroundImage.includes('data:image/svg+xml'), 'seal');
 assert(!box('#quick_links_wrap').width,'quicklink');
 assert(box(capsule).left>150 && box(capsule).bottom<60,'capsule');
 for (const id of ['#global-nav-link','.logout-link']) {
   const a=el(id), r=box(id);
   assert(r.left>box(capsule).right && r.top>=0 && r.bottom<=60,id+' placement');
   assert(getComputedStyle(a).backgroundImage.includes('data:image/svg+xml'),id+' icon');
   const at=document.elementFromPoint(r.x+r.width/2,r.y+r.height/2);
   assert(at && a.contains(at),id+' hit');
   let count=0;
   a.addEventListener('click',e=>{count++;e.preventDefault()},{once:true});
   if (at && a.contains(at)) at.click();
   assert(count===1,id+' click');
 }
 const left=box('#column0'), main=box('#column1'), right=box('#column2');
 assert(main.left>=left.right && main.top>=60,'overlap');
 assert(document.documentElement.scrollWidth<=innerWidth,'horizontal overflow');
 if (!el('#notice')) assert(innerWidth-main.right<=25,'unused space');
 else if (innerWidth>1150) assert(right.left>main.right && right.width>=250,'notice column');
 else assert(right.top>=main.bottom && right.width>=main.width-1,'stacking');
 return results;
})()
"""


def spin(seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(0.02))


def js(view, expr):
    done = []

    def answer(value, error):
        done.append((value, error))

    view.evaluateJavaScript_completionHandler_(expr, answer)
    for _ in range(200):
        spin(.03)
        if done:
            result, err = done[0]
            assert err is None, str(err)
            return result
    raise TimeoutError("WKWebView")


def test(root, home):
    sys.path.insert(0, str(root / "client/macos"))
    import mac_update
    manifest, package = Path("latest.json").read_bytes(), Path("mac-update.zip").read_bytes()
    with patch.object(mac_update, "_read", side_effect=[manifest, package]):
        active = mac_update.select(root, home, "https://example.invalid", sys.stdout)
    assert active.name == "20002"
    sys.path.insert(0, str(active / "client"))
    import launch_client
    from macos import desktop
    with patch.object(sys, "platform", "win32"):
        assert "jxMacPortal" not in launch_client._load_pku_scripts("http://127.0.0.1")[1]
    with patch.object(desktop, "install_script", return_value=True) as register:
        window = Mock()
        window.get_current_url.return_value = "http://127.0.0.1:1/"
        window.events.loaded = Mock()
        window.events.loaded.__iadd__ = lambda self, cb: (cb(), self)[1]
        launch_client._attach_pku_injector(window, "http://127.0.0.1:1")
    source = register.call_args.args[1]
    assert "jxMacPortal" in source and "__JX_SEAL__" not in source
    app = AppKit.NSApplication.sharedApplication()
    config = WebKit.WKWebViewConfiguration.alloc().init()
    script = WebKit.WKUserScript.alloc().initWithSource_injectionTime_forMainFrameOnly_(source, 0, False)
    config.userContentController().addUserScript_(script)
    view = WebKit.WKWebView.alloc().initWithFrame_configuration_(((0,0),(1470,923)),config)
    for url in (launch_client.PKU_HOME_URL, "https://course.pku.edu.cn/webapps/bb-course/test"):
        view.loadHTMLString_baseURL_(HTML, NSURL.URLWithString_(url))
        spin(2.5)
        if url != launch_client.PKU_HOME_URL:
            assert not js(view, "!!document.querySelector('#jxMacPortal')")
            continue
        for step in ("空侧栏", "异步公告", "窄窗口"):
            if step == "异步公告":
                js(view, """document.querySelector('#column2').innerHTML='<div id="notice">公告</div>'""")
            if step == "窄窗口":
                view.setFrameSize_((960, 640))
            spin(.6)
            errors = list(js(view, CHECK))
            print(step, errors, flush=True)
            assert not errors, errors
    mac_update.confirm(active)
    print("Mac 20002 首页布局与交互通过")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test(Path(sys.argv[1]).resolve(), Path(tmp))
