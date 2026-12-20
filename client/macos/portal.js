// WKWebView 的 document-start 早于教学网的样式表。只调整门户首页，不替换原链接和事件。
(() => {
  if (window !== window.top || location.origin !== 'https://course.pku.edu.cn' ||
      !/^\/webapps(?:\/portal\/.*|\/?)$/.test(location.pathname)) return;

  function install() {
    if (document.getElementById('jxMacPortal')) return;
    if (!document.querySelector('#globalNavPageNavArea, .containerPortal')) return;
    const style = document.createElement('style');
    style.id = 'jxMacPortal';
    const icon = path => 'url("data:image/svg+xml,' + encodeURIComponent(
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#333" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="' + path + '"/></svg>'
    ) + '")';
    const bell = icon('M5 10a7 7 0 0 1 14 0v5l2 3H3l2-3ZM10 21q2 2 4 0');
    const exit = icon('M12 2v9M7 5a9 9 0 1 0 10 0');
    style.textContent = `
      html:root body {margin:0!important;padding:0!important}
      html:root #globalNavPageNavArea {
        position:fixed!important;inset:0 0 auto!important;z-index:9990!important;
        display:flex!important;align-items:center!important;box-sizing:border-box!important;
        width:100%!important;height:60px!important;min-height:60px!important;
        margin:0!important;padding:0!important;background:#fff!important;
        border:0!important;border-bottom:1px solid #d4dce5!important;overflow:visible!important;
      }
      html:root #globalNavPageNavArea::before {
        content:"北京大学"!important;position:absolute;left:22px;top:0;z-index:1;
        display:flex!important;align-items:center;height:59px;padding-left:44px;
        font:700 19px "Songti SC",serif;letter-spacing:2px;color:#940b14;
        background:url(data:image/svg+xml;base64,__JX_SEAL__) left center/36px 36px no-repeat;
        cursor:pointer;white-space:nowrap;
      }
      html:root #topTabs, html:root .topTabs, html:root .tabWrapper-right {
        background:#fff!important;box-shadow:none!important;border:0!important;
      }
      html:root .global-nav-bar-wrap .global-nav-bar,
      html:root #globalNavPageNavArea #appTabList, html:root #global-nav-tools {
        background:transparent!important;border:none!important;box-shadow:none!important;
      }
      html:root #quick_links_wrap, html:root .brandingImgWrap, html:root #appTabList>tbody>tr,
      html:root #global-avatar, html:root #global-toggle-img {display:none!important}
      html:root #global-nav-bar-wrap, html:root .global-nav-bar-wrap {
        position:fixed!important;inset:0 14px auto auto!important;z-index:9992!important;
        display:flex!important;align-items:center;justify-content:flex-end;
        width:auto!important;height:59px!important;padding:0!important;margin:0!important;
        background:#fff!important;border:0!important;overflow:visible!important;
      }
      html:root .global-nav-bar-wrap .global-nav-bar {
        display:flex!important;align-items:center;height:59px!important;
        margin:0 3px!important;padding:0!important;background:transparent!important;
      }
      html:root #global-nav-link, html:root .global-nav-bar a.logout-link {
        display:block!important;position:relative!important;visibility:visible!important;
        width:34px!important;height:34px!important;box-sizing:border-box!important;
        padding:0!important;margin:0!important;opacity:1!important;color:transparent!important;
        border:0!important;border-radius:8px;overflow:hidden!important;
        background:transparent ${bell} center/23px no-repeat!important;
      }
      html:root .global-nav-bar a.logout-link {background-image:${exit}!important}
      html:root #global-nav-link:hover, html:root .global-nav-bar a.logout-link:hover {background-color:#f6eded!important}
      html:root #l2tCapsuleBar {top:30px!important;transform:translateY(-50%);right:156px!important}
      html:root #globalNavPageContentArea, html:root .containerPortal {
        box-sizing:border-box!important;max-width:none!important;width:100%!important;
        padding:0!important;margin:0!important;float:none!important;
      }
      html:root .containerPortal {
        --rail:min(23vw,300px);display:flex!important;align-items:flex-start;
        gap:18px;padding:78px 20px 24px calc(var(--rail) + 20px)!important;
      }
      html:root .containerPortal #column0 {
        position:fixed!important;inset:60px auto 0 0!important;box-sizing:border-box;
        margin:0!important;width:var(--rail)!important;height:auto!important;overflow:auto;
      }
      html:root .containerPortal:not(:has(#column0)) {padding-left:20px!important}
      html:root .containerPortal :is(#column1,#column2) {
        box-sizing:border-box;min-width:0!important;width:auto!important;max-width:none!important;
        margin:0!important;padding:0!important;float:none!important;flex:1 1 0!important;
      }
      html:root .containerPortal #column2 {flex:0 1 clamp(260px,29%,440px)!important}
      html:root .containerPortal #column2:is(:empty,[data-jx-empty]) {display:none!important}
      html:root .containerPortal :is(#column1,#column2) .portlet {
        box-sizing:border-box;width:100%!important;max-width:none!important;margin:0 0 18px!important;
      }
      @media (max-width:1150px) {
        html:root .containerPortal {flex-direction:column!important;gap:0}
        html:root .containerPortal :is(#column1,#column2) {width:100%!important;flex:auto!important}
      }
    `;
    (document.head || document.documentElement).appendChild(style);
    // 空的占位列不挤占课程区。公告、组织等模块异步插入后恢复原位。
    const portal = document.querySelector('.containerPortal');
    if (!portal) return;
    const fit = () => {
      const side = portal.querySelector('#column2');
      if (side) side.toggleAttribute('data-jx-empty', !side.textContent.trim() &&
        !side.querySelector('img,iframe,input,button,video,canvas'));
    };
    fit();
    new MutationObserver(fit).observe(portal, {childList:true, subtree:true, characterData:true});
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', install, {once:true});
  else install();
})();
