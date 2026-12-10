// Keep Blackboard's native privacy notice usable alongside PKU-Art page layouts.
// This changes presentation only: acceptance remains an explicit user action.
(function () {
  'use strict';
  if (window.__L2T_PKU_DIALOGS_LOADED__) return;
  window.__L2T_PKU_DIALOGS_LOADED__ = true;
  const marker = 'l2t-privacy-dialog';
  const css = `
    body .${marker} {
      position:fixed!important; inset:auto!important;
      top:50%!important; left:50%!important;
      transform:translate(-50%,-50%)!important; margin:0!important;
      width:min(720px,calc(100vw - 32px))!important;
      max-width:calc(100vw - 32px)!important;
      min-height:0!important; height:auto!important;
      max-height:calc(100vh - 32px)!important;
      display:flex!important; flex-direction:column!important;
      box-sizing:border-box!important; overflow:auto!important;
      z-index:100010!important; background:#fff!important; color:#202124!important;
      border-radius:10px!important; padding:16px!important;
      box-shadow:0 12px 48px #0004!important;
    }
    body .${marker} div {
      min-height:0!important; height:auto!important;
      box-sizing:border-box!important;
    }
    body .${marker} .consent-message,
    body .${marker} .lb-content,
    body .${marker} .ui-dialog-content {
      flex:1 1 auto!important; min-height:0!important;
      max-height:calc(100vh - 180px)!important;
      overflow:auto!important; padding:8px!important;
    }
    body .${marker} .consent-title,
    body .${marker} .consent-footer,
    body .${marker} .lb-header,
    body .${marker} .lb-footer,
    body .${marker} .ui-dialog-titlebar,
    body .${marker} .ui-dialog-buttonpane {
      flex:0 0 auto!important; min-height:0!important;
    }
  `;
  let queued = false;
  function repair() {
    queued = false;
    if (!document.documentElement) return;
    if (!document.getElementById('l2t-privacy-dialog-style')) {
      const style = document.createElement('style');
      style.id = 'l2t-privacy-dialog-style'; style.textContent = css;
      (document.head || document.documentElement).appendChild(style);
    }
    // The Blackboard lightbox shell is a full-screen layer, not the consent card.
    // Its CookieConsent content embeds another #content/#containerdiv tree.
    // Center only the innermost semantic dialog, never its full-screen ancestors.
    for (const dialog of document.querySelectorAll('[role="dialog"], .ui-dialog')) {
      if (dialog.querySelector('[role="dialog"]')) {
        dialog.classList.remove(marker);
        continue;
      }
      if (dialog.classList.contains(marker) || !dialog.getClientRects().length) continue;
      const text = dialog.textContent || '';
      if (/(隐私|privacy)/i.test(text) && /cookie/i.test(text) && /(条款|terms)/i.test(text)) {
        dialog.classList.add(marker);
      }
    }
  }
  function schedule() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(repair);
  }
  const observer = new MutationObserver(schedule);
  observer.observe(document, {
    childList:true, subtree:true, characterData:true,
    attributes:true, attributeFilter:['class','style','hidden']
  });
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', repair, {once:true});
  }
  repair();
})();
