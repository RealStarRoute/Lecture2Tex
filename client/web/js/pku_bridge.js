// Lecture2Tex (记学) × PKU-Art 桌面内置浏览器桥接脚本
// 运行在 pywebview (Edge WebView2) 注入上下文中：
// 1. 为 PKU-Art 提供 GM_* 兼容层
// 2. 在教学网右上角注入「记学工作台 / 设置 / 用量」快捷胶囊与抽屉
// 3. 登录后静默爬取全部课程元数据（实录列表 / 通知 / 作业 / 课件目录）
// 4. 在「课堂实录」(videoList.action) 右侧原地接管为记学课程讲义卡片界面
// 5. 在 onlineroomse.pku.edu.cn/player 捕获视频流直链与 JWT 供后台下载生成 PDF
(function () {
  'use strict';
  if (window.__L2T_PKU_BRIDGE_LOADED__) return;
  window.__L2T_PKU_BRIDGE_LOADED__ = true;

  const LOCAL_BASE = window.__L2T_LOCAL_BASE__ || 'http://127.0.0.1:8322';
  const HOST = location.hostname || '';
  const HREF = location.href || '';

  // ======================== 1. GM_* Polyfill ========================
  if (typeof window.GM_getValue !== 'function') {
    window.GM_getValue = function (key, defVal) {
      try {
        const v = localStorage.getItem('__pku_art_gm_' + key);
        return v === null ? defVal : JSON.parse(v);
      } catch (_) {
        return defVal;
      }
    };
  }
  if (typeof window.GM_setValue !== 'function') {
    window.GM_setValue = function (key, val) {
      try {
        localStorage.setItem('__pku_art_gm_' + key, JSON.stringify(val));
      } catch (_) {}
    };
  }
  if (typeof window.GM_addValueChangeListener !== 'function') {
    window.GM_addValueChangeListener = function () { return 0; };
  }
  if (typeof window.GM_setClipboard !== 'function') {
    window.GM_setClipboard = function (text) {
      try { navigator.clipboard?.writeText(String(text || '')); } catch (_) {}
    };
  }
  if (typeof window.GM_download !== 'function') {
    window.GM_download = function (opts) {
      const url = typeof opts === 'string' ? opts : opts?.url;
      if (url) window.open(url, '_blank');
      if (opts && typeof opts.onload === 'function') opts.onload();
    };
  }

  function pyApi() {
    return (window.pywebview && window.pywebview.api) ? window.pywebview.api : null;
  }

  async function waitPyApi(timeoutMs = 5000) {
    const t0 = Date.now();
    while (!pyApi() && Date.now() - t0 < timeoutMs) {
      await new Promise(r => setTimeout(r, 80));
    }
    return pyApi();
  }

  // ======================== 2. onlineroomse 视频流捕获 ========================
  if (/onlineroomse\.pku\.edu\.cn\/player/i.test(HREF)) {
    const origSetHeader = XMLHttpRequest.prototype.setRequestHeader;
    const origSend = XMLHttpRequest.prototype.send;
    const hdrMap = new WeakMap();
    let captured = null;

    XMLHttpRequest.prototype.setRequestHeader = function (k, v) {
      let m = hdrMap.get(this);
      if (!m) { m = new Map(); hdrMap.set(this, m); }
      m.set(String(k).toLowerCase(), String(v));
      return origSetHeader.apply(this, arguments);
    };

    XMLHttpRequest.prototype.send = function () {
      this.addEventListener('load', async function () {
        if (!this.responseURL || !this.responseURL.includes('get-sub-info-by-auth-data')) return;
        try {
          const auth = (hdrMap.get(this)?.get('authorization') || '').replace(/^Bearer\s+/i, '').trim();
          const data = JSON.parse(this.responseText || '{}');
          const item = data?.list?.[0];
          if (!item || !item.sub_content) return;
          const film = JSON.parse(item.sub_content);
          const pb = film.save_playback || {};
          const contents = pb.contents;
          const first = Array.isArray(contents) ? (contents[0]?.preview || contents[0]) : contents;
          const streamUrl = typeof first === 'string' ? first : '';
          if (!streamUrl) return;
          const isHls = pb.is_m3u8 === 'yes' || /\.m3u8(?:$|\?)/i.test(streamUrl);
          captured = {
            stream_url: streamUrl,
            jwt: auth,
            is_hls: isHls,
            course_name: item.title || '',
            sub_title: item.sub_title || '',
            lecturer_name: item.lecturer_name || '',
          };
          const api = await waitPyApi(3000);
          if (api && typeof api.pku_stream_captured === 'function') {
            api.pku_stream_captured(captured);
          }
          injectPlayerGenButton(captured);
        } catch (err) {
          console.warn('[L2T] stream parse error:', err);
        }
      });
      return origSend.apply(this, arguments);
    };

    function injectPlayerGenButton(info) {
      const tryMount = setInterval(() => {
        const footer = document.querySelector('.course-info__wrap .course-info__footer');
        if (!footer || document.getElementById('l2tPlayerGenBtn')) {
          if (document.getElementById('l2tPlayerGenBtn')) clearInterval(tryMount);
          return;
        }
        clearInterval(tryMount);
        const btn = document.createElement('button');
        btn.id = 'l2tPlayerGenBtn';
        btn.type = 'button';
        btn.textContent = '⚡ 一键生成讲义 PDF';
        btn.style.cssText = 'margin-left:10px;padding:6px 14px;border:none;border-radius:8px;background:#8c1d24;color:#fff;font-weight:600;cursor:pointer;font-size:13px;';
        btn.addEventListener('click', async () => {
          btn.disabled = true;
          btn.textContent = '⏳ 已提交后台下载生成…';
          const api = await waitPyApi(3000);
          if (api && typeof api.pku_stream_captured === 'function') {
            await api.pku_stream_captured({ ...info, trigger_direct: true });
          }
        });
        footer.appendChild(btn);
      }, 600);
      setTimeout(() => clearInterval(tryMount), 15000);
    }
    return;
  }

  if (!/course\.pku\.edu\.cn$/i.test(HOST)) return;

  // ======================== 3. 顶部「记学工作台」胶囊 + 滑出抽屉 ========================
  function mountTopCapsule() {
    if (document.getElementById('l2tCapsuleBar')) return;
    const style = document.createElement('style');
    style.textContent = `
      #l2tCapsuleBar{position:fixed;top:12px;right:156px;z-index:99990;display:flex;align-items:center;gap:6px;
        background:#fff;border:1px solid #d6d2cc;border-radius:999px;padding:4px 10px;box-shadow:0 4px 14px rgba(0,0,0,.08);
        font-family:-apple-system,'PingFang SC','Microsoft YaHei',sans-serif;font-size:12.5px}
      #l2tCapsuleBar button{border:none;background:transparent;color:#333;padding:4px 9px;border-radius:999px;cursor:pointer;font-weight:600;font-size:12px}
      #l2tCapsuleBar button:hover{background:#f7f1ee;color:#8c1d24}
      #l2tCapsuleBar .l2t-brand{background:#8c1d24;color:#fff!important}
      #l2tCapsuleBar .l2t-brand:hover{background:#a3252c;color:#fff!important}
      #l2tDrawerMask{position:fixed;inset:0;background:rgba(15,20,30,.36);z-index:99995;display:none}
      #l2tDrawer{position:fixed;top:0;right:0;width:min(1140px,92vw);height:100vh;background:#faf8f5;
        box-shadow:-12px 0 36px rgba(0,0,0,.18);z-index:99996;display:none;flex-direction:column}
      #l2tDrawerHead{display:flex;align-items:center;gap:10px;padding:10px 16px;background:#fff;border-bottom:1px solid #e5e2dc}
      #l2tDrawerHead strong{color:#8c1d24;font-size:15px}
      #l2tDrawerHead button{border:1px solid #d6d2cc;background:#fff;border-radius:7px;padding:4px 10px;cursor:pointer;font-size:12.5px}
      #l2tDrawerHead button:hover{border-color:#8c1d24;color:#8c1d24}
      #l2tDrawerFrame{flex:1;width:100%;border:none;background:#faf8f5}
    `;
    document.head.appendChild(style);

    const bar = document.createElement('div');
    bar.id = 'l2tCapsuleBar';
    bar.innerHTML = `
      <button type="button" class="l2t-brand" data-l2t-route="#/courses">记学 · 全部讲义</button>
      <button type="button" data-l2t-route="#/workspace">🎬 本地加工</button>
      <button type="button" data-l2t-route="#/usage">📊 用量</button>
      <button type="button" data-l2t-settings="1">⚙ 设置</button>
    `;
    document.body.appendChild(bar);

    const mask = document.createElement('div');
    mask.id = 'l2tDrawerMask';
    const drawer = document.createElement('div');
    drawer.id = 'l2tDrawer';
    drawer.innerHTML = `
      <div id="l2tDrawerHead">
        <strong>记学 (Lecture2Tex) 工作台</strong>
        <button type="button" data-l2t-route="#/courses">📚 全部讲义</button>
        <button type="button" data-l2t-route="#/cheatsheet">📑 速查卡</button>
        <button type="button" data-l2t-route="#/exam-map">🔥 真题热力图</button>
        <button type="button" data-l2t-route="#/workspace">🎬 视频加工</button>
        <button type="button" data-l2t-route="#/usage">📊 用量看板</button>
        <button type="button" id="l2tDrawerClose" style="margin-left:auto">✕ 返回教学网</button>
      </div>
      <iframe id="l2tDrawerFrame" src="about:blank"></iframe>
    `;
    document.body.appendChild(mask);
    document.body.appendChild(drawer);

    const openDrawer = (hash, openSettings = false) => {
      mask.style.display = 'block';
      drawer.style.display = 'flex';
      const frame = document.getElementById('l2tDrawerFrame');
      const targetUrl = `${LOCAL_BASE}/index.html${hash || '#/courses'}`;
      if (frame.src !== targetUrl) frame.src = targetUrl;
      if (openSettings) {
        setTimeout(() => {
          try { frame.contentWindow?.openSettings?.(); } catch (_) {}
        }, 450);
      }
    };
    const closeDrawer = () => {
      mask.style.display = 'none';
      drawer.style.display = 'none';
    };

    mask.addEventListener('click', closeDrawer);
    document.getElementById('l2tDrawerClose')?.addEventListener('click', closeDrawer);
    document.addEventListener('click', (e) => {
      const rBtn = e.target.closest('[data-l2t-route]');
      if (rBtn) { e.preventDefault(); openDrawer(rBtn.dataset.l2tRoute, false); return; }
      const sBtn = e.target.closest('[data-l2t-settings]');
      if (sBtn) { e.preventDefault(); openDrawer('#/workspace', true); }
    });
  }

  // ======================== 4. 教学网元数据爬虫（全量静默同步） ========================
  function parseCourseIdFromUrl(u) {
    try {
      const m = String(u || '').match(/[?&]course_id=([^&]+)/i);
      return m ? decodeURIComponent(m[1]) : '';
    } catch (_) {
      return '';
    }
  }

  function absUrl(href) {
    try { return new URL(href, location.origin).href; } catch (_) { return href || ''; }
  }

  function parseVideoListDoc(doc) {
    const videos = [];
    const rows = doc.querySelectorAll('#listContainer_databody > tr, table.inventory tbody > tr');
    rows.forEach((tr, idx) => {
      const cells = Array.from(tr.querySelectorAll('td, th')).map(c => c.textContent.trim().replace(/\s+/g, ' '));
      const a = tr.querySelector('a[href*="playVideo"], a[href*="video"], a');
      const title = cells[0] || '';
      if (!title || title === '名称') return;
      const playUrl = a ? absUrl(a.getAttribute('href') || '') : '';
      const vidMatch = playUrl.match(/(?:videoId|id|sub_id|courseVideoId)=([^&]+)/i);
      videos.push({
        video_id: vidMatch ? vidMatch[1] : `row_${idx}_${title.slice(0, 24)}`,
        title,
        date: cells[1] || '',
        teacher: cells[2] || '',
        play_url: playUrl,
      });
    });
    return videos;
  }

  function parseAnnouncementsDoc(doc) {
    const out = [];
    doc.querySelectorAll('#announcementList > li').forEach(li => {
      const title = li.querySelector('h3')?.textContent.trim() || '';
      const date = li.querySelector('.announcementInfo')?.textContent.trim().replace(/\s+/g, ' ').slice(0, 40) || '';
      const summary = li.querySelector('.details')?.textContent.trim().replace(/\s+/g, ' ').slice(0, 140) || '';
      if (title) out.push({ title, date, summary });
    });
    return out;
  }

  function parseMaterialsDoc(doc) {
    const out = [];
    const seen = new Set();
    doc.querySelectorAll('#content_listContainer a[href]').forEach(a => {
      const href = a.getAttribute('href') || '';
      if (!href || href.startsWith('#') || href.startsWith('javascript:')) return;
      const name = a.textContent.trim().replace(/\s+/g, ' ');
      if (!name || name.length > 140) return;
      const url = absUrl(href);
      if (seen.has(url)) return;
      seen.add(url);
      if (href.includes('/bbcswebdav/') || href.includes('listContent') || /\.(pdf|ppt|pptx|doc|docx|zip|rar|tex)$/i.test(name)) {
        out.push({ name, url });
      }
    });
    return out;
  }

  function parseAssignmentsDoc(doc) {
    const out = [];
    doc.querySelectorAll('#content_listContainer > li').forEach(li => {
      const a = li.querySelector('h3 a[href], .item a[href]');
      const title = (a?.textContent || li.querySelector('h3')?.textContent || '').trim().replace(/\s+/g, ' ');
      if (!title) return;
      const url = a ? absUrl(a.getAttribute('href') || '') : '';
      const txt = li.textContent || '';
      const dueM = txt.match(/(?:截止|到期|Due)[^0-9]{0,6}(\d{4}[-/年]\d{1,2}[-/月]\d{1,2}[^\n]{0,12})/i);
      out.push({ title, url, due: dueM ? dueM[1].trim() : '' });
    });
    return out;
  }

  async function fetchDoc(url) {
    const r = await fetch(url, { credentials: 'include' });
    if (!r.ok) return null;
    const html = await r.text();
    return new DOMParser().parseFromString(html, 'text/html');
  }

  async function syncSingleCourseDeep(cid, rawName, navLinks) {
    const api = await waitPyApi(4000);
    if (!api || typeof api.pku_sync_course !== 'function') return;
    const payload = { raw_name: rawName, nav_links: navLinks };

    // 1. 课堂实录
    try {
      const vDoc = await fetchDoc(`${location.origin}/webapps/bb-streammedia-hqy-BBLEARN/videoList.action?course_id=${encodeURIComponent(cid)}&mode=view`);
      if (vDoc) {
        const videos = parseVideoListDoc(vDoc);
        if (videos.length) payload.videos = videos;
      }
    } catch (_) {}

    // 2. 从左侧导航按名称抓取通知 / 作业 / 教参课件
    for (const ln of (navLinks || [])) {
      const t = ln.title || '';
      if (!ln.url) continue;
      try {
        if (/通知|公告/.test(t) && !payload.announcements) {
          const d = await fetchDoc(ln.url);
          if (d) payload.announcements = parseAnnouncementsDoc(d);
        } else if (/作业/.test(t) && !payload.assignments) {
          const d = await fetchDoc(ln.url);
          if (d) payload.assignments = parseAssignmentsDoc(d);
        } else if (/教参|课件|讲义|资料|教学内容/.test(t) && !payload.materials) {
          const d = await fetchDoc(ln.url);
          if (d) payload.materials = parseMaterialsDoc(d);
        }
      } catch (_) {}
    }

    await api.pku_sync_course(cid, payload);
    const frame = document.getElementById('l2tCourseFrame');
    if (frame?.contentWindow) {
      frame.contentWindow.postMessage({ type: 'l2t:course_synced', course_id: cid }, '*');
    }
  }

  async function crawlHomeCourses() {
    const api = await waitPyApi(4000);
    if (!api || typeof api.pku_sync_courses !== 'function') return;
    const links = document.querySelectorAll('a[href*="course_id="], a[href*="launcher?type=Course"]');
    const map = new Map();
    links.forEach(a => {
      const href = absUrl(a.getAttribute('href') || '');
      const cid = parseCourseIdFromUrl(href) || (href.match(/[?&]id=([^&]+)/i)?.[1] || '');
      const name = a.textContent.trim().replace(/\s+/g, ' ');
      if (cid && name && name.length >= 2 && !map.has(cid)) {
        map.set(cid, { pku_course_id: cid, raw_name: name, url: href });
      }
    });
    const list = Array.from(map.values());
    if (!list.length) return;
    await api.pku_sync_courses(list);

    // 静默后台逐课增量同步（每个会话只全量跑一次）
    if (sessionStorage.getItem('__l2t_home_crawled__')) return;
    sessionStorage.setItem('__l2t_home_crawled__', '1');
    for (const c of list.slice(0, 16)) {
      try {
        const cDoc = await fetchDoc(c.url);
        const navLinks = cDoc ? Array.from(cDoc.querySelectorAll('#courseMenuPalette_contents a[href]')).map(a => ({
          title: a.textContent.trim(),
          url: absUrl(a.getAttribute('href') || ''),
        })) : [];
        await syncSingleCourseDeep(c.pku_course_id, c.raw_name, navLinks);
        await new Promise(r => setTimeout(r, 350));
      } catch (_) {}
    }
  }

  // ======================== 5. 「课堂实录」右侧原地接管 ========================
  async function takeoverVideoListPage() {
    if (!/videoList\.action/i.test(HREF)) return;
    const cid = parseCourseIdFromUrl(HREF);
    if (!cid) return;

    const rawName = (
      document.querySelector('#breadcrumbs .coursePath a, #courseMenuPalette_paletteTitleHeading a')?.textContent ||
      document.title.replace(/^课堂实录\s*[-–—]\s*/, '') ||
      cid
    ).trim();
    const navLinks = Array.from(document.querySelectorAll('#courseMenuPalette_contents a[href]')).map(a => ({
      title: a.textContent.trim(),
      url: absUrl(a.getAttribute('href') || ''),
    }));
    const videos = parseVideoListDoc(document);

    const api = await waitPyApi(4000);
    if (api && typeof api.pku_sync_course === 'function') {
      await api.pku_sync_course(cid, { raw_name: rawName, videos, nav_links: navLinks });
    }

    // 保留左侧栏，原地替换右侧 #containerdiv 为记学课程讲义面板
    const contentPanel = document.querySelector('#contentPanel') || document.querySelector('#content');
    const origContainer = document.querySelector('#containerdiv') || document.querySelector('#listContainer');
    if (!contentPanel || document.getElementById('l2tCourseFrame')) return;

    if (origContainer) origContainer.style.display = 'none';
    const titleBar = document.querySelector('#pageTitleDiv');
    if (titleBar) titleBar.style.display = 'none';

    const iframe = document.createElement('iframe');
    iframe.id = 'l2tCourseFrame';
    iframe.src = `${LOCAL_BASE}/pku_course.html?course_id=${encodeURIComponent(cid)}`;
    iframe.style.cssText = 'width:100%;min-height:calc(100vh - 150px);border:none;border-radius:12px;background:transparent;display:block;';
    contentPanel.appendChild(iframe);

    // 后台继续补齐本课的通知 / 作业 / 课件
    syncSingleCourseDeep(cid, rawName, navLinks).catch(() => {});

    // 处理嵌入页面发出的指令
    window.addEventListener('message', async (e) => {
      const msg = e.data || {};
      if (msg.type === 'l2t:toggle_orig_table') {
        if (origContainer) {
          const showingOrig = origContainer.style.display !== 'none';
          origContainer.style.display = showingOrig ? 'none' : '';
          iframe.style.minHeight = showingOrig ? 'calc(100vh - 150px)' : '420px';
        }
        return;
      }
      if (msg.type === 'l2t:open_url' && msg.url) {
        window.open(msg.url, '_blank');
        return;
      }
      if (msg.type === 'l2t:capture_and_generate') {
        try {
          const playUrl = msg.play_url;
          if (!playUrl) throw new Error('该实录缺少播放链接');
          // 先拉取 playVideo.action 解析 onlineroomse 播放器地址
          const html = await (await fetch(playUrl, { credentials: 'include' })).text();
          const m = html.match(/https?:\/\/onlineroomse\.pku\.edu\.cn\/player[^"'<\s]+/i);
          const playerUrl = m ? m[0].replace(/&amp;/g, '&') : playUrl;
          const a = await waitPyApi(3000);
          if (!a || typeof a.pku_capture_stream !== 'function') {
            throw new Error('桌面桥接未就绪');
          }
          const res = await a.pku_capture_stream(playerUrl, {
            pku_course_id: msg.pku_course_id,
            video_id: msg.video_id,
            title: msg.title,
            date: msg.date,
            teacher: msg.teacher,
            play_url: playUrl,
          });
          if (res && res.ok) {
            iframe.contentWindow?.postMessage({ type: 'l2t:capture_started', video_id: msg.video_id, msg: res.msg }, '*');
          } else {
            iframe.contentWindow?.postMessage({ type: 'l2t:capture_failed', video_id: msg.video_id, error: (res && res.error) || '解析超时' }, '*');
          }
        } catch (err) {
          iframe.contentWindow?.postMessage({ type: 'l2t:capture_failed', video_id: msg.video_id, error: String(err.message || err) }, '*');
        }
      }
    });
  }

  function boot() {
    mountTopCapsule();
    if (/videoList\.action/i.test(HREF)) {
      takeoverVideoListPage();
    } else if (/portal\/execute\/tabs/i.test(HREF) || location.pathname === '/' || /tabAction/i.test(HREF)) {
      setTimeout(crawlHomeCourses, 900);
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
