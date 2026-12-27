// Lecture2Tex (记学) × PKU-Art 桌面内置浏览器桥接脚本
// 直接通过 pywebview.api 原生桥接渲染，彻底规避 HTTPS->127.0.0.1 iframe 拦截：
// 1. 为 PKU-Art 提供 GM_* 兼容层
// 2. 教学网右上角注入「记学工作台 / 本地加工 / 用量 / 设置」快捷胶囊
// 3. 登录后静默爬取全部课程元数据（实录列表 / 通知 / 作业 / 课件目录）
// 4. 在「课堂实录」(videoList.action) 保留左侧栏，右侧原生 DOM 原地渲染记学课程讲义卡片界面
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
      } catch (_) { return defVal; }
    };
  }
  if (typeof window.GM_setValue !== 'function') {
    window.GM_setValue = function (key, val) {
      try { localStorage.setItem('__pku_art_gm_' + key, JSON.stringify(val)); } catch (_) {}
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

  function esc(s) {
    return String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;')
      .replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }

  function pyApi() {
    return (window.pywebview && window.pywebview.api) ? window.pywebview.api : null;
  }

  function waitPyApi(timeoutMs = 5000) {
    const cur = pyApi();
    if (cur) return Promise.resolve(cur);
    return new Promise((resolve) => {
      let done = false;
      const finish = (v) => { if (!done) { done = true; clearInterval(iv); clearTimeout(to); resolve(v); } };
      window.addEventListener('pywebviewready', () => finish(pyApi()), { once: true });
      const iv = setInterval(() => { const a = pyApi(); if (a) finish(a); }, 30);
      const to = setTimeout(() => finish(pyApi()), timeoutMs);
    });
  }

  function showToast(msg, duration = 3600) {
    let el = document.getElementById('l2tBridgeToast');
    if (!el) {
      el = document.createElement('div');
      el.id = 'l2tBridgeToast';
      el.style.cssText = 'position:fixed;bottom:24px;left:50%;transform:translateX(-50%);z-index:99999;' +
        'background:#1f2329;color:#fff;padding:10px 18px;border-radius:10px;font-size:13px;' +
        'box-shadow:0 8px 24px rgba(0,0,0,.22);max-width:80vw;transition:opacity .2s;';
      document.body.appendChild(el);
    }
    el.textContent = msg;
    el.style.opacity = '1';
    el.style.display = 'block';
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => { el.style.opacity = '0'; setTimeout(() => { el.style.display = 'none'; }, 220); }, duration);
  }

  const courseOrigin = 'https://course.pku.edu.cn';
  const returnMessage = '__l2t_return_to_videolist__';

  const replayCourseKey = '__l2t_replay_course_id__';

  function replayCourseId(href) {
    try {
      const url = new URL(href);
      if (url.origin === courseOrigin && /\/videoList\.action$/i.test(url.pathname)) {
        return parseCourseIdFromUrl(url.href);
      }
    } catch (_) {}
    return '';
  }

  // 只在顶层导航。播放页经常只有视频编号，桌面桥接也可能尚未就绪。
  async function returnToVideoList() {
    const home = courseOrigin + '/webapps/portal/execute/tabs/tabAction?tab_tab_group_id=_1_1';
    let cid = location.origin === courseOrigin && new URL(HREF).searchParams.get('course_id');
    if (!cid) cid = replayCourseId(document.referrer);
    if (!cid && location.origin === courseOrigin) {
      try { cid = sessionStorage.getItem(replayCourseKey); } catch (_) {}
    }
    if (cid) {
      return location.replace(courseOrigin + '/webapps/bb-streammedia-hqy-BBLEARN/videoList.action?course_id=' +
        encodeURIComponent(cid) + '&mode=view');
    }
    try {
      const api = await waitPyApi(1000);
      const saved = new URL(await api?.pku_get_last_videolist?.());
      if (saved.origin === courseOrigin && saved.pathname.endsWith('/videoList.action') &&
          saved.searchParams.get('course_id')) {
        return location.replace(saved.href);
      }
    } catch (_) {}
    location.replace(home);
  }

  // ======================== 2. onlineroomse 视频流捕获 ========================
  if (/onlineroomse\.pku\.edu\.cn\/player/i.test(HREF)) {
    // 禁止 PKU-Art 在播放器页 3 秒后触发强制整页重载循环，消除原视频加载卡顿
    try { sessionStorage.setItem('PKU_ART_DIRECT_DOWNLOAD_RELOAD_ATTEMPTS', '3'); } catch (_) {}

    const mountPlayerBack = () => {
      if (document.getElementById('l2tPlayerBackBtn') || !document.body) return;
      const b = document.createElement('button');
      b.id = 'l2tPlayerBackBtn';
      b.type = 'button';
      b.textContent = '← 返回课堂实录';
      b.style.cssText = 'position:fixed;top:12px;left:16px;z-index:99999;padding:6px 14px;border:1px solid #d6d2cc;' +
        'border-radius:999px;background:#fff;color:#8c1d24;font-weight:700;font-size:12.5px;cursor:pointer;box-shadow:0 4px 12px rgba(0,0,0,.12);';
      b.addEventListener('click', async () => {
        b.disabled = true;
        b.textContent = '返回中…';
        if (window === window.top) return returnToVideoList();
        window.top.postMessage({ type: returnMessage }, courseOrigin);
        setTimeout(() => {
          b.disabled = false;
          b.textContent = '← 返回课堂实录';
        }, 2500);
      });
      document.body.appendChild(b);
    };
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mountPlayerBack);
    else mountPlayerBack();

    const origFetch = typeof window.fetch === 'function' ? window.fetch.bind(window) : null;
    const reportedStreams = new Set();

    const u8ToBase64 = (buf) => {
      const bytes = new Uint8Array(buf);
      let bin = '';
      for (let i = 0; i < bytes.length; i += 0x8000) {
        bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
      }
      return btoa(bin);
    };

    const fetchWithFallback = async (url, responseType, opts = {}) => {
      if (!origFetch) throw new Error('浏览器不支持 fetch');
      const { preferCredentials = 'include', jwt = '', maxAttempts = 3 } = opts;
      const modes = preferCredentials === 'include'
        ? [
            { credentials: 'include' },
            ...(jwt ? [{ credentials: 'include', headers: { Authorization: `Bearer ${jwt}` } }] : []),
            { credentials: 'omit' },
            ...(jwt ? [{ credentials: 'omit', headers: { Authorization: `Bearer ${jwt}` } }] : []),
          ]
        : [
            { credentials: 'omit' },
            { credentials: 'include' },
            ...(jwt ? [{ credentials: 'include', headers: { Authorization: `Bearer ${jwt}` } }] : []),
          ];
      let lastErr = null;
      for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
        for (const mode of modes) {
          try {
            const resp = await origFetch(url, mode);
            if (!resp.ok) {
              lastErr = new Error(`HTTP ${resp.status} ${resp.statusText}`);
              continue;
            }
            const data = responseType === 'text' ? await resp.text() : await resp.arrayBuffer();
            return { data, finalUrl: resp.url || url };
          } catch (e) {
            lastErr = e;
          }
        }
        if (attempt + 1 < maxAttempts) {
          await new Promise((r) => setTimeout(r, 250 * (attempt + 1)));
        }
      }
      throw lastErr || new Error(`获取资源失败：${url}`);
    };

    const prefetchHlsPayload = async (streamUrl, jwt) => {
      // 复用浏览器 .pku.edu.cn Cookie 预取 m3u8 清单与 16 字节 AES-128 密钥，
      // 彻底解决宿主机 Python 请求 harpocrates 密钥接口返回 401 UNAUTHORIZED 的问题。
      let curUrl = streamUrl;
      let plText = '';
      for (let depth = 0; depth < 4; depth += 1) {
        const res = await fetchWithFallback(curUrl, 'text', { preferCredentials: 'omit', jwt, maxAttempts: 2 });
        plText = String(res.data || '');
        curUrl = res.finalUrl || curUrl;
        if (!plText.includes('#EXT-X-STREAM-INF')) break;
        const lines = plText.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
        const variants = [];
        for (let i = 0; i < lines.length; i += 1) {
          if (!lines[i].startsWith('#EXT-X-STREAM-INF')) continue;
          const bwM = lines[i].match(/BANDWIDTH=(\d+)/i);
          const nextUri = lines.slice(i + 1).find((l) => !l.startsWith('#'));
          if (nextUri) {
            variants.push({ bw: bwM ? Number(bwM[1]) : 0, url: new URL(nextUri, curUrl).href });
          }
        }
        if (!variants.length) break;
        variants.sort((a, b) => b.bw - a.bw);
        curUrl = variants[0].url;
      }

      const aesKeys = {};
      const lines = plText.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
      for (const ln of lines) {
        if (!ln.startsWith('#EXT-X-KEY')) continue;
        if (/METHOD=NONE\b/i.test(ln)) continue;
        const uriM = ln.match(/URI="([^"]+)"/);
        if (!uriM) continue;
        const keyUrl = new URL(uriM[1], curUrl).href;
        if (aesKeys[keyUrl]) continue;
        const kRes = await fetchWithFallback(keyUrl, 'arrayBuffer', {
          preferCredentials: 'include',
          jwt,
          maxAttempts: 3,
        });
        if (kRes.data && kRes.data.byteLength > 0) {
          aesKeys[keyUrl] = u8ToBase64(kRes.data);
        }
      }
      return {
        playlist_text: plText,
        playlist_base_url: curUrl,
        aes_keys: aesKeys,
      };
    };

    const handleSubInfoJson = async (text, authHeader) => {
      try {
        const auth = String(authHeader || '').replace(/^Bearer\s+/i, '').trim();
        const data = JSON.parse(text || '{}');
        const item = data?.list?.[0];
        if (!item || !item.sub_content) return;
        const film = JSON.parse(item.sub_content);
        const pb = film.save_playback || {};
        const contents = pb.contents;
        const first = Array.isArray(contents) ? (contents[0]?.preview || contents[0]) : contents;
        const streamUrl = typeof first === 'string' ? first : '';
        if (!streamUrl || reportedStreams.has(streamUrl)) return;
        reportedStreams.add(streamUrl);
        const isHls = pb.is_m3u8 === 'yes' || /\.m3u8(?:$|\?)/i.test(streamUrl);
        const captured = {
          stream_url: streamUrl,
          jwt: auth,
          is_hls: isHls,
          course_name: item.title || '',
          sub_title: item.sub_title || '',
          sub_id: String(item.sub_id || ''), course_id: String(item.id || ''),
          lecturer_name: item.lecturer_name || '',
          aes_keys: {},
          playlist_text: '',
          playlist_base_url: '',
        };
        if (isHls) {
          try {
            const hlsExtra = await prefetchHlsPayload(streamUrl, auth);
            captured.aes_keys = hlsExtra.aes_keys || {};
            captured.playlist_text = hlsExtra.playlist_text || '';
            captured.playlist_base_url = hlsExtra.playlist_base_url || streamUrl;
          } catch (keyErr) {
            captured.key_prefetch_error = String(keyErr?.message || keyErr);
            console.warn('[L2T] HLS key prefetch warning:', keyErr);
          }
        }
        // 既支持顶层播放器窗口直接回调 pywebview.api，也支持 iframe 嵌套播放器经 top frame 中继转发
        if (window !== window.top) {
          try { window.top.postMessage({ type: '__l2t_stream_captured__', payload: captured }, 'https://course.pku.edu.cn'); } catch (_) {}
        }
        const api = await waitPyApi(3000);
        if (api && typeof api.pku_stream_captured === 'function') {
          api.pku_stream_captured(captured);
        }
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
            try {
              const a = await waitPyApi(3000);
              if (a && typeof a.pku_stream_captured === 'function') {
                const res = await a.pku_stream_captured({ ...captured, trigger_direct: true });
                if (res && res.ok === false) {
                  throw new Error(res.error || '提交失败');
                }
                showToast('已开始后台下载并生成讲义 PDF');
              }
            } catch (err) {
              btn.disabled = false;
              btn.textContent = '⚡ 一键生成讲义 PDF';
              showToast('提交失败：' + (err?.message || err));
            }
          });
          footer.appendChild(btn);
        }, 600);
        setTimeout(() => clearInterval(tryMount), 15000);
      } catch (err) {
        console.warn('[L2T] stream parse error:', err);
      }
    };

    const origSetHeader = XMLHttpRequest.prototype.setRequestHeader;
    const origSend = XMLHttpRequest.prototype.send;
    const hdrMap = new WeakMap();

    XMLHttpRequest.prototype.setRequestHeader = function (k, v) {
      let m = hdrMap.get(this);
      if (!m) { m = new Map(); hdrMap.set(this, m); }
      m.set(String(k).toLowerCase(), String(v));
      return origSetHeader.apply(this, arguments);
    };

    XMLHttpRequest.prototype.send = function () {
      this.addEventListener('load', function () {
        if (!this.responseURL || !this.responseURL.includes('get-sub-info-by-auth-data')) return;
        handleSubInfoJson(this.responseText, hdrMap.get(this)?.get('authorization') || '');
      });
      return origSend.apply(this, arguments);
    };

    if (origFetch) {
      window.fetch = function (input, init) {
        const url = typeof input === 'string' ? input : (input && input.url) || '';
        const p = origFetch.apply(window, arguments);
        if (url.includes('get-sub-info-by-auth-data')) {
          let auth = '';
          try {
            const h = init && init.headers;
            if (h && typeof h.get === 'function') auth = h.get('authorization') || h.get('Authorization') || '';
            else if (h && typeof h === 'object') auth = h.authorization || h.Authorization || '';
          } catch (_) {}
          p.then((resp) => resp.clone().text().then((txt) => handleSubInfoJson(txt, auth))).catch(() => {});
        }
        return p;
      };
    }
    return;
  }

  // ======================== 2b. 北大 IAAA 登录页本机加密记住密码 ========================
  if (/^iaaa\.pku\.edu\.cn$/i.test(HOST)) {
    if (window !== window.top || location.origin !== "https://iaaa.pku.edu.cn" || location.pathname !== "/iaaa/oauth.jsp") return;
    const findInputs = () => {
      const passEl = document.querySelector('#password, input[name="password"], input[type="password"]');
      let userEl = document.querySelector('#user_name, input[name="userName"], input[name="user_name"], input[name="username"]');
      if (!userEl && passEl) {
        const form = passEl.closest('form') || document;
        const cands = Array.from(form.querySelectorAll('input[type="text"], input[type="tel"], input:not([type])'));
        userEl = cands.find((el) => el.offsetParent !== null) || cands[0] || null;
      }
      const submitBtn = document.querySelector('#logon_button, input[type="submit"], button[type="submit"]');
      return { userEl, passEl, submitBtn };
    };

    const setInputVal = (el, val) => {
      if (!el) return;
      el.value = val;
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
    };

    const mountIaaaCredBar = async () => {
      if (document.getElementById('l2tIaaaCredBar')) return;
      const { userEl, passEl, submitBtn } = findInputs();
      if (!userEl || !passEl) return;

      const bar = document.createElement('div');
      bar.id = 'l2tIaaaCredBar';
      bar.style.cssText = 'margin:10px auto 6px;padding:8px 12px;border-radius:10px;background:#faf6f5;' +
        'border:1px solid #e6d5d6;display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;' +
        'font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;font-size:12.5px;color:#374151;' +
        'max-width:340px;box-sizing:border-box;';
      bar.innerHTML = `
        <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;font-weight:600;color:#8c1d24;margin:0;user-select:none">
          <input type="checkbox" id="l2tRememberPwd" style="width:15px;height:15px;accent-color:#8c1d24;cursor:pointer;margin:0">
          <span>记住密码并自动登录（本机加密）</span>
        </label>
        <button type="button" id="l2tClearPwdBtn" hidden
          style="border:1px solid #d6d2cc;background:#fff;color:#6b7280;border-radius:6px;padding:2px 8px;font-size:11.5px;cursor:pointer">
          清除已保存
        </button>
        <div id="l2tCredHint" style="width:100%;font-size:11.5px;color:#6b7280;display:none"></div>
      `;

      // 优先插在登录按钮正上方或密码框所在容器后；兜底固定悬浮于页面左下角
      const anchor = submitBtn?.parentElement || passEl.parentElement;
      if (anchor && anchor.parentElement) {
        anchor.parentElement.insertBefore(bar, submitBtn ? anchor : anchor.nextSibling);
      } else if (document.body) {
        bar.style.position = 'fixed';
        bar.style.bottom = '18px';
        bar.style.left = '18px';
        bar.style.zIndex = '99999';
        bar.style.boxShadow = '0 6px 20px rgba(0,0,0,.15)';
        document.body.appendChild(bar);
      }

      const chk = bar.querySelector('#l2tRememberPwd');
      const clrBtn = bar.querySelector('#l2tClearPwdBtn');
      const hint = bar.querySelector('#l2tCredHint');
      const setHint = (msg, ok = true) => {
        if (!hint) return;
        hint.textContent = msg;
        hint.style.color = ok ? '#1b7a43' : '#6b7280';
        hint.style.display = msg ? 'block' : 'none';
      };

      const api = await waitPyApi(15000);
      if (!api || typeof api.pku_load_saved_cred !== 'function') return;

      let submitted = false, automatic = false;
      try {
        const saved = await api.pku_load_saved_cred();
        if (!saved?.auto_submit) window.__jxManualLogin = true;
        if (saved && saved.saved && saved.username && saved.password &&
            !passEl.value && (!userEl.value || userEl.value === saved.username)) {
          setInputVal(userEl, saved.username);
          setInputVal(passEl, saved.password);
          chk.checked = true;
          clrBtn.hidden = false;
          setHint('已填入本机保存的账号密码');
          if (saved.auto_submit && submitBtn) {
            setTimeout(() => {
              if (submitted || !chk.checked || !submitBtn.isConnected || submitBtn.disabled ||
                  userEl.value !== saved.username || passEl.value !== saved.password ||
                  !submitBtn.getClientRects().length) return;
              const challenge = [...document.querySelectorAll(
                '#valid_code,#sms_code,#otp_code,#captcha,input[autocomplete="one-time-code"]'
              )].some(el => el.getClientRects().length > 0);
              if (challenge) return setHint('请完成学校要求的验证');
              setHint('正在自动登录，如需验证请按页面提示操作');
              automatic = true;
              try { submitBtn.click(); } finally { automatic = false; }
            }, 450);
          }
        }
      } catch (_) {}

      const persistCurrent = () => {
        submitted = true;
        if (automatic) return;
        const u = (userEl.value || '').trim();
        const p = passEl.value || '';
        if (chk.checked && u && p) {
          api.pku_save_cred(u, p).catch(() => {});
        } else if (!chk.checked) {
          api.pku_clear_cred().catch(() => {});
        }
      };

      if (submitBtn) {
        submitBtn.addEventListener('click', persistCurrent, true);
      }
      const form = passEl.closest('form');
      if (form) {
        form.addEventListener('submit', persistCurrent, true);
      }
      passEl.addEventListener('keydown', (ev) => {
        if (ev.key === 'Enter') persistCurrent();
      }, true);
      chk.addEventListener('change', () => {
        if (!chk.checked) {
          api.pku_clear_cred().catch(() => {});
          clrBtn.hidden = true;
          setHint('已取消记住密码', false);
        } else if (userEl.value.trim() && passEl.value) {
          api.pku_save_cred(userEl.value.trim(), passEl.value).then((r) => {
            if (r && r.ok) {
              clrBtn.hidden = false;
              setHint('已加密保存，下次启动自动登录');
            }
          }).catch(() => {});
        }
      });
      clrBtn.addEventListener('click', async () => {
        await api.pku_clear_cred().catch(() => {});
        chk.checked = false;
        clrBtn.hidden = true;
        setInputVal(passEl, '');
        setHint('已清除本机保存的账号密码', false);
      });
    };

    const bootIaaa = () => {
      mountIaaaCredBar();
      const obs = new MutationObserver(() => {
        if (!document.getElementById('l2tIaaaCredBar')) mountIaaaCredBar();
        else obs.disconnect();
      });
      if (document.body) obs.observe(document.body, { childList: true, subtree: true });
      setTimeout(() => obs.disconnect(), 10000);
    };
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', bootIaaa);
    else bootIaaa();
    return;
  }

  if (!/course\.pku\.edu\.cn$/i.test(HOST)) return;
  if (window === window.top && location.origin === 'https://course.pku.edu.cn' &&
      location.pathname === '/webapps/login/') {
    let pendingLogin = false;
    const campusLogin = async () => {
      const link = document.querySelector('a.login_stu_a[href="/webapps/bb-sso-BBLEARN/login.html"]');
      if (!link || pendingLogin) return;
      pendingLogin = true;
      try {
        const api = await waitPyApi(15000);
        if (api && typeof api.pku_start_saved_login === 'function' &&
            await api.pku_start_saved_login() && link.isConnected &&
            !document.querySelector('#password')?.value) location.assign(link.href);
        else window.__jxManualLogin = true;
      } catch (_) { /* Keep the standard sign-in page available. */ }
    };
    window.addEventListener('pywebviewready', campusLogin, {once: true});
    if (document.readyState === 'complete') campusLogin();
    else window.addEventListener('load', campusLogin, {once: true});
    return;
  }
  if (window.name === 'jx-replay-paging' && window !== window.top) return;

  // 子框架（包括后台翻页）保留原生页面，工具栏和课程增强仅挂载一次。
  if (window !== window.top) return;

  // 若 playVideo.action 通过 iframe 嵌套 onlineroomse 播放器，顶层窗口接收中继消息并上报 Python
  window.addEventListener('message', async (ev) => {
    if (ev.data?.type === returnMessage && ev.origin === 'https://onlineroomse.pku.edu.cn' &&
        ev.source && ev.source.top === window) {
      return returnToVideoList();
    }
    if (ev.origin === 'https://onlineroomse.pku.edu.cn' && ev.source && ev.source.top === window && ev.data && ev.data.type === '__l2t_stream_captured__' && ev.data.payload) {
      const api = await waitPyApi(3000);
      if (api && typeof api.pku_stream_captured === 'function') {
        api.pku_stream_captured(ev.data.payload);
      }
    }
  });

  // 在 document-start 阶段尽早隐藏旧版课堂实录表格，彻底消除闪烁（安全处理 documentElement 尚未创建的时机）
  if (/videoList\.action/i.test(HREF)) {
    const injectPreHide = () => {
      if (document.getElementById('l2tPreHide')) return true;
      const root = document.head || document.documentElement;
      if (!root) return false;
      const preHide = document.createElement('style');
      preHide.id = 'l2tPreHide';
      preHide.textContent = '#containerdiv,#listContainer,#pageTitleDiv{display:none!important}';
      root.appendChild(preHide);
      return true;
    };
    if (!injectPreHide()) {
      const obs = new MutationObserver(() => {
        if (injectPreHide()) obs.disconnect();
      });
      obs.observe(document, { childList: true, subtree: true });
      document.addEventListener('DOMContentLoaded', () => { obs.disconnect(); injectPreHide(); }, { once: true });
    }
  }

  // ======================== 3. 顶部「记学工作台」胶囊 ========================
  function mountTopCapsule() {
    if (document.getElementById('l2tCapsuleBar')) return;
    const style = document.createElement('style');
    style.id = 'l2tBridgeStyles';
    style.textContent = `
      #l2tNavProgress{position:fixed;top:0;left:0;height:3px;width:0;z-index:99999;background:linear-gradient(90deg,#8c1d24,#e04f56);transition:width .25s ease,opacity .2s;pointer-events:none;opacity:0}
      #l2tCapsuleBar{position:fixed;top:12px;right:156px;z-index:99990;display:flex;align-items:center;gap:6px;
        background:#fff;border:1px solid #d6d2cc;border-radius:999px;padding:4px 10px;box-shadow:0 4px 14px rgba(0,0,0,.08);
        font-family:-apple-system,'PingFang SC','Microsoft YaHei',sans-serif;font-size:12.5px}
      #l2tCapsuleBar a,#l2tCapsuleBar button{text-decoration:none;border:none;background:transparent;color:#333;padding:4px 9px;border-radius:999px;cursor:pointer;font-weight:600;font-size:12px}
      #l2tCapsuleBar a:hover,#l2tCapsuleBar button:hover{background:#f7f1ee;color:#8c1d24}
      #l2tCapsuleBar .l2t-nav-grp{display:inline-flex;align-items:center;gap:2px}
      #l2tCapsuleBar .l2t-nav-grp button{padding:4px 7px;font-size:13px;line-height:1}
      #l2tCapsuleBar .l2t-nav-sep{width:1px;height:14px;background:#e5e2dc;margin:0 2px}
      #l2tCapsuleBar a.l2t-brand{background:#8c1d24;color:#fff!important}
      #l2tCapsuleBar a.l2t-brand:hover{background:#a3252c;color:#fff!important}
      .l2t-modal-mask{position:fixed;inset:0;background:rgba(15,20,30,.45);z-index:99995;display:flex;align-items:center;justify-content:center;padding:20px;font-family:-apple-system,'PingFang SC','Microsoft YaHei',sans-serif}
      .l2t-modal-mask[hidden]{display:none}
      .l2t-modal{background:#fff;color:#1f2329;border-radius:14px;box-shadow:0 20px 60px rgba(0,0,0,.24);width:min(880px,94vw);max-height:86vh;display:flex;flex-direction:column;overflow:hidden}
      .l2t-modal.narrow{width:min(620px,94vw)}
      .l2t-modal-head{display:flex;align-items:center;justify-content:space-between;padding:14px 18px;border-bottom:1px solid #e5e2dc;background:#faf8f5}
      .l2t-modal-head strong{font-size:16px;color:#8c1d24}
      .l2t-modal-body{padding:16px 18px;overflow:auto;flex:1;font-size:13px}
      .l2t-modal-foot{display:flex;justify-content:flex-end;gap:8px;padding:12px 18px;border-top:1px solid #e5e2dc;background:#faf8f5}
      .l2t-stat-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:10px;margin-bottom:14px}
      .l2t-stat{background:#faf8f5;border:1px solid #e5e2dc;border-radius:10px;padding:12px}
      .l2t-stat b{display:block;font-size:20px;color:#8c1d24;margin-bottom:4px}
      .l2t-stat span{font-size:11.5px;color:#6b7280}
      .l2t-tbl{width:100%;border-collapse:collapse;font-size:12px;margin-top:6px}
      .l2t-tbl th,.l2t-tbl td{padding:6px 8px;border-bottom:1px solid #eee;text-align:left}
      .l2t-tbl th{color:#6b7280;font-weight:600;background:#faf8f5}
      .l2t-tbl td.num{text-align:right;font-family:monospace}
      .l2t-form-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px 14px}
      .l2t-form-grid .full{grid-column:1 / -1}
      .l2t-field label{display:block;font-size:12px;color:#4b5563;margin-bottom:4px;font-weight:600}
      .l2t-field input{width:100%;padding:7px 10px;border:1px solid #d6d2cc;border-radius:8px;font-size:13px;box-sizing:border-box;background:#fff;color:#1f2329}
      .l2t-field input:focus{border-color:#8c1d24;outline:none}

      #l2tCoursePanel{clear:both!important;display:block!important;width:100%!important;font-family:-apple-system,'PingFang SC','Microsoft YaHei',sans-serif;color:#1f2329;padding:8px 0 32px}
      #l2tCoursePanel *{box-sizing:border-box;float:none!important}
      .l2t-card{display:block!important;width:100%!important;clear:both!important;background:#fff;border:1px solid #e5e2dc;border-radius:14px;padding:18px 20px;margin-bottom:16px;box-shadow:0 2px 10px rgba(0,0,0,.04)}
      .l2t-head{display:flex!important;flex-direction:row!important;justify-content:space-between!important;align-items:center!important;gap:12px;flex-wrap:wrap;width:100%!important;margin-bottom:14px}
      .l2t-head>div:first-child{flex:1 1 260px!important;min-width:220px!important;width:auto!important}
      .l2t-head h2{margin:0!important;font-size:20px!important;color:#1f2329!important;font-weight:700!important;white-space:normal!important;line-height:1.35!important}
      .l2t-sub{font-size:12.5px;color:#6b7280;margin:4px 0 0;line-height:1.45}
      #l2tCoursePanel .l2t-course-stats{position:sticky;top:60px;z-index:1;background:#fff;margin:0 0 8px;padding:6px 0;white-space:normal}
      .l2t-actions{display:flex!important;flex-direction:row!important;gap:8px;flex-wrap:wrap;align-items:center;flex:0 1 auto!important;width:auto!important}
      .l2t-btn{display:inline-flex!important;align-items:center;gap:4px;padding:6px 12px!important;border-radius:8px;border:1px solid #d6d2cc;
        background:#fff;color:#2b2f36!important;font-size:12.5px!important;font-weight:600;cursor:pointer;text-decoration:none!important;transition:.15s;white-space:nowrap!important;width:auto!important;height:auto!important}
      .l2t-btn:hover{border-color:#8c1d24;color:#8c1d24;background:#fdf8f6}
      .l2t-btn.primary{background:#8c1d24;border-color:#8c1d24;color:#fff!important}
      .l2t-btn.primary:hover{background:#a3252c}
      .l2t-btn.amber{background:#fef3c7;border-color:#f59e0b;color:#92400e!important}
      .l2t-btn.amber:hover{background:#fde68a;border-color:#d97706;color:#78350f!important}
      .l2t-btn:disabled{opacity:.55;cursor:not-allowed}
      .l2t-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:12px}
      .l2t-lec{border:1px solid #e5e2dc;border-radius:12px;padding:14px 16px;background:#fcfbf9;display:flex;flex-direction:column;gap:10px;transition:.15s}
      .l2t-lec:hover{border-color:#d1b4b6;box-shadow:0 4px 14px rgba(140,29,36,.06)}
      .l2t-lec-top{display:flex;justify-content:space-between;align-items:flex-start;gap:8px}
      .l2t-lec-title{font-size:14.5px;font-weight:700;color:#1f2329;line-height:1.35}
      .l2t-badges{display:flex;gap:4px;flex-wrap:wrap;flex-shrink:0}
      .l2t-badge{font-size:11px;padding:2px 7px;border-radius:6px;background:#f0eee9;color:#575d66;font-weight:600}
      .l2t-badge.cloud{background:#e9f2ff;color:#205eaa}
      .l2t-badge.ok{background:#e9f7ef;color:#1b7a43}
      .l2t-badge.busy{background:#fff4e5;color:#b26a00}
      .l2t-badge.warn-btn{background:#fef3c7;border:1px solid #f59e0b;color:#92400e;cursor:pointer;transition:.15s}
      .l2t-badge.warn-btn:hover{background:#fde68a;border-color:#d97706;color:#78350f}
      .l2t-rev-item{border:1px solid #e5e2dc;border-radius:10px;padding:12px 14px;background:#faf8f5;margin-bottom:10px}
      .l2t-rev-head{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;font-size:12.5px}
      .l2t-rev-q{display:inline-block;background:#dc2626;color:#fff;font-weight:700;border-radius:5px;padding:1px 6px;font-size:11.5px}
      .l2t-rev-meta{color:#6b7280;font-size:12px}
      .l2t-rev-txt{font-size:12.5px;color:#374151;line-height:1.5;margin:4px 0}
      .l2t-rev-ctx{font-family:ui-monospace,Consolas,monospace;font-size:11.5px;color:#9ca3af;white-space:pre-wrap;word-break:break-all;margin:2px 0}
      .l2t-rev-inp{width:100%;font-family:ui-monospace,Consolas,monospace;font-size:12.5px;padding:6px 9px;border:1px solid #d6d2cc;border-radius:7px;background:#fff;color:#1f2329;margin:4px 0;box-sizing:border-box}
      .l2t-rev-inp:focus{border-color:#8c1d24;outline:none}
      .l2t-lec-btns{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
      .l2t-dd{position:relative;display:inline-block}
      .l2t-menu{position:absolute;top:calc(100% + 4px);left:0;z-index:50;min-width:168px;background:#fff;border:1px solid #d6d2cc;
        border-radius:8px;box-shadow:0 8px 24px rgba(0,0,0,.14);padding:4px;display:flex;flex-direction:column;gap:2px}
      .l2t-menu{max-height:65vh;overflow:auto}
      .l2t-menu[hidden]{display:none}
      .l2t-menu button{text-align:left;border:none;background:transparent;padding:7px 10px;border-radius:6px;font-size:12.5px;color:#1f2329;cursor:pointer;white-space:nowrap}
      .l2t-menu button:hover{background:#f7f1ee;color:#8c1d24}
      .l2t-prog{margin-top:2px}
      .l2t-progbar{height:6px;background:#ece9e2;border-radius:3px;overflow:hidden}
      .l2t-progbar i{display:block;height:100%;background:linear-gradient(90deg,#8c1d24,#d84b4f);transition:width .35s}
      .l2t-progmeta{display:flex;justify-content:space-between;font-size:11.5px;color:#6b7280;margin-top:4px}
      .l2t-alerts{border-top:1px dashed #e5e2dc;padding-top:8px;display:flex;flex-direction:column;gap:4px;font-size:12px;color:#4b5563}
      .l2t-alert-row{display:flex;align-items:baseline;gap:6px;line-height:1.45}
      .l2t-alert-tag{flex:none;font-size:11px;font-weight:600;padding:1px 6px;border-radius:4px;background:#f0eee9}
      .l2t-alert-ts{flex:none;font-family:monospace;font-size:11px;color:#8c1d24;text-decoration:none}
      .l2t-alert-ts:hover{text-decoration:underline}
      .l2t-meta-drawer{margin-bottom:14px;padding-top:10px;border-top:1px dashed #e5e2dc;display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:10px}
      .l2t-meta-drawer[hidden]{display:none}
      .l2t-meta-box{background:#faf8f5;border:1px solid #e5e2dc;border-radius:8px;padding:10px 12px;max-height:220px;overflow:auto;font-size:12px}
      .l2t-meta-box h4{margin:0 0 6px;font-size:12.5px;color:#8c1d24}
      .l2t-meta-box ul{margin:0;padding-left:16px;color:#4b5563;line-height:1.55}

      /* 分类沿用教学网的 portletList-img 课程行，由 PKU-Art 渲染。 */
      #l2tHomeCourseBoard{font-family:inherit;color:var(--c-text,#1f2329);padding:4px 0 10px}
      #l2tHomeCourseBoard *{box-sizing:border-box}
      .l2t-home-bar{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-bottom:12px;padding-bottom:8px;border-bottom:1px solid var(--c-border,#e5e6eb)}
      .l2t-home-bar-left{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
      .l2t-home-bar-title{font-size:14px;font-weight:700;color:var(--c-text,#1f2329)}
      .l2t-home-hint{font-size:11.5px;color:var(--c-subtitle,#6b7280)}
      .l2t-home-bar-ops{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
      .l2t-home-btn{border:1px solid #d6d2cc;background:#fff;color:#2b2f36;border-radius:7px;padding:4px 10px;font-size:12px;font-weight:600;cursor:pointer;transition:.15s}
      .l2t-home-btn:hover{border-color:#8c1d24;color:#8c1d24;background:#fdf8f6}
      .l2t-home-btn.primary{background:#8c1d24;border-color:#8c1d24;color:#fff}
      .l2t-home-btn.primary:hover{background:#a3252c}
      .l2t-cat-list{display:flex;flex-direction:column;gap:8px}
      .l2t-cat-group{border-bottom:1px solid var(--c-border,#e5e6eb)}
      .l2t-cat-group.is-dragover{background:var(--blue-1,#e8f7ff);border-color:var(--blue-6,#3491fa)}
      .l2t-cat-head{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:6px 0;user-select:none}
      .l2t-cat-head-left{display:flex;align-items:center;gap:7px;cursor:pointer;flex:1;min-width:0}
      .l2t-cat-name{font-size:13px;font-weight:600;color:var(--c-text,#1f2329)}
      .l2t-cat-cnt{font-size:11px;color:var(--c-subtitle,#575d66)}
      .l2t-cat-del{border:none;background:transparent;color:#9ca3af;font-size:13px;cursor:pointer;padding:2px 6px;border-radius:5px}
      .l2t-cat-del:hover{background:#fee2e2;color:#b91c1c}
      .l2t-cat-body{display:block;margin:0;padding:0 0 6px;min-height:24px}
      .l2t-cat-body.is-collapsed{display:none}
      .l2t-cat-empty{font-size:12px;color:var(--c-subtitle,#6b7280);padding:2px 10px}
      #l2tHomeCourseBoard .l2t-home-course{display:flex;align-items:baseline;gap:8px;cursor:grab}
      #l2tHomeCourseBoard .l2t-home-course-link{flex:1;min-width:0;font-weight:700;overflow-wrap:anywhere}
      .l2t-home-course.is-dragging{opacity:.45;cursor:grabbing}
      #l2tHomeCourseBoard .l2t-replay-btn{flex:none;color:var(--c-subtitle,#6b7280);font-size:11.5px;white-space:nowrap}
      #l2tHomeCourseBoard .l2t-replay-btn:hover,#l2tHomeCourseBoard .l2t-replay-btn:focus-visible{color:var(--blue-5,#57a9fb);text-decoration:underline}

      /* 课程内左边栏空栏目折叠 */
      .l2t-nav-hidden{display:none!important}
      .l2t-nav-dimmed a{opacity:.52}
      .l2t-nav-empty-tag{font-size:10px;color:#9ca3af;margin-left:4px}
      #l2tEmptyNavToggle{list-style:none;margin:8px 6px 4px;padding:6px 8px;border-top:1px dashed rgba(140,29,36,.2);display:flex;align-items:center;justify-content:space-between;gap:4px}
      #l2tEmptyNavToggle button{border:none;background:transparent;color:#7b7f87;font-size:11.5px;cursor:pointer;padding:2px 4px;border-radius:5px}
      #l2tEmptyNavToggle button:hover{background:rgba(140,29,36,.08);color:#8c1d24}
    `;
    document.head.appendChild(style);

    const bar = document.createElement('div');
    bar.id = 'l2tCapsuleBar';
    bar.innerHTML = `
      <span class="l2t-nav-grp">
        <button type="button" id="l2tNavBack" title="后退">←</button>
        <button type="button" id="l2tNavFwd" title="前进">→</button>
        <button type="button" id="l2tNavReload" title="刷新当前页">↻</button>
        <button type="button" id="l2tNavStop" title="中止加载">✕</button>
      </span>
      <span class="l2t-nav-sep"></span>
      <a class="l2t-brand" href="${LOCAL_BASE}/index.html?from=pku#/courses">记学 · 全部讲义</a>
      <a href="${LOCAL_BASE}/index.html?from=pku#/workspace">🎬 本地加工</a>
      <button type="button" id="l2tOpenUsageBtn">📊 用量</button>
    `;
    document.body.appendChild(bar);

    // 独立浮窗容器（用量看板 & 云端发布配置，完全不依赖记学工作台页面）
    const mask = document.createElement('div');
    mask.id = 'l2tFloatModalMask';
    mask.className = 'l2t-modal-mask';
    mask.hidden = true;
    document.body.appendChild(mask);

    const closeModal = () => { mask.hidden = true; mask.innerHTML = ''; };
    mask.addEventListener('click', (e) => { if (e.target === mask) closeModal(); });

    const fmtYuan = (v) => {
      const n = Number(v) || 0;
      if (n === 0) return '¥0.00';
      return n < 0.01 ? '¥' + n.toFixed(Math.abs(n) < 0.0001 ? 6 : 4) : '¥' + n.toFixed(2);
    };
    function usageAmount(row) {
      if (!row || row.cost_cny == null) return '未定价';
      const missing = Number(row.unpriced_ok || 0);
      if (missing && missing === row.requests) return '未定价';
      return fmtYuan(row.cost_cny) + (missing ? '（另有 ' + missing + ' 次未定价）' : '');
    }
    const fmtTok = (p, c) => {
      const t = (Number(p) || 0) + (Number(c) || 0);
      if (t >= 1e6) return (t / 1e6).toFixed(2) + 'M tok';
      if (t >= 1e3) return (t / 1e3).toFixed(1) + 'k tok';
      return t + ' tok';
    };

    async function openUsageModal(days = '30') {
      mask.hidden = false;
      mask.innerHTML = `<div class="l2t-modal">
        <div class="l2t-modal-head">
          <strong>📊 API 用量看板</strong>
          <div style="display:flex;gap:8px;align-items:center">
            <select id="l2tUsageDays" style="padding:4px 8px;border:1px solid #d6d2cc;border-radius:6px;font-size:12px">
              <option value="7" ${days === '7' ? 'selected' : ''}>最近 7 天</option>
              <option value="30" ${days === '30' ? 'selected' : ''}>最近 30 天</option>
              <option value="90" ${days === '90' ? 'selected' : ''}>最近 90 天</option>
              <option value="all" ${days === 'all' ? 'selected' : ''}>全部</option>
            </select>
            <button type="button" class="l2t-btn" id="l2tModalClose">✕ 关闭</button>
          </div>
        </div>
        <div class="l2t-modal-body" id="l2tUsageBody">正在加载用量统计…</div>
      </div>`;
      mask.querySelector('#l2tModalClose').onclick = closeModal;
      mask.querySelector('#l2tUsageDays').onchange = (e) => openUsageModal(e.target.value);

      const api = await waitPyApi(4000);
      const ov = api ? await api.pku_get_usage(days) : { error: '桥接未就绪' };
      const body = mask.querySelector('#l2tUsageBody');
      if (!ov || ov.error) {
        body.innerHTML = `<div style="color:#b91c1c">加载失败：${esc(ov?.error || '未知错误')}</div>`;
        return;
      }
      const cards = ov.summary_cards || {};
      const mkCard = (label, it) => `<div class="l2t-stat"><b>${usageAmount(it)}</b><span>${esc(label)} · ${(it?.ok || 0).toLocaleString()} 次 · ${fmtTok(it?.prompt_tokens, it?.completion_tokens)}</span></div>`;
      const stages = (ov.by_stage || []).map(s =>
        `<tr><td>${esc(s.stage)}</td><td class="num">${s.requests}</td><td class="num">${fmtTok(s.prompt_tokens, s.completion_tokens)}</td><td class="num"><b>${usageAmount(s)}</b></td></tr>`
      ).join('');
      const videos = (ov.videos || []).slice(0, 12).map(v =>
        `<tr><td>${esc(v.job)}</td><td class="num">${v.requests}</td><td class="num">${fmtTok(v.prompt_tokens, v.completion_tokens)}</td><td class="num"><b>${usageAmount(v)}</b></td></tr>`
      ).join('');
      const recent = (ov.recent || []).slice(0, 12).map(r =>
        `<tr><td>${esc(String(r.created_iso || '').slice(5, 16))}</td><td>${esc(r.job || '')}</td><td>${esc(r.stage || '')}</td><td>${esc(r.model || '')}</td><td class="num">${r.status === 'error' && r.cost_cny == null ? '—' : (r.price_source === 'gateway_estimate' ? '≈' : '') + usageAmount(r)}</td></tr>`
      ).join('');

      body.innerHTML = `
        <p style="font-size:12px;color:#646b78">仅统计本机调用，含参考价估算。≈ 表示网关估价，未定价调用不计入费用。</p>
        <div class="l2t-stat-grid">
          ${mkCard('累计合计', cards.all_time || ov.totals)}
          ${mkCard('本月费用', cards.month)}
          ${mkCard('本周费用', cards.week)}
          ${mkCard('今日费用', cards.today)}
        </div>
        ${stages ? `<h4 style="margin:10px 0 4px;color:#8c1d24">各阶段费用</h4><table class="l2t-tbl"><thead><tr><th>阶段</th><th class="num">次数</th><th class="num">Token</th><th class="num">费用</th></tr></thead><tbody>${stages}</tbody></table>` : ''}
        ${videos ? `<h4 style="margin:14px 0 4px;color:#8c1d24">各视频 / 任务费用（Top 12）</h4><table class="l2t-tbl"><thead><tr><th>任务</th><th class="num">次数</th><th class="num">Token</th><th class="num">费用</th></tr></thead><tbody>${videos}</tbody></table>` : ''}
        ${recent ? `<h4 style="margin:14px 0 4px;color:#8c1d24">最近调用</h4><table class="l2t-tbl"><thead><tr><th>时间</th><th>任务</th><th>阶段</th><th>模型</th><th class="num">费用</th></tr></thead><tbody>${recent}</tbody></table>` : ''}
      `;
    }

    async function openSettingsModal() {
      mask.hidden = false;
      mask.innerHTML = `<div class="l2t-modal narrow">
        <div class="l2t-modal-head"><strong>⚙ API 与模型设置</strong><button type="button" class="l2t-btn" id="l2tModalClose">✕ 关闭</button></div>
        <div class="l2t-modal-body" id="l2tSetBody">正在读取配置…</div>
        <div class="l2t-modal-foot">
          <button type="button" class="l2t-btn" id="l2tTestLlmBtn" style="margin-right:auto">🔍 测试大模型连接</button>
          <button type="button" class="l2t-btn" id="l2tSetCancel">取消</button>
          <button type="button" class="l2t-btn primary" id="l2tSetSave">保存配置</button>
        </div>
      </div>`;
      mask.querySelector('#l2tModalClose').onclick = closeModal;
      mask.querySelector('#l2tSetCancel').onclick = closeModal;

      const api = await waitPyApi(4000);
      const cfg = api ? await api.pku_get_config() : { error: '桥接未就绪' };
      const body = mask.querySelector('#l2tSetBody');
      if (!cfg || cfg.error) {
        body.innerHTML = `<div style="color:#b91c1c">读取配置失败：${esc(cfg?.error || '未知错误')}</div>`;
        return;
      }
      const llm = cfg.llm || {};
      const img = cfg.image_api || {};
      const ch = cfg.cloud_hub || {};
      const asr = cfg.asr || {};
      body.innerHTML = `
        <div class="l2t-form-grid">
          <div class="l2t-field full"><label>大模型 API Key（留空或含 **** 表示不修改）</label><input id="fLlmKey" type="password" value="${esc(llm.api_key || '')}" placeholder="sk-..."></div>
          <div class="l2t-field"><label>模型名称</label><input id="fLlmModel" value="${esc(llm.model || '')}" placeholder="DeepSeek-V4.1-Flash"></div>
          <div class="l2t-field"><label>接口地址 (Base URL)</label><input id="fLlmBase" value="${esc(llm.base_url || '')}" placeholder="https://.../v1"></div>
          <div class="l2t-field"><label>输入单价（元/百万 tok，可选）</label><input id="fPriceIn" type="number" step="0.01" value="${esc(llm.price_prompt ?? '')}"></div>
          <div class="l2t-field"><label>输出单价（元/百万 tok，可选）</label><input id="fPriceOut" type="number" step="0.01" value="${esc(llm.price_completion ?? '')}"></div>
          <div class="l2t-field full" style="margin-top:6px"><label>手绘图重绘 API Key（可选，留空不修改）</label><input id="fImgKey" type="password" value="${esc(img.api_key || '')}" placeholder="生图 API Key"></div>
          <div class="l2t-field"><label>生图模型</label><input id="fImgModel" value="${esc(img.model || '')}"></div>
          <div class="l2t-field"><label>生图 Base URL</label><input id="fImgBase" value="${esc(img.base_url || '')}"></div>
          <div class="l2t-field full" style="margin-top:8px;padding-top:8px;border-top:1px solid #e5e7eb">
            <label style="display:flex;align-items:center;gap:14px;font-weight:600;color:#7f1d1d">
              <span>☁️ 云端讲义中心（云主机 0）</span>
              <span style="font-weight:400;color:#374151"><input id="fCloudEn" type="checkbox" ${ch.enabled ? 'checked' : ''} style="width:auto;margin-right:4px">启用</span>
              <span style="font-weight:400;color:#374151"><input id="fCloudAuto" type="checkbox" ${ch.managed ? 'disabled' : ''} ${ch.auto_publish ? 'checked' : ''} style="width:auto;margin-right:4px">新讲次完成后自动发布</span>
            </label>
          </div>
          <div class="l2t-field"><label>讲义服务地址</label><input id="fCloudUrl" value="${esc(ch.base_url || '')}" placeholder="https://lectures.example.edu" ${ch.managed ? 'readonly' : ''}></div>
          <div class="l2t-field" ${ch.managed ? 'hidden' : ''}><label>管理员发布令牌（仅旧版部署）</label><input id="fCloudAdmin" type="password" value="${esc(ch.admin_token || '')}"></div>
          <div class="l2t-field full"><button type="button" class="l2t-btn" id="l2tTestCloudBtn">☁️ 测试云主机连接</button><span id="l2tCloudTestOut" style="margin-left:8px;font-size:12px;color:#4b5563"></span></div>
          <div class="l2t-field full"><label>本地语音识别术语提示词（可选）</label><input id="fAsrPrompt" value="${esc(asr.prompt || '')}" placeholder="高等代数、域、同构…"></div>
        </div>
        <div id="l2tTestOut" style="margin-top:10px;font-size:12.5px;color:#4b5563"></div>
      `;

      if (typeof api.pku_storage === 'function') {
        const area = document.createElement('div');
        body.prepend(area);
        const storageView = async (action = 'list', kind = 'vault') => {
          const result = await api.pku_storage(action, kind);
          if (result?.error) return showToast(result.error);
          if (!result?.current) return;
          area.innerHTML = '<strong>文件位置</strong>';
          for (const [key, label] of [['vault', '课程资料和视频'], ['exports', '导出讲义']]) {
            const row = document.createElement('div');
            row.style.cssText = 'margin:10px 0;overflow-wrap:anywhere';
            const active = result.current[key], next = result.selected[key];
            row.innerHTML = '<div>' + label + ' · ' + esc(active) + '</div>' +
              (active === next ? '' : '<div>重启后使用 ' + esc(next) + '</div>');
            for (const [op, name] of [['open', '打开目录'], ['choose', '更改位置'], ['reset', '恢复默认']]) {
              const btn = document.createElement('button');
              btn.className = 'l2t-btn'; btn.type = 'button'; btn.textContent = name;
              btn.onclick = () => storageView(op, key).catch(e => showToast(e.message));
              row.appendChild(btn);
            }
            area.appendChild(row);
          }
          area.insertAdjacentHTML('beforeend', '<p>目录选择立即保存，重启后生效。请选择专用文件夹，已有文件留在原目录。</p>');
        };
        storageView().catch(e => showToast(e.message));
      }

      if (ch.managed) {
        for (const input of body.querySelectorAll('[id^="fLlm"], [id^="fImg"], [id^="fPrice"], #fCloudAdmin')) {
          input.closest('.l2t-field').style.display = 'none';
        }
        mask.querySelector('#l2tTestLlmBtn').style.display = 'none';
        body.querySelector('#fCloudEn').disabled = true;
      }
      mask.querySelector('#l2tTestCloudBtn').onclick = async () => {
        const out = mask.querySelector('#l2tCloudTestOut');
        out.textContent = '测试中…';
        const res = await api.pku_cloud_test({
          base_url: mask.querySelector('#fCloudUrl').value.trim(),
          admin_token: mask.querySelector('#fCloudAdmin').value.trim(),
        });
        const rm = { admin: '管理员（可发布+拉取）', read: '只读（可拉取）', none: '未授权' };
        out.textContent = res?.ok
          ? `✅ 正常 · ${rm[res.role] || res.role} · 云端 ${res.courses_count || 0} 门课`
          : `❌ ${res?.error || '连接失败'}`;
      };

      mask.querySelector('#l2tSetSave').onclick = async () => {
        const btn = mask.querySelector('#l2tSetSave');
        btn.disabled = true; btn.textContent = '保存中…';
        const res = await api.pku_save_config({
          llm: {
            api_key: mask.querySelector('#fLlmKey').value,
            model: mask.querySelector('#fLlmModel').value.trim(),
            base_url: mask.querySelector('#fLlmBase').value.trim(),
            price_prompt: mask.querySelector('#fPriceIn').value,
            price_completion: mask.querySelector('#fPriceOut').value,
          },
          image_api: {
            api_key: mask.querySelector('#fImgKey').value,
            model: mask.querySelector('#fImgModel').value.trim(),
            base_url: mask.querySelector('#fImgBase').value.trim(),
          },
          cloud_hub: {
            enabled: mask.querySelector('#fCloudEn').checked,
            auto_publish: mask.querySelector('#fCloudAuto').checked,
            base_url: mask.querySelector('#fCloudUrl').value.trim(),
            admin_token: mask.querySelector('#fCloudAdmin').value,
          },
          asr: { prompt: mask.querySelector('#fAsrPrompt').value.trim() },
        });
        btn.disabled = false; btn.textContent = '保存配置';
        if (res && !res.error) {
          showToast('配置已保存'); closeModal();
          document.getElementById('l2tCoursePanel')?.dispatchEvent(new Event('l2t-settings-saved'));
        }
        else showToast('保存失败：' + (res?.error || '未知错误'));
      };

      mask.querySelector('#l2tTestLlmBtn').onclick = async () => {
        const out = mask.querySelector('#l2tTestOut');
        out.textContent = '⏳ 正在测试大模型连接…';
        const res = await api.pku_test_llm();
        out.textContent = res?.ok ? `✅ 连接正常（模型：${res.model || 'OK'}，回复：${res.reply || '正常'}）` : `❌ 连接失败：${res?.error || '未知错误'}`;
      };
    }

    document.getElementById('l2tNavBack')?.addEventListener('click', () => history.back());
    document.getElementById('l2tNavFwd')?.addEventListener('click', () => history.forward());
    document.getElementById('l2tNavReload')?.addEventListener('click', () => {
      try {
        for (let i = sessionStorage.length - 1; i >= 0; i -= 1) {
          const k = sessionStorage.key(i);
          if (k && k.startsWith('__l2t_view_cache_')) sessionStorage.removeItem(k);
        }
      } catch (_) {}
      location.reload();
    });
    document.getElementById('l2tNavStop')?.addEventListener('click', () => {
      try { window.stop(); } catch (_) {}
      const navBar = document.getElementById('l2tNavProgress');
      if (navBar) { navBar.style.opacity = '0'; navBar.style.width = '0'; }
      showToast('已中止当前页面加载');
    });
    document.getElementById('l2tOpenUsageBtn')?.addEventListener('click', () => openUsageModal('30'));
    document.getElementById('l2tOpenSettingsBtn')?.addEventListener('click', openSettingsModal);
  }

  // ======================== 4. 教学网元数据爬虫（全量静默同步） ========================
  function parseCourseIdFromUrl(u) {
    const s = decodeURIComponent(String(u || ''));
    // 优先提取标准 Blackboard course key（如 _100708_1）
    const mKey = s.match(/course_id=(_\d+_\d+)/i) || s.match(/key=(_\d+_\d+)/i) || s.match(/[?&]id=(_\d+_\d+)/i);
    if (mKey) return mKey[1];
    const mFallback = s.match(/[?&]course_id=([^&]+)/i);
    return mFallback ? mFallback[1] : '';
  }

  function absUrl(href, baseHref) {
    try { return new URL(href, baseHref || location.href).href; } catch (_) { return href || ''; }
  }

  function parseVideoListDoc(doc, baseHref) {
    const videos = [];
    const rows = doc.querySelectorAll('#listContainer_databody > tr, table.inventory tbody > tr');
    rows.forEach(tr => {
      const cells = Array.from(tr.querySelectorAll('td, th')).map(c => c.textContent.trim().replace(/\s+/g, ' '));
      const a = tr.querySelector('a[href*="playVideo.action" i],a[href*="/player" i],a[data-video-id][href]');
      if (!a) return;
      let url;
      try { url = new URL(a.getAttribute('href'), baseHref); } catch (_) { return; }
      if (!/\/(?:playVideo\.action|player)\/?$/i.test(url.pathname)) return;
      if (!/^https?:$/.test(url.protocol) || (url.origin !== new URL(baseHref).origin &&
          url.hostname !== 'onlineroomse.pku.edu.cn')) return;
      const title = (cells[0] || '').replace(/^名称\s*[:：]\s*/, '');
      if (!title || title === '名称') return;
      const dateStr = (cells[1] || '').replace(/^时间\s*[:：]\s*/, '');
      const teacher = (cells[2] || '').replace(/^教师\s*[:：]\s*/, '');
      const playUrl = url.href;
      // 链接参数与无 ID 实录统一由后端解析，行号随列表排序变化。
      const videoId = a?.getAttribute('data-video-id') || tr.getAttribute('data-video-id') || '';
      videos.push({
        video_id: videoId,
        title,
        date: dateStr,
        teacher,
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

  function parseMaterialsDoc(doc, baseHref) {
    const out = [];
    const seen = new Set();
    doc.querySelectorAll('#content_listContainer a[href]').forEach(a => {
      const href = a.getAttribute('href') || '';
      if (!href || href.startsWith('#') || href.startsWith('javascript:')) return;
      const name = a.textContent.trim().replace(/\s+/g, ' ');
      if (!name || name.length > 140) return;
      const url = absUrl(href, baseHref);
      if (seen.has(url)) return;
      seen.add(url);
      if (href.includes('/bbcswebdav/') || href.includes('listContent') || /\.(pdf|ppt|pptx|doc|docx|zip|rar|tex)$/i.test(name)) {
        out.push({ name, url });
      }
    });
    return out;
  }

  function parseAssignmentsDoc(doc, baseHref) {
    const out = [];
    doc.querySelectorAll('#content_listContainer > li').forEach(li => {
      const a = li.querySelector('h3 a[href], .item a[href]');
      const title = (a?.textContent || li.querySelector('h3')?.textContent || '').trim().replace(/\s+/g, ' ');
      if (!title) return;
      const url = a ? absUrl(a.getAttribute('href') || '', baseHref) : '';
      const txt = li.textContent || '';
      const dueM = txt.match(/(?:截止|到期|Due)[^0-9]{0,6}(\d{4}[-/年]\d{1,2}[-/月]\d{1,2}[^\n]{0,12})/i);
      out.push({ title, url, due: dueM ? dueM[1].trim() : '' });
    });
    return out;
  }

  async function fetchDoc(url) {
    const r = await fetch(url, { credentials: 'include', cache: 'no-store' });
    if (!r.ok) return null;
    const html = await r.text();
    return { doc: new DOMParser().parseFromString(html, 'text/html'), finalUrl: r.url || url };
  }

  function replayTotal(doc) {
    const text = doc.querySelector('#listContainer_itemcount')?.textContent || '';
    return Number(/(?:\bof|共|显示)\s*([\d,]+)/i.exec(text)?.[1]?.replace(/,/g, '') || 0);
  }

  function replayPageControl(doc, backwards = false) {
    const paging = '#listContainer_pagingcontrols, #listContainer_navpaging_top, #listContainer_navpaging_bot, .inventory_paging';
    const selector = `${paging.split(', ').map(s => `${s} a, ${s} button, ${s} input[type=button]`).join(', ')}, a[rel~=next], a[rel~=prev], a[rel~=first]`;
    return Array.from(doc.querySelectorAll(selector)).find(el => {
      if (el.matches(':disabled, [aria-disabled=true], .disabled') || el.closest('.disabled, [aria-disabled=true]')) return false;
      const img = el.querySelector('img');
      const label = [el.rel, el.id, el.title, el.getAttribute('aria-label'), el.textContent, el.value, img?.alt, img?.title].join(' ');
      if (backwards) return /上一页|上页|首页|第一页|\b(?:first|prev|previous)\b|(?:prev(?:ious)?|first)page|pagingprev|^\s*[‹«<]\s*$/i.test(label)
        || /(?:^|[_-])(?:prev(?:ious)?|first)(?:[_-]|btn|link|$)/i.test(el.id)
        || el.textContent.trim() === '1' && !el.matches('[aria-current=page]');
      return /下一页|下页|\bnext\b|nextpage|pagingnext|^\s*[›»>]\s*$/i.test(label)
        || /(?:^|[_-])next(?:[_-]|btn|link|$)/i.test(el.id);
    });
  }

  async function fetchAllReplayPages(url) {
    const start = new URL(url, location.href);
    const courseId = parseCourseIdFromUrl(start.href);
    start.search = new URLSearchParams({ course_id: courseId, mode: 'view' }).toString();
    start.hash = '';
    const isReplayPage = href => {
      const page = new URL(href, start);
      return page.origin === start.origin && page.pathname === start.pathname && parseCourseIdFromUrl(page.href) === courseId;
    };
    const isList = doc => doc.querySelector('#listContainer_databody, table.inventory');
    const signature = rows => JSON.stringify(rows);
    const maxPages = 100;

    async function collect(first, nextPage) {
      const gathered = [];
      const previousRows = new Set();
      const pages = new Set();
      let page = first;
      // Blackboard 会记住上次翻到的页码。先回到第一页，再按顺序读取全部实录。
      const rewound = new Set();
      let partial = false;
      while (page && isReplayPage(page.finalUrl) && isList(page.doc)) {
        const prev = replayPageControl(page.doc, true);
        if (!prev) break;
        const key = signature(parseVideoListDoc(page.doc, page.finalUrl));
        if (rewound.has(key) || rewound.size >= maxPages) { partial = true; break; }
        rewound.add(key);
        let earlier;
        try { earlier = await nextPage(prev, page, key); } catch (_) {}
        if (!earlier || !isReplayPage(earlier.finalUrl) || !isList(earlier.doc)) { partial = true; break; }
        page = earlier;
      }
      while (page && isReplayPage(page.finalUrl) && isList(page.doc) && pages.size < maxPages) {
        const rows = parseVideoListDoc(page.doc, page.finalUrl);
        const key = signature(rows);
        if (pages.has(key)) break;
        pages.add(key);
        gathered.push(...rows.filter(row => !previousRows.has(JSON.stringify(row))));
        rows.forEach(row => previousRows.add(JSON.stringify(row)));
        const next = replayPageControl(page.doc);
        if (!next) {
          const total = replayTotal(page.doc);
          return { videos: gathered, complete: !partial && gathered.length >= total };
        }
        try { page = await nextPage(next, page, key); } catch (_) { break; }
      }
      return { videos: gathered, complete: false };
    }

    let needsNativePaging = false;
    const first = await fetchDoc(start.href);
    if (first && isReplayPage(first.finalUrl) && !isList(first.doc) &&
        first.doc.querySelector('#listContainer')?.textContent.includes('找不到条目')) {
      return { videos: [], complete: true };
    }
    const result = await collect(first, async (next, page) => {
      const href = next.getAttribute('href');
      if (!href || href.startsWith('#') || /^javascript:/i.test(href) || next.hasAttribute('onclick')) {
        needsNativePaging = true;
        return null;
      }
      const nextUrl = new URL(href, page.finalUrl);
      return isReplayPage(nextUrl.href) ? fetchDoc(nextUrl.href) : null;
    });
    if (!needsNativePaging) return result;

    // Blackboard 的按钮可能只调用页面脚本。让同源课程页自己执行翻页。
    const frame = document.createElement('iframe');
    frame.hidden = true;
    frame.name = 'jx-replay-paging';
    frame.title = '后台同步课堂实录';
    frame.src = start.href;
    document.body.appendChild(frame);
    async function waitForPage(previous) {
      for (let i = 0; i < 100; i++) {
        await new Promise(resolve => setTimeout(resolve, 100));
        const doc = frame.contentDocument;
        const finalUrl = doc?.URL;
        if (finalUrl && isReplayPage(finalUrl) && doc.readyState === 'complete' && isList(doc)
            && signature(parseVideoListDoc(doc, finalUrl)) !== previous) return { doc, finalUrl };
      }
      return null;
    }
    try {
      const native = await collect(await waitForPage(null), async (next, _page, key) => {
        next.click();
        return waitForPage(key);
      });
      return native.complete || native.videos.length >= result.videos.length ? native : result;
    } finally {
      frame.remove();
    }
  }

  async function syncSingleCourseDeep(cid, rawName, navLinks, onSynced, { includeVideos = true } = {}) {
    const api = await waitPyApi(4000);
    if (!api || typeof api.pku_sync_course !== 'function') return;
    const payload = { raw_name: rawName, nav_links: navLinks };

    if (includeVideos) {
      try {
        const vUrl = `${location.origin}/webapps/bb-streammedia-hqy-BBLEARN/videoList.action?course_id=${encodeURIComponent(cid)}&mode=view`;
        const result = await fetchAllReplayPages(vUrl);
        if (result.videos.length) Object.assign(payload, { videos: result.videos, videos_partial: !result.complete });
      } catch (_) {}
    }

    for (const ln of (navLinks || [])) {
      const t = ln.title || '';
      if (!ln.url) continue;
      try {
        if (/通知|公告/.test(t) && !payload.announcements) {
          const got = await fetchDoc(ln.url);
          if (got) payload.announcements = parseAnnouncementsDoc(got.doc);
        } else if (/作业/.test(t) && !payload.assignments) {
          const got = await fetchDoc(ln.url);
          if (got) payload.assignments = parseAssignmentsDoc(got.doc, got.finalUrl);
        } else if (/教参|课件|讲义|资料|教学内容/.test(t) && !payload.materials) {
          const got = await fetchDoc(ln.url);
          if (got) payload.materials = parseMaterialsDoc(got.doc, got.finalUrl);
        }
      } catch (_) {}
    }

    await api.pku_sync_course(cid, payload);
    if (typeof onSynced === 'function') onSynced();
  }

  async function crawlHomeCourses() {
    const api = await waitPyApi(4000);
    if (!api || typeof api.pku_sync_courses !== 'function') return;
    const list = extractHomeCourseList().courses;
    if (!list.length) return;
    await api.pku_sync_courses(list);

    for (const c of list) {
      const key = '__l2t_crawled_' + c.pku_course_id;
      if (sessionStorage.getItem(key)) continue;
      try {
        const got = await fetchDoc(c.url);
        const navLinks = got ? Array.from(got.doc.querySelectorAll('#courseMenuPalette_contents a[href]')).map(a => ({
          title: a.textContent.trim(),
          url: absUrl(a.getAttribute('href') || '', got.finalUrl),
        })) : [];
        await syncSingleCourseDeep(c.pku_course_id, c.raw_name, navLinks);
        sessionStorage.setItem(key, '1');
        await new Promise(r => setTimeout(r, 300));
      } catch (_) {}
    }
  }

  // ======================== 5. 「课堂实录」右侧原生 DOM 原地接管 ========================
  async function takeoverVideoListPage(targetHref, opts = {}) {
    const pageHref = targetHref || location.href;
    if (!/videoList\.action/i.test(pageHref)) return;
    const cid = parseCourseIdFromUrl(pageHref);
    if (!cid) return;

    // 缓存卡片可能早于 pywebviewready 可点击。整页加载和 SPA 切课都同步记录。
    const rememberCourse = () => {
      try { sessionStorage.setItem(replayCourseKey, cid); } catch (_) {}
    };
    rememberCourse();

    const isSpa = Boolean(opts.spaMode);
    const contentPanel = document.querySelector('#content') || document.querySelector('#contentPanel');
    if (!contentPanel) return;

    // 清理旧面板（支持 SPA 反复切换）
    const oldPanel = document.getElementById('l2tCoursePanel');
    if (oldPanel) oldPanel.remove();

    const preHideEl = document.getElementById('l2tPreHide');
    if (preHideEl) preHideEl.remove();

    const origContainer = document.querySelector('#containerdiv') || document.querySelector('#listContainer');
    const titleBar = document.querySelector('#pageTitleDiv');
    const hiddenNodes = [];
    if (isSpa) {
      // SPA 秒切时先隐藏原课程页面右侧其它子节点，保留左侧课程导航栏不变
      Array.from(contentPanel.children).forEach(ch => {
        if (ch.id === 'l2tCoursePanel') return;
        hiddenNodes.push([ch, ch.style.display]);
        ch.style.display = 'none';
      });
    } else {
      if (origContainer) origContainer.style.display = 'none';
      if (titleBar) titleBar.style.display = 'none';
    }

    const panel = document.createElement('div');
    // 历史缓存恢复页面时不会重新执行初始化，打开原视频前再次确认来源。
    panel.addEventListener('click', (event) => {
      if (event.target.closest('a[data-replay-player]')) rememberCourse();
    }, true);
    panel.id = 'l2tCoursePanel';
    contentPanel.prepend(panel);

    const rawName = (
      document.querySelector('#breadcrumbs .coursePath a, #courseMenuPalette_paletteTitleHeading a')?.textContent ||
      document.title.replace(/^课堂实录\s*[-–—]\s*/, '') ||
      cid
    ).trim();
    const navLinks = Array.from(document.querySelectorAll('#courseMenuPalette_contents a[href]')).map(a => ({
      title: a.textContent.trim(),
      url: absUrl(a.getAttribute('href') || '', pageHref),
    }));

    const panelState = {
      view: null,
      alertsMap: {},
      distilledIds: new Set(),
      alertsOpen: new Set(),
      capturingIds: new Set(),
      metaOpen: false,
      pollTimer: null,
    };

    function readerUrl(lid, hasPdf, hasAudioPdf, hasFullPdf, sec) {
      const tab = hasPdf ? 'pdf' : 'notes';
      const variant = (hasAudioPdf && !hasFullPdf) ? '&variant=audio' : '';
      const tParam = sec != null ? `&t=${Math.floor(sec)}` : '';
      return `${LOCAL_BASE}/reader.html?vault=${encodeURIComponent(lid)}&tab=${tab}${variant}${tParam}&return_url=${encodeURIComponent(pageHref)}`;
    }

    function renderAlerts(lid, alerts) {
      const list = Array.isArray(alerts) ? alerts : [];
      if (!list.length) {
        return `<div class="l2t-alerts"><div class="l2t-alert-row"><span>✓ 已扫描本讲语音，未发现明确作业/考试/调课通知。</span><button type="button" data-redistill-lec="${esc(lid)}" style="margin-left:auto;border:none;background:transparent;color:#8c1d24;font-size:11px;cursor:pointer;padding:0">↻ 重新提炼</button></div></div>`;
      }
      const rows = list.slice(0, 6).map(a => {
        const jump = readerUrl(lid, true, false, true, a.time_sec || 0);
        return `<div class="l2t-alert-row">
          <span class="l2t-alert-tag">${esc(a.icon)} ${esc(a.label)}</span>
          <a class="l2t-alert-ts" href="${esc(jump)}">${esc(a.time_str)}</a>
          <span>${esc(a.text)}</span>
        </div>`;
      }).join('');
      return `<div class="l2t-alerts">${rows}<div style="display:flex;justify-content:flex-end;margin-top:2px"><button type="button" data-redistill-lec="${esc(lid)}" style="border:none;background:transparent;color:#9ca3af;font-size:11px;cursor:pointer;padding:0">↻ 重新提炼</button></div></div>`;
    }

    const preparing = new Map();
    let generationReady = false;

    function renderGenCard(title, sub, lec, localCid, playUrl = '', video = null) {
      const remote = video?.cloud_lecture;
      const pending = preparing.get(video?.video_id);
      const repairBusy = video && (panelState.capturingIds.has(video.video_id)
        || ['queued', 'running'].includes(video.job?.status) || video.download?.status === 'downloading');
      const cloudOnly = remote && !video.local_lecture?.has_pdf;
      const needsVideo = video && !lec.has_video;
      const status = pending || (video?.download?.status === 'downloading' ? '下载中…' : '');
      const readLabel = status || '📖 联动阅读';
      const rUrl = readerUrl(lec.id, lec.has_pdf, lec.has_audio_pdf, lec.has_full_pdf);
      const csUrl = `${LOCAL_BASE}/index.html?from=pku#/cheatsheet?course=${encodeURIComponent(localCid)}&lecture=${encodeURIComponent(lec.id)}`;
      const badges = [
        lec.review_warnings > 0
          ? `<button type="button" class="l2t-badge warn-btn" data-review-lec="${esc(lec.id)}" data-review-title="${esc(title)}" title="PDF 中已用红下划线与 ?N 标出待确认疑点，点击核对或一键消除红标">⚠ ${lec.review_warnings} 处待确认</button>`
          : '',
        cloudOnly && !remote.up_to_date ? `<span class="l2t-badge cloud">☁ 云端 PDF ${esc(remote.size_kb)}KB</span>` :
        lec.has_pdf ? `<span class="l2t-badge ok">PDF ${lec.pdf_kb}KB</span>` : '',
        lec.n_boards ? `<span class="l2t-badge">${lec.n_boards} 板</span>` : '',
      ].filter(Boolean).join('');
      if ((cloudOnly || lec.cloud_copy) && Array.isArray(remote?.alerts) && !Array.isArray(panelState.alertsMap[lec.id])) {
        panelState.alertsMap[lec.id] = remote.alerts;
      }
      const hasDistilled = panelState.distilledIds.has(lec.id) || Array.isArray(panelState.alertsMap[lec.id]);
      const isOpen = hasDistilled && panelState.alertsOpen.has(lec.id);
      const alertBtnCls = hasDistilled ? 'l2t-btn amber' : 'l2t-btn';
      const alertBtnTxt = hasDistilled ? (isOpen ? '📌 查看提醒 ▴' : '📌 查看提醒 ▾') : '📌 提炼提醒';
      return `<article class="l2t-lec" data-lec-card="${esc(lec.id)}" data-study-vid="${esc(video?.video_id || '')}">
        <div class="l2t-lec-top">
          <div>
            <div class="l2t-lec-title">${esc(title)}</div>
            ${sub ? `<div class="l2t-sub">${esc(sub)}</div>` : ''}
          </div>
          <div class="l2t-badges">${badges}</div>
        </div>
        <div class="l2t-lec-btns">
          ${video && (remote?.needs_replacement || lec.writing_failed && !remote)
            ? `<button type="button" class="l2t-btn primary" data-reuse-video="${video.reuse_video ? '1' : '0'}"
                data-gen-vid="${esc(video.video_id)}" data-gen-title="${esc(video.title)}"
                data-gen-date="${esc(video.date)}" data-gen-teacher="${esc(video.teacher)}"
                data-gen-play="${esc(video.play_url)}" ${!generationReady || status || repairBusy ? 'disabled' : ''}>
                ${!generationReady ? '正在载入实录…' : repairBusy ? '正在重新生成…' : '重新生成问题讲义'}</button>` : ''}
          ${needsVideo || cloudOnly || status
            ? `<button type="button" class="l2t-btn ${needsVideo ? '' : 'primary'}" data-study-read ${status ? 'disabled' : ''}>${esc(readLabel)}</button>`
            : `<a class="l2t-btn primary" href="${esc(rUrl)}">📖 联动阅读</a>`}
          <div class="l2t-dd">
            <button type="button" class="l2t-btn" data-exp-toggle="1">⬇ 导出 PDF ▾</button>
            <div class="l2t-menu" hidden>
              <button type="button" data-styled-lec="${esc(lec.id)}" data-styled-mode="ipad">✏️ iPad 留白批注版</button>
              <button type="button" data-styled-lec="${esc(lec.id)}" data-styled-mode="print">🖨 打印省纸紧凑版</button>
            </div>
          </div>
          <button type="button" class="${alertBtnCls}" data-distill-lec="${esc(lec.id)}">${alertBtnTxt}</button>
          <a class="l2t-btn" data-study-sheet href="${esc(csUrl)}">📑 速查卡</a>
          ${playUrl ? `<a class="l2t-btn" data-replay-player href="${esc(playUrl)}">▶ 原视频</a>` : ''}
        </div>
        <div class="l2t-alerts-slot" ${isOpen ? '' : 'hidden'}>${hasDistilled ? renderAlerts(lec.id, panelState.alertsMap[lec.id]) : ''}</div>
      </article>`;
    }

    function renderVideoCard(v, localCid) {
      const lec = v.local_lecture;
      const uncertain = String(v.video_id || '').startsWith('confirm_');
      const position = uncertain && v.source_position ? `教学网第${v.source_position}条` : '';
      const sub = [v.date, v.teacher, position].filter(Boolean).join(' · ');
      if (lec?.has_pdf || v.cloud_lecture?.pdf_url) {
        const card = lec?.has_pdf ? lec : {
          id: lec?.id || 'cloud:' + v.video_id, has_pdf: true,
          has_video: Boolean(lec?.has_video), pdf_kb: v.cloud_lecture.size_kb,
        };
        return renderGenCard(v.title || card.title, sub, card, localCid, v.play_url, v);
      }
      const dl = v.download;
      const job = v.job;
      const cap = panelState.capturingIds.has(v.video_id);
      let busy = false;
      let progHtml = '';
      let badgeText = v.reuse_video ? '已下载视频' : '未生成讲义';
      let badgeCls = busy ? 'busy' : '';
      if (cap) {
        busy = true;
        badgeText = v.reuse_video ? '正在入队' : '解析中';
        badgeCls = 'busy';
        progHtml = v.reuse_video ? '' : `<div class="l2t-prog"><div class="l2t-progbar"><i style="width:12%"></i></div><div class="l2t-progmeta"><span>正在解析教学网视频流与解密密钥…</span><span>解析中</span></div></div>`;
      } else if (dl && dl.status === 'downloading') {
        busy = true;
        badgeText = '下载中';
        badgeCls = 'busy';
        const pct = Math.max(5, Math.round((dl.progress || 0) * 100));
        progHtml = `<div class="l2t-prog"><div class="l2t-progbar"><i style="width:${pct}%"></i></div><div class="l2t-progmeta"><span>${esc(dl.msg || '正在下载视频…')}</span><span>${pct}%</span></div></div>`;
      } else if (job && ['queued', 'running'].includes(job.status)) {
        busy = true;
        const preparing = (job.pipeline_step || '').startsWith('准备组件 · ');
        badgeText = preparing ? '准备组件' : '生成中';
        badgeCls = 'busy';
        const part = preparing && job.pipeline_step.match(/(\d+)%/);
        const pct = preparing ? (part ? Math.min(100, Number(part[1])) : 0) : Math.max(5, Math.round((job.progress || 0) * 100));
        progHtml = `<div class="l2t-prog"><div class="l2t-progbar"><i style="width:${pct}%"></i></div><div class="l2t-progmeta"><span>${esc(job.pipeline_step || job.stage_label || '生成讲义中…')}</span><span>${preparing ? '' : pct + '%'}</span></div></div>`;
      } else if (dl && dl.status === 'enqueued' && (!job || !['done', 'succeeded', 'error', 'failed', 'cancelled'].includes(job.status))) {
        busy = true;
        badgeText = '排队中';
        badgeCls = 'busy';
        progHtml = `<div class="l2t-prog"><div class="l2t-progbar"><i style="width:15%"></i></div><div class="l2t-progmeta"><span>${esc(dl.msg || '已入队等待生成讲义…')}</span><span>排队中</span></div></div>`;
      } else if ((dl && dl.status === 'error') || (job && ['error', 'failed'].includes(job.status))) {
        const err = (dl && dl.error) || (job && job.error) || '生成中断';
        const isReviewBlock = /内容校验/.test(err);
        if (isReviewBlock) {
          badgeText = '待确认';
          badgeCls = 'busy';
          progHtml = `<div class="l2t-alerts" style="color:#b26a00">⚠ ${esc(err.slice(0, 140))} <a class="l2t-alert-ts" href="${LOCAL_BASE}/index.html?from=pku#/workspace">前往工作台确认并继续编译 PDF →</a></div>`;
        } else {
          progHtml = `<div class="l2t-alerts" style="color:#b91c1c">⚠ ${esc(err.slice(0, 140))}</div>`;
        }
      }
      return `<article class="l2t-lec">
        <div class="l2t-lec-top">
          <div>
            <div class="l2t-lec-title">${esc(v.title)}</div>
            ${sub ? `<div class="l2t-sub">${esc(sub)}</div>` : ''}
          </div>
          <div class="l2t-badges"><span class="l2t-badge ${badgeCls}">${badgeText}</span></div>
        </div>
        <div class="l2t-lec-btns">
          <button type="button" class="l2t-btn primary" ${busy ? 'disabled' : ''}
            data-reuse-video="${v.reuse_video ? '1' : '0'}"
            data-confirm-recording="${uncertain ? esc(position || v.title) : ''}"
            data-gen-vid="${esc(v.video_id)}" data-gen-title="${esc(v.title)}"
            data-gen-date="${esc(v.date)}" data-gen-teacher="${esc(v.teacher)}"
            data-gen-play="${esc(v.play_url)}">
            ${busy ? '⏳ 处理中…' : v.reuse_video ? '使用已下载视频生成讲义' : '🎬 一键生成讲义 PDF'}
          </button>
          ${v.play_url ? `<a class="l2t-btn" data-replay-player href="${esc(v.play_url)}">▶ 观看原视频</a>` : ''}
        </div>
        ${progHtml}
      </article>`;
    }

    const cacheKey = '__l2t_view_cache_' + cid;

    let selectedEdition = window.JixueEditions?.defaultEdition || '';
    const editionKey = '__l2t_edition_' + cid;
    try {
      const saved = localStorage.getItem(editionKey);
      if (/^(full|brief)-(red|blue|yellow)$/.test(saved)) selectedEdition = saved;
    } catch (_) {}
    panel.addEventListener('change', event => {
      if (!event.target.matches('[data-edition]')) return;
      selectedEdition = event.target.value;
      try { localStorage.setItem(editionKey, selectedEdition); } catch (_) {}
    });

    function renderViewObject(view) {
      if (!view || view.error) {
        panel.innerHTML = `<div class="l2t-card">加载课堂实录失败：${esc(view?.error || '未知错误')}</div>`;
        return;
      }
      const localCid = view.local_course_id || view.local_course;
      panelState.view = view;
      panelState.alertsMap = { ...panelState.alertsMap, ...(view.alerts || {}) };
      const st = view.stats || {};
      const anns = view.announcements || [];
      const asgns = view.assignments || [];
      const mats = view.materials || [];
      const vids = view.videos || [];
      const extras = (view.extra_local_lectures || []).filter(lec => lec.has_pdf || lec.has_video);
      const cn = view.cloud_note || {};
      const chub = view.cloud_hub || {};
      const sync = cn.download || {};
      const cloudBtnHtml = (cn.match_status === 'ambiguous' && (cn.candidates || []).length
          ? `<button type="button" class="l2t-btn" data-cloud-choose="1">☁️ ${cn.reason === 'different_teacher' ? '其他班云端讲义' : '选择匹配的云端课程'} (${cn.candidates.length})</button>`
          : '');
      const cloudPubHtml = (chub.can_publish && chub.publishable_count > 0)
        ? `<button type="button" class="l2t-btn" data-cloud-publish="${esc(cid)}" data-cloud-local="${esc(view.local_course || view.clean_name || '')}" data-cloud-name="${esc(view.clean_name || view.local_course || '')}" data-cloud-raw="${esc(view.raw_name || '')}" data-cloud-term="${esc(view.term || '')}" data-cloud-teacher="${esc(view.teacher || '')}">☁️ 发布单讲到云端</button>`
        : chub.publishable_count > 0 && !chub.managed
          ? '<button type="button" class="l2t-btn" data-cloud-settings="1">☁️ 配置云端发布</button>'
          : '';

      panel.innerHTML = `
        <section class="l2t-card">
          <div class="l2t-head">
            <div>
              <h2>${esc(view.clean_name || view.raw_name || cid)}</h2>
              ${chub.managed ? '<p class="l2t-sub">自动分享讲义 PDF 和清理后的 TeX 正文，自动下载本机缺少的 PDF。</p>' : ''}
            </div>
            <div class="l2t-actions">
              ${window.JixueEditions?.picker(selectedEdition) || ''}
              ${cloudBtnHtml}
              ${cloudPubHtml}
              ${sync.running ? `<button type="button" class="l2t-btn" disabled>正在同步讲义${sync.total ? ' ' + sync.done + '/' + sync.total : '…'}</button>` :
                st.generated_count > 0 ? `<button type="button" class="l2t-btn primary" data-bk-course="${esc(localCid)}">📘 整课合订本 PDF</button>` : ''}
              <a class="l2t-btn" href="${LOCAL_BASE}/index.html?from=pku#/cheatsheet?course=${encodeURIComponent(localCid)}">📑 A4 速查卡</a>
              <a class="l2t-btn" href="${LOCAL_BASE}/index.html?from=pku#/exam-map?course=${encodeURIComponent(localCid)}">🔥 真题热力图</a>
              <button type="button" class="l2t-btn" data-toggle-meta="1">📋 通知/作业/课件</button>
            </div>
          </div>
              <p class="l2t-sub l2t-course-stats">课堂实录 ${st.video_count || 0} 讲 · 本地讲义 ${st.generated_count || 0} 份${cn.available ? ` · 云端 ${cn.lecture_count || (cn.lectures || []).length || 0} 讲` : ''}${sync.failed ? ' · 部分讲义同步失败，重新进入课程可重试' : ''} · 同步通知 ${st.announcement_count || 0} / 作业 ${st.assignment_count || 0} / 课件 ${st.material_count || 0}</p>
          <div class="l2t-meta-drawer" ${panelState.metaOpen ? '' : 'hidden'}>
            <div class="l2t-meta-box">
              <h4>📢 课程通知（${anns.length}）</h4>
              ${anns.length ? `<ul>${anns.slice(0, 12).map(a => `<li><strong>${esc(a.title)}</strong> ${esc(a.date || '')}</li>`).join('')}</ul>` : '<div class="l2t-sub">暂无通知</div>'}
            </div>
            <div class="l2t-meta-box">
              <h4>📝 课程作业（${asgns.length}）</h4>
              ${asgns.length ? `<ul>${asgns.slice(0, 12).map(a => `<li>${a.url ? `<a href="${esc(a.url)}">${esc(a.title)}</a>` : esc(a.title)} ${esc(a.due || '')}</li>`).join('')}</ul>` : '<div class="l2t-sub">暂无作业</div>'}
            </div>
            <div class="l2t-meta-box">
              <h4>📂 教参课件（${mats.length}）</h4>
              ${mats.length ? `<ul>${mats.slice(0, 16).map(m => `<li>${m.url ? `<a href="${esc(m.url)}" target="_blank">${esc(m.name)}</a>` : esc(m.name)}</li>`).join('')}</ul>` : '<div class="l2t-sub">暂无课件</div>'}
            </div>
          </div>
          <div class="l2t-grid">
            ${vids.length ? vids.map(v => renderVideoCard(v, localCid)).join('') : '<div class="l2t-sub">当前课程暂无课堂实录记录</div>'}
          </div>
          ${extras.length ? `<details class="l2t-meta-box">
            <summary>未匹配教学网实录的本地讲次（${extras.length}）</summary>
            <ul>${extras.map(lec => `<li><a href="${esc(readerUrl(lec.id, lec.has_pdf, lec.has_audio_pdf, lec.has_full_pdf))}">${esc(lec.title)}</a></li>`).join('')}</ul>
          </details>` : ''}
        </section>
      `;

      const hasActive = sync.running || panelState.capturingIds.size > 0 || vids.some(v => {
        if (v.download?.status === 'downloading') return !preparing.has(v.video_id);
        if (v.job && ['queued', 'running'].includes(v.job.status)) return true;
        if (v.local_lecture?.has_pdf) return false;
        if (v.download && v.download.status === 'enqueued' && (!v.job || !['done', 'succeeded', 'error', 'failed', 'cancelled'].includes(v.job.status))) return true;
        return false;
      });
      clearTimeout(panelState.pollTimer);
      if (hasActive) panelState.pollTimer = setTimeout(refreshPanel, 2500);
    }

    // 立即（在 waitPyApi 之前！）从 sessionStorage / localStorage 同步渲染首帧，重启客户端后也能 2ms 零白屏秒开
    try {
      const cachedRaw = sessionStorage.getItem(cacheKey) || localStorage.getItem(cacheKey);
      if (cachedRaw) {
        renderViewObject(JSON.parse(cachedRaw));
      } else {
        panel.innerHTML = `<section class="l2t-card"><div class="l2t-head"><div><h2>${esc(rawName)}</h2><p class="l2t-sub">正在载入课堂实录与本地讲义…</p></div></div></section>`;
      }
    } catch (_) {}

    const api = await waitPyApi(20000);
    if (!api) {
      if (!panelState.view || panel.querySelector('[data-gen-vid]')) {
        panel.innerHTML = `<section class="l2t-card"><div class="l2t-head"><div><h2>${esc(rawName)}</h2><p class="l2t-sub">本地客户端桥接响应较慢，请刷新重试。</p></div><div class="l2t-actions"><button type="button" class="l2t-btn primary" onclick="location.reload()">↻ 刷新页面</button></div></div></section>`;
      }
      return;
    }
    if (typeof api.pku_set_last_videolist === 'function') {
      api.pku_set_last_videolist(pageHref).catch(() => {});
    }

    let refreshSeq = 0;
    async function refreshPanel() {
      const seq = ++refreshSeq;
      const view = await api.pku_get_course_view(cid);
      if (seq !== refreshSeq || !panel.isConnected) return;
      if (view && !view.error) {
        try {
          const raw = JSON.stringify(view);
          sessionStorage.setItem(cacheKey, raw);
          localStorage.setItem(cacheKey, raw);
        } catch (_) {}
      }
      renderViewObject(view);
    }

    // 原生页面已显示的实录即使后台翻页失败也要入库。SPA 的旧 DOM 不能作为本课来源。
    const visibleVideos = isSpa || parseCourseIdFromUrl(location.href) !== cid
      ? [] : parseVideoListDoc(document, pageHref);
    async function syncReplays() {
      const result = await fetchAllReplayPages(pageHref).catch(() => ({ videos: [], complete: false }));
      const videos = result.videos;
      const key = v => JSON.stringify([v.title, v.date, v.teacher]);
      const seen = new Set(videos.map(key));
      const extra = visibleVideos.filter(v => !seen.has(key(v)));
      if (!videos.length && !extra.length) {
        if (!result.complete) throw Error('未能读取教学网实录，请刷新重试');
        return;
      }
      const saved = await api.pku_sync_course(cid, { raw_name: rawName, videos: [...videos, ...extra],
        videos_partial: !result.complete || extra.length > 0, nav_links: navLinks });
      if (!saved?.ok) throw Error(saved?.error || '课堂实录同步失败');
      await refreshPanel();
      if (!result.complete || extra.length) showToast('仅同步了部分实录，原有讲次已保留，请刷新重试');
    }
    const syncFirst = syncReplays().catch(err => showToast(err.message || '课堂实录同步失败'));

    async function exportLecturePdf(lid, style, edition = selectedEdition) {
      const result = await api.pku_styled_pdf(lid, style, edition);
      if (!result?.ok || !result.saved_path) {
        throw new Error(result?.error || '未确认 PDF 保存位置，请重试');
      }
      showToast((result.fallback_note || '') + 'PDF 已保存到 ' + result.saved_path, 10000);
    }

    async function studyAction(v, action, style, seconds) {
      const edition = selectedEdition;
      const vid = v.video_id;
      if (preparing.has(vid)) return;
      function progress(label) {
        if (preparing.get(vid) === label) return;
        const updating = preparing.has(vid);
        preparing.set(vid, label);
        if (updating && action === 'read') {
          const card = Array.from(panel.querySelectorAll('[data-study-vid]'))
            .find(el => el.dataset.studyVid === vid);
          const button = card?.querySelector('[data-study-read]');
          if (button) {
            button.textContent = label;
            return;
          }
        }
        renderViewObject(panelState.view);
      }
      progress('正在准备讲义…');
      try {
        const prepared = await api.pku_prepare_study(cid, vid);
        if (prepared.error) throw new Error(prepared.error);
        const lid = prepared.id;
        if (action === 'export') {
          await exportLecturePdf(lid, style, edition);
          return;
        }
        if (action === 'sheet') {
          location.href = LOCAL_BASE + '/index.html?from=pku#/cheatsheet?course=' +
            encodeURIComponent(prepared.course) + '&lecture=' + encodeURIComponent(lid);
          return;
        }
        let alerts = action === 'redistill' ? null : prepared.alerts;
        if (!prepared.has_video && (action === 'read' || (!prepared.has_asr && !Array.isArray(alerts)))) {
          if (!v.play_url) throw new Error('未找到对应实录，请刷新课程');
          progress('正在解析原视频…');
          const result = await api.pku_capture_stream(v.play_url, {
            pku_course_id: cid, video_id: vid, title: v.title, date: v.date,
            teacher: v.teacher, play_url: v.play_url, download_only: true,
          });
          if (!result?.ok) throw new Error(result?.error || '无法下载原视频');
          let quick = typeof api.pku_download_status === 'function';
          while (panel.isConnected) {
            if (quick) {
              let state;
              try { state = await api.pku_download_status(cid, vid); }
              catch (_) { quick = false; }
              if (state?.status === 'downloading') {
                const pct = Math.round(100 * (state.progress || 0));
                progress(state.phase === 'media' ? '正在安装视频工具…' :
                  state.phase === 'remux' ? '正在封装视频…' : '下载视频 ' + pct + '%');
                await new Promise(resolve => setTimeout(resolve, 750));
                continue;
              }
            }
            // 完成后再核实讲次与文件，旧客户端仍可使用完整视图。
            const view = await api.pku_get_course_view(cid);
            const current = view.videos?.find(row => row.video_id === vid);
            const task = current?.download;
            if (task?.status === 'error') throw new Error(task.error || '视频下载失败');
            if (current?.local_lecture?.has_video && task?.status !== 'downloading') {
              if (current.local_lecture.id !== lid) throw new Error('视频与讲义目录不一致，请刷新后重试');
              break;
            }
            if (task?.status !== 'downloading') throw new Error(view.error || '未找到下载的视频，请刷新重试');
            progress('下载视频 ' + Math.round(100 * (task.progress || 0)) + '%');
            await new Promise(resolve => setTimeout(resolve, 1500));
          }
        }
        if (!panel.isConnected) return;
        if (action === 'read') {
          location.href = readerUrl(lid, true, false, true, seconds);
          return;
        }
        if (!Array.isArray(alerts)) {
          progress(prepared.has_asr ? '正在提炼提醒…' : '正在本地转写并提炼提醒…');
          const result = await api.pku_distill_alerts(lid, action === 'redistill');
          if (result.error) throw new Error(result.error);
          alerts = result.alerts;
        }
        panelState.alertsMap[lid] = alerts;
        panelState.alertsOpen.add(lid);
        panelState.distilledIds.add(lid);
      } catch (err) {
        showToast(err.message);
      } finally {
        preparing.delete(vid);
        if (panel.isConnected) await refreshPanel();
      }
    }

    panel.addEventListener('l2t-settings-saved', () => { refreshPanel().catch(() => {}); });
    panel.addEventListener('click', async (e) => {
      if (e.target.closest('[data-cloud-settings]')) {
        document.getElementById('l2tOpenSettingsBtn')?.click();
        return;
      }
      const tgl = e.target.closest('[data-exp-toggle]');
      if (tgl) {
        e.preventDefault(); e.stopPropagation();
        const menu = tgl.closest('.l2t-dd')?.querySelector('.l2t-menu');
        const open = menu && !menu.hidden;
        panel.querySelectorAll('.l2t-menu').forEach(m => { m.hidden = true; });
        if (menu) menu.hidden = open;
        return;
      }
      if (!e.target.closest('.l2t-dd')) {
        panel.querySelectorAll('.l2t-menu').forEach(m => { m.hidden = true; });
      }
      if (e.target.closest('[data-toggle-meta]')) {
        panelState.metaOpen = !panelState.metaOpen;
        const d = panel.querySelector('.l2t-meta-drawer');
        if (d) d.hidden = !panelState.metaOpen;
        return;
      }
      const pubBtn = e.target.closest('[data-cloud-publish]');
      if (pubBtn) {
        e.preventDefault(); e.stopPropagation();
        const origTxt = pubBtn.textContent;
        pubBtn.disabled = true; pubBtn.textContent = '☁️ 上传单讲中…';
        try {
          const res = await api.pku_cloud_publish({
            pku_course_id: pubBtn.dataset.cloudPublish || cid,
            local_course: pubBtn.dataset.cloudLocal || '',
            clean_name: pubBtn.dataset.cloudName || '',
            raw_name: pubBtn.dataset.cloudRaw || '',
            term: pubBtn.dataset.cloudTerm || '',
            teacher: pubBtn.dataset.cloudTeacher || '',
          });
          if (res && res.ok) {
            const skipped = res.skipped_lectures ? `，跳过 ${res.skipped_lectures} 份未确认绑定的讲义` : '';
            const candidates = res.candidate_lectures ? `，${res.candidate_lectures} 份另存为候选稿` : '';
            const conflicts = res.conflicting_lectures ? `，${res.conflicting_lectures} 份版本冲突未确认发布` : '';
            showToast(`已上传 ${res.uploaded_lectures || 0} 份单讲，已有相同版本 ${res.existing_lectures || 0} 份${candidates}${conflicts}${skipped}`);
            await refreshPanel();
          } else {
            showToast('发布失败：' + (res?.error || '未知错误'));
          }
        } catch (err) {
          showToast('发布失败：' + (err?.message || err));
        } finally {
          pubBtn.disabled = false; pubBtn.textContent = origTxt;
        }
        return;
      }
      const chooseBtn = e.target.closest('[data-cloud-choose]');
      if (chooseBtn) {
        e.preventDefault(); e.stopPropagation();
        const cands = (panelState.view?.cloud_note?.candidates) || [];
        const mask = document.getElementById('l2tFloatModalMask');
        if (mask && cands.length) {
          mask.classList.add('open');
          mask.innerHTML = `<div class="l2t-modal" style="max-width:520px">
            <div class="l2t-modal-head"><h3>☁️ 选择对应的云端课程讲义</h3><button type="button" class="l2t-btn" id="l2tCloudBindClose">✕</button></div>
            <div class="l2t-modal-body" style="display:flex;flex-direction:column;gap:8px">
              <div class="l2t-sub">云主机上存在多门同名课程，请选择要绑定到当前课程的版本：</div>
              ${cands.map(item => `<button type="button" class="l2t-btn" style="justify-content:space-between;text-align:left" data-bind-rcid="${esc(item.remote_course_id)}">
                <span><strong>${esc(item.clean_name)}</strong>${item.teacher ? ` · ${esc(item.teacher)}` : ''}${item.term ? ` · ${esc(item.term)}` : ''}</span>
                <span style="color:#6b7280;font-size:12px">v${item.version || 1} · ${item.lecture_count || 0} 讲</span>
              </button>`).join('')}
            </div>
          </div>`;
          mask.querySelector('#l2tCloudBindClose').onclick = () => { mask.classList.remove('open'); mask.innerHTML = ''; };
          mask.querySelectorAll('[data-bind-rcid]').forEach(b => {
            b.onclick = async () => {
              const rcid = b.dataset.bindRcid;
              const r = await api.pku_cloud_bind(cid, rcid);
              mask.classList.remove('open'); mask.innerHTML = '';
              if (r && r.ok) { showToast('已绑定云端课程'); await refreshPanel(); }
              else showToast('绑定失败：' + (r?.error || '未知错误'));
            };
          });
        }
        return;
      }
      const revBtn = e.target.closest('[data-review-lec]');
      if (revBtn) {
        e.preventDefault(); e.stopPropagation();
        const lid = revBtn.dataset.reviewLec;
        const lecTitle = revBtn.dataset.reviewTitle || lid;
        const mask = document.getElementById('l2tFloatModalMask');
        if (!mask || typeof api.pku_get_review_items !== 'function') {
          showToast('当前环境不支持在线核对，请前往工作台查看');
          return;
        }
        const closeRevModal = () => { mask.hidden = true; mask.innerHTML = ''; };
        mask.hidden = false;
        mask.innerHTML = `<div class="l2t-modal">
          <div class="l2t-modal-head"><strong>⚠ 内容校验待确认疑点 · ${esc(lecTitle)}</strong><button type="button" class="l2t-btn" id="l2tRevClose">✕</button></div>
          <div class="l2t-modal-body"><div class="l2t-sub">正在读取标红疑点与 TeX 源码…</div></div>
        </div>`;
        mask.querySelector('#l2tRevClose')?.addEventListener('click', closeRevModal);

        const data = await api.pku_get_review_items(lid);
        if (!data || data.error) {
          mask.querySelector('.l2t-modal-body').innerHTML = `<div style="color:#b91c1c">读取失败：${esc(data?.error || '未知错误')}</div>`;
          return;
        }
        const items = data.items || [];
        const rowsHtml = items.length ? items.map(it => `
          <div class="l2t-rev-item">
            <div class="l2t-rev-head">
              <span class="l2t-rev-q">?${esc(it.index)}</span>
              <strong>${esc(it.category_label || '待确认疑点')}</strong>
              <span class="l2t-rev-meta">${it.tex_line ? `第 ${it.tex_line} 行` : ''}${it.section ? ` · ${esc(it.section)}` : ''}</span>
            </div>
            ${it.reason ? `<div class="l2t-rev-txt"><strong>疑点说明：</strong>${esc(it.reason)}</div>` : ''}
            ${it.check ? `<div class="l2t-rev-txt"><strong>复核线索：</strong>${esc(it.check)}</div>` : ''}
            ${it.editable ? `
              <div style="margin-top:6px">
                ${it.context_before ? `<div class="l2t-rev-ctx">L${it.tex_line - 1}: ${esc(it.context_before)}</div>` : ''}
                <input type="text" class="l2t-rev-inp" data-edit-line="${it.tex_line}" data-orig-val="${esc(it.source_line)}" value="${esc(it.source_line)}" />
                ${it.context_after ? `<div class="l2t-rev-ctx">L${it.tex_line + 1}: ${esc(it.context_after)}</div>` : ''}
              </div>
            ` : (it.quote ? `<div class="l2t-rev-ctx">原文：${esc(it.quote)}</div>` : '')}
          </div>
        `).join('') : '<div class="l2t-sub">当前没有待确认的标红条目，可直接消除红标重编干净版 PDF。</div>';

        mask.innerHTML = `<div class="l2t-modal">
          <div class="l2t-modal-head">
            <strong>⚠ 内容校验待确认疑点 · ${esc(lecTitle)}</strong>
            <button type="button" class="l2t-btn" id="l2tRevClose">✕</button>
          </div>
          <div class="l2t-modal-body">
            <div class="l2t-sub" style="margin-bottom:10px">以下疑点已在当前 PDF 中用红色下划线与红色问号（?1~?${items.length || 1}）标出；正式 <code>notes.tex</code> 保持干净。可直接修改对应行并重编，或确认无误后一键消除红标。</div>
            ${rowsHtml}
            <div id="l2tRevErr" style="color:#b91c1c;font-size:12.5px;margin-top:6px"></div>
          </div>
          <div class="l2t-modal-foot">
            <button type="button" class="l2t-btn" id="l2tRevCancel">关闭</button>
            <button type="button" class="l2t-btn" id="l2tRevCleanOnly">✓ 确认无误，消除红标并重编干净版</button>
            <button type="button" class="l2t-btn primary" id="l2tRevSaveCompile">💾 保存修改并重编干净版 PDF</button>
          </div>
        </div>`;
        mask.querySelector('#l2tRevClose')?.addEventListener('click', closeRevModal);
        mask.querySelector('#l2tRevCancel')?.addEventListener('click', closeRevModal);

        const doRecompile = async (withEdits, btnEl) => {
          const errBox = mask.querySelector('#l2tRevErr');
          if (errBox) errBox.textContent = '';
          const edits = [];
          if (withEdits) {
            mask.querySelectorAll('.l2t-rev-inp[data-edit-line]').forEach(inp => {
              const ln = Number(inp.dataset.editLine);
              if (ln > 0 && inp.value !== inp.dataset.origVal) {
                edits.push({ line: ln, text: inp.value });
              }
            });
          }
          const origTxt = btnEl.textContent;
          const allBtns = mask.querySelectorAll('.l2t-modal-foot button');
          allBtns.forEach(b => { b.disabled = true; });
          btnEl.textContent = '⏳ 正在编译干净版 PDF…';
          try {
            const res = await api.pku_recompile_clean(lid, edits);
            if (!res || res.error || !res.ok) throw new Error(res?.error || '重编失败');
            closeRevModal();
            showToast(`已重编干净版 PDF（${res.pdf_kb || 0} KB）${res.edited_lines ? `，已保存 ${res.edited_lines} 处修订` : ''}，红标已消除`);
            await refreshPanel();
          } catch (err) {
            if (errBox) errBox.textContent = '重编失败：' + (err.message || err);
            allBtns.forEach(b => { b.disabled = false; });
            btnEl.textContent = origTxt;
          }
        };
        mask.querySelector('#l2tRevCleanOnly')?.addEventListener('click', (ev) => doRecompile(false, ev.currentTarget));
        mask.querySelector('#l2tRevSaveCompile')?.addEventListener('click', (ev) => doRecompile(true, ev.currentTarget));
        return;
      }

      const bk = e.target.closest('[data-bk-course]');
      if (bk) {
        const orig = bk.textContent;
        bk.disabled = true; bk.textContent = '⏳ 正在合订 PDF…';
        try {
          const res = await api.pku_build_booklet(bk.dataset.bkCourse);
          if (res.error) throw new Error(res.error);
          showToast(`已合订 ${res.lectures} 讲（${res.total_pages} 页）到下载目录：${res.filename}`);
        } catch (err) { showToast('合订失败：' + err.message); }
        finally { bk.disabled = false; bk.textContent = orig; }
        return;
      }
      const studyCard = e.target.closest('[data-study-vid]');
      const video = studyCard && panelState.view?.videos?.find(v => v.video_id === studyCard.dataset.studyVid);
      const st = e.target.closest('[data-styled-lec]');
      if (video) {
        const jump = e.target.closest('a.l2t-alert-ts');
        const read = e.target.closest('[data-study-read]');
        const sheet = e.target.closest('[data-study-sheet]');
        const again = e.target.closest('[data-redistill-lec]');
        const distill = e.target.closest('[data-distill-lec]');
        const missing = !video.local_lecture?.has_pdf;
        let action;
        if (read || (jump && (missing || !video.local_lecture?.has_video))) action = 'read';
        else if (missing && st) action = 'export';
        else if (missing && sheet) action = 'sheet';
        else if (again) action = 'redistill';
        else if (distill && !Array.isArray(panelState.alertsMap[distill.dataset.distillLec])) action = 'alerts';
        if (action) {
          e.preventDefault();
          const seconds = jump ? Number(new URL(jump.href).searchParams.get('t')) : undefined;
          await studyAction(video, action, st?.dataset.styledMode, seconds);
          return;
        }
      }
      if (st) {
        const dd = st.closest('.l2t-dd');
        const menu = dd?.querySelector('.l2t-menu');
        if (menu) menu.hidden = true;
        const btn = dd?.querySelector('[data-exp-toggle]') || st;
        const orig = btn.textContent;
        btn.disabled = true; btn.textContent = '⏳ 导出中…';
        try {
          await exportLecturePdf(st.dataset.styledLec, st.dataset.styledMode);
        } catch (err) { showToast('导出失败：' + err.message); }
        finally { btn.disabled = false; btn.textContent = orig; }
        return;
      }
      const runDistill = async (lid, btnEl, cardEl) => {
        const slot = cardEl?.querySelector('.l2t-alerts-slot');
        if (btnEl) { btnEl.disabled = true; btnEl.textContent = '⏳ 提炼中…'; }
        if (slot) {
          slot.hidden = false;
          slot.innerHTML = '<div class="l2t-alerts">⏳ 正在扫描语音并纠错提炼…</div>';
        }
        try {
          const res = await api.pku_distill_alerts(lid);
          if (res.error) throw new Error(res.error);
          const al = res.alerts || [];
          panelState.alertsMap[lid] = al;
          panelState.distilledIds.add(lid);
          panelState.alertsOpen.add(lid);
          if (slot) {
            slot.hidden = false;
            slot.innerHTML = renderAlerts(lid, al);
          }
          if (btnEl) {
            btnEl.classList.add('amber');
            btnEl.textContent = '📌 查看提醒 ▴';
          }
          showToast(al.length ? `已提炼 ${al.length} 条课堂提醒` : '本讲未检测到明确作业/考试提醒');
        } catch (err) {
          if (slot) {
            slot.hidden = false;
            slot.innerHTML = `<div class="l2t-alerts" style="color:#b91c1c">提炼失败：${esc(err.message)}</div>`;
          }
          if (btnEl) {
            const hasDistilled = panelState.distilledIds.has(lid) || Array.isArray(panelState.alertsMap[lid]);
            btnEl.textContent = hasDistilled
              ? (panelState.alertsOpen.has(lid) ? '📌 查看提醒 ▴' : '📌 查看提醒 ▾')
              : '📌 提炼提醒';
          }
        } finally {
          if (btnEl) btnEl.disabled = false;
        }
      };

      const redl = e.target.closest('[data-redistill-lec]');
      if (redl) {
        const lid = redl.dataset.redistillLec;
        const card = redl.closest('.l2t-lec');
        const mainBtn = card?.querySelector('[data-distill-lec]');
        await runDistill(lid, mainBtn, card);
        return;
      }

      const dl = e.target.closest('[data-distill-lec]');
      if (dl) {
        const lid = dl.dataset.distillLec;
        const card = dl.closest('.l2t-lec');
        const slot = card?.querySelector('.l2t-alerts-slot');
        const hasDistilled = panelState.distilledIds.has(lid) || Array.isArray(panelState.alertsMap[lid]);
        if (hasDistilled) {
          // 已提炼：点击黄色「查看提醒」直接切换显示/隐藏，不重复调用大模型
          const nextOpen = !panelState.alertsOpen.has(lid);
          if (nextOpen) panelState.alertsOpen.add(lid);
          else panelState.alertsOpen.delete(lid);
          if (slot) {
            slot.hidden = !nextOpen;
            if (nextOpen && !slot.innerHTML.trim()) {
              slot.innerHTML = renderAlerts(lid, panelState.alertsMap[lid]);
            }
          }
          dl.classList.add('amber');
          dl.textContent = nextOpen ? '📌 查看提醒 ▴' : '📌 查看提醒 ▾';
          return;
        }
        await runDistill(lid, dl, card);
        return;
      }
      const gen = e.target.closest('[data-gen-vid]');
      if (gen) {
        const vid = gen.dataset.genVid;
        if (!generationReady || gen.disabled || panelState.capturingIds.has(vid)) return;
        if (gen.dataset.confirmRecording && !window.confirm(
          `这条实录缺少唯一标识。请核对原视频，确认使用${gen.dataset.confirmRecording}「${gen.dataset.genTitle}」生成讲义？`
        )) return;
        const playUrl = gen.dataset.genPlay;
        panelState.capturingIds.add(vid);
        gen.disabled = true;
        const label = gen.textContent;
        gen.textContent = gen.dataset.reuseVideo === '1' ? '正在提交…' : '正在解析视频…';
        try {
          // 直接把 playVideo.action 交给隐藏 WebView2 窗口（原生跟随 302 跳转并带完整登录态，不走易被 CORS 拦的 fetch）
          const edition = selectedEdition;
          const res = await api.pku_capture_stream(playUrl, {
            edition,
            reuse_video: gen.dataset.reuseVideo === '1',
            pku_course_id: cid,
            video_id: vid,
            title: gen.dataset.genTitle || '',
            date: gen.dataset.genDate || '',
            teacher: gen.dataset.genTeacher || '',
            play_url: playUrl,
          });
          if (res && res.ok) showToast((res.msg || '已开始后台下载并生成讲义 PDF') +
            (edition ? '。完整讲义会保留，所选副本完成后另存到导出目录。' : ''));
          else showToast((res && res.error) || '请先点击一次「观看原视频」');
        } catch (err) {
          showToast('提交生成任务失败：' + err.message);
        } finally {
          panelState.capturingIds.delete(vid);
          try {
            await refreshPanel();
          } finally {
            gen.disabled = false;
            gen.textContent = label;
          }
        }
      }
    });

    // 先秒渲染本地缓存视图，再后台同步最新实录；若本地尚无该课记录再等待首次同步
    generationReady = true;
    await refreshPanel();
    const hadVideos = (panelState.view?.videos || []).length > 0;
    const stale = (Date.now() / 1000 - (panelState.view?.updated_at || 0)) > 600;
    await syncFirst;
    if (!panel.isConnected) return;
    if (stale || !hadVideos) {
      syncSingleCourseDeep(cid, rawName, navLinks, refreshPanel, { includeVideos: false }).catch(() => {});
    }
  }

  // ======================== 6. 秒切「课堂实录」+ 全局点击加载反馈 ========================
  function hasCourseReplayShell(href) {
    const target = new URL(href, location.href);
    const cid = parseCourseIdFromUrl(target.href);
    const menu = document.querySelector('#courseMenuPalette_contents');
    const content = document.querySelector('#content') || document.querySelector('#contentPanel');
    return Boolean(target.origin === location.origin && cid && cid === parseCourseIdFromUrl(location.href)
      && menu?.querySelector('a[href]') && content && !content.contains(menu));
  }

  function mountFastNavigation() {
    if (window.__L2T_FAST_NAV_BOUND__) return;
    window.__L2T_FAST_NAV_BOUND__ = true;

    let bar = document.getElementById('l2tNavProgress');
    if (!bar && document.body) {
      bar = document.createElement('div');
      bar.id = 'l2tNavProgress';
      document.body.appendChild(bar);
    }
    const startNavBar = () => {
      if (!bar) return;
      bar.style.opacity = '1';
      bar.style.width = '28%';
      clearTimeout(startNavBar._t1);
      clearTimeout(startNavBar._t2);
      startNavBar._t1 = setTimeout(() => { bar.style.width = '68%'; }, 180);
      startNavBar._t2 = setTimeout(() => { bar.style.width = '88%'; }, 900);
    };

    document.addEventListener('click', (e) => {
      if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      const a = e.target.closest('a[href]');
      if (!a) return;
      const rawHref = a.getAttribute('href') || '';
      if (!rawHref || rawHref.startsWith('#') || rawHref.startsWith('javascript:')) return;
      if (a.target === '_blank') return;
      const fullHref = absUrl(rawHref, location.href);

      // 在课程内点击左侧栏「课堂实录」：直接原地 SPA 秒切记学讲义面板，彻底绕开教学网 2–4 秒服务端等待！
      if (/videoList\.action/i.test(fullHref) && hasCourseReplayShell(fullHref)) {
        e.preventDefault();
        try { history.pushState({ l2tSpaVideoList: true, url: fullHref }, '', fullHref); } catch (_) {}
        takeoverVideoListPage(fullHref, { spaMode: true });
        return;
      }

      // 其它普通教学网跳转：点击瞬间立即点亮顶部加载进度条，消除“点了没反应”的卡顿感
      if (/^https?:\/\//i.test(fullHref)) {
        startNavBar();
      }
    }, true);

    window.addEventListener('popstate', () => {
      if (/videoList\.action/i.test(location.href)) {
        if (hasCourseReplayShell(location.href)) takeoverVideoListPage(location.href, { spaMode: true });
        else location.reload();
      } else if (document.getElementById('l2tCoursePanel')) {
        location.reload();
      }
    });
  }

  // ======================== 7. 教学网首页：自动分类、拖拽移动、字典序与「回放，启动！」 ========================
  function cleanHomeCourseName(raw) {
    let s = String(raw || '').trim();
    // 隐藏北大教学网课程序号前缀（如 26271-00001-00132301-200****100-00-1: 或 26271-s-00607-...-11: ）
    s = s.replace(/^\s*[A-Za-z0-9*._]+(?:-[A-Za-z0-9*._]+)+\s*[:：]\s*/, '');
    s = s.replace(/[（(]\s*\d{2,4}\s*[-–—]\s*\d{2,4}\s*学年[^)）]*[)）]/g, '');
    s = s.replace(/[（(]\s*\d{4}\s*[-–—]\s*\d{4}[^)）]*[)）]/g, '');
    s = s.replace(/^\s*\d{6,10}\s*[-_.\s]+/, '');
    return s.replace(/\s+/g, ' ').trim() || String(raw || '').trim();
  }

  function extractHomeCourseList() {
    // Blackboard 异步装载多个模块。只接管当前学期，历史列表始终由教学网管理。
    const all = Array.from(document.querySelectorAll('ul.courseListing'));
    const headings = Array.from(document.querySelectorAll('h1,h2,h3,h4,.portletTitle,.termHeading,[role=heading]'))
      .filter(h => /^(当前学期课程|本学期课程|历史课程|过往课程|往期课程|Current Courses|Past Courses)/i.test(h.textContent.trim()));
    const current = h => /^(当前学期课程|本学期课程|Current Courses)/i.test(h.textContent.trim());
    const lists = all.filter(ul => {
      const heading = headings.filter(h => h.compareDocumentPosition(ul) & Node.DOCUMENT_POSITION_FOLLOWING).pop();
      if (heading) return current(heading);
      // 无模块标题时仅增强首个明确的课程列表，避免把全页链接混在一起。
      return ul === all[0] && !headings.some(current);
    });
    let hostContainer = null;
    const map = new Map();

    const harvestFromRoot = (root) => {
      root.querySelectorAll('li').forEach(li => {
        const a = li.querySelector('a[href*="launcher?type=Course"], a[href*="course_id="]');
        if (!a) return;
        const href = absUrl(a.getAttribute('href') || '', location.href);
        const cid = parseCourseIdFromUrl(href);
        const rawName = (a.textContent || '').trim().replace(/\s+/g, ' ');
        if (!cid || !rawName || rawName.length < 2 || map.has(cid)) return;
        const infoEl = li.querySelector('.courseInformation, .name');
        const teacher = infoEl ? (infoEl.textContent || '').replace(/^教师[：:]\s*/, '').trim().replace(/\s+/g, ' ') : '';
        map.set(cid, {
          pku_course_id: cid,
          raw_name: rawName,
          clean_name: cleanHomeCourseName(rawName),
          url: href,
          teacher: teacher && teacher !== rawName ? teacher : '',
        });
      });
    };

    if (lists.length) {
      hostContainer = lists[0].closest('.collapsible') || lists[0].parentElement;
      lists.forEach(ul => harvestFromRoot(ul));
    }
    return { hostContainer, origLists: lists, courses: Array.from(map.values()) };
  }

  function mountHomeCourseOrganizer(found, api, initial, preferences) {
    const { hostContainer, origLists, courses } = found;
    const cacheKey = '__l2t_pku_home_layout';
    let replayCache = {};
    try { replayCache = (JSON.parse(sessionStorage.getItem(cacheKey)) || {}).replay_status || {}; } catch (_) {}

    // 隐藏原版平铺课程列表（保留「原始列表」切换按钮）
    const origEls = origLists.length ? origLists : [];
    const origTermHeads = Array.from(hostContainer.querySelectorAll('.termHeading, .courseRole'))
      .filter(h => origLists.includes(Array.from(hostContainer.querySelectorAll('ul.courseListing'))
        .find(ul => h.compareDocumentPosition(ul) & Node.DOCUMENT_POSITION_FOLLOWING)));
    const hiddenOriginals = [...origEls, ...origTermHeads];
    let showOriginal = preferences.showOriginal;
    const setOrigVisible = (vis) => {
      preferences.showOriginal = showOriginal = vis;
      hiddenOriginals.forEach(el => { el.style.display = vis ? '' : 'none'; });
    };

    const board = document.createElement('div');
    board.id = 'l2tHomeCourseBoard';

    const state = {
      layout: {
        categories: ['专业课', '思政课', '通识课', '体育课', '外语课', '其他'],
        default_categories: ['专业课', '思政课', '通识课', '体育课', '外语课', '其他'],
        course_category: {},
        manual_overrides: [],
        replay_status: {},
      },
      collapsed: preferences.collapsed,
      classifying: false,
      probingReplays: false,
      draggingCid: '',
      addingCat: false,
      confirmDelCat: '',
    };

    const politics = initial?.politics_pattern && new RegExp(initial.politics_pattern);
    const isPolitics = c => politics && politics.test(c.clean_name.replace(/\s+/g, ''));
    const renderBoard = () => {
      const replayStatus = { ...(state.layout.replay_status || {}) };
      for (const [cid, replay] of Object.entries(replayCache)) {
        if (!replayStatus[cid] || Number(replay.checked_at || 0) > Number(replayStatus[cid].checked_at || 0)) replayStatus[cid] = replay;
      }
      replayCache = replayStatus;
      state.layout = { ...state.layout, replay_status: replayStatus };
      try {
        const { categories, default_categories, course_category } = state.layout;
        sessionStorage.setItem(cacheKey, JSON.stringify({ categories, default_categories, course_category, replay_status: replayStatus }));
      } catch (_) {}
      const cats = state.layout.categories || [];
      const defaults = new Set(state.layout.default_categories || ['专业课', '思政课', '通识课', '体育课', '外语课', '其他']);
      const cc = state.layout.course_category || {};
      const replays = state.layout.replay_status || {};

      const buckets = new Map();
      cats.forEach(c => buckets.set(c, []));
      const fallbackCat = buckets.has('其他') ? '其他' : (cats[0] || '其他');
      if (!buckets.has(fallbackCat)) buckets.set(fallbackCat, []);

      for (const c of courses) {
        const assigned = isPolitics(c) && !state.layout.manual_overrides?.includes(c.pku_course_id)
          ? '思政课' : cc[c.pku_course_id];
        const target = (assigned && buckets.has(assigned)) ? assigned : fallbackCat;
        buckets.get(target).push(c);
      }

      // 每个分类内部严格按课程名字典序排列
      for (const list of buckets.values()) {
        list.sort((a, b) => a.clean_name.localeCompare(b.clean_name, 'zh-Hans-CN'));
      }

      const statusBits = [];
      if (state.classifying) statusBits.push('✨ 正在智能分类…');
      if (state.probingReplays) statusBits.push('🎬 正在检测课堂实录…');
      const hintText = statusBits.length ? statusBits.join(' · ') : '按字典序排列 · 拖拽课程可移动到其他分类';

      const groupsHtml = cats.map(cat => {
        const list = buckets.get(cat) || [];
        const isCollapsed = state.collapsed.has(cat);
        const canDel = !defaults.has(cat);
        const rowsHtml = list.length ? list.map(c => {
          const rp = replays[c.pku_course_id];
          const hasReplay = rp?.verified && rp.has_replay && rp.video_count > 0;
          const vc = rp ? Number(rp.video_count || 0) : 0;
          const replayHref = `${location.origin}/webapps/bb-streammedia-hqy-BBLEARN/videoList.action?course_id=${encodeURIComponent(c.pku_course_id)}&mode=view`;
          return `<li class="l2t-home-course" draggable="true" data-home-cid="${esc(c.pku_course_id)}">
            <a class="l2t-home-course-link" href="${esc(c.url)}"${c.teacher ? ` title="${esc(c.teacher)}"` : ''}>${esc(c.clean_name)}</a>
            ${hasReplay ? `<a class="l2t-replay-btn" href="${esc(replayHref)}" title="直达记学增强版课堂实录${vc ? `（共 ${vc} 讲）` : ''}">▶ 回放，启动！</a>` : ''}
          </li>`;
        }).join('') : `<li class="l2t-cat-empty">暂无课程，可将课程拖到此处</li>`;

        return `<section class="l2t-cat-group" data-cat-drop="${esc(cat)}">
          <div class="l2t-cat-head">
            <div class="l2t-cat-head-left" data-cat-toggle="${esc(cat)}">
              <span>${isCollapsed ? '▸' : '▾'}</span>
              <span class="l2t-cat-name">${esc(cat)}</span>
              <span class="l2t-cat-cnt">${list.length}</span>
            </div>
            ${canDel ? (
              state.confirmDelCat === cat
                ? `<span style="display:inline-flex;gap:4px;align-items:center"><button type="button" class="l2t-home-btn primary" style="padding:2px 7px;font-size:11px" data-cat-del-ok="${esc(cat)}">确认删除</button><button type="button" class="l2t-home-btn" style="padding:2px 7px;font-size:11px" data-cat-del-no="1">取消</button></span>`
                : `<button type="button" class="l2t-cat-del" data-cat-del="${esc(cat)}" title="删除自定义分类（课程将移至「其他」）">✕</button>`
            ) : ''}
          </div>
          <ul class="portletList-img l2t-cat-body ${isCollapsed ? 'is-collapsed' : ''}">${rowsHtml}</ul>
        </section>`;
      }).join('');

      board.innerHTML = `
        <div class="l2t-home-bar">
          <div class="l2t-home-bar-left">
            <span class="l2t-home-bar-title">📚 课程智能分类</span>
            <span class="l2t-home-hint">${esc(hintText)}</span>
          </div>
          <div class="l2t-home-bar-ops">
            ${state.addingCat ? `
              <input type="text" id="l2tNewCatInput" placeholder="新分类名（如：双学位）" maxlength="24" style="padding:4px 8px;border:1px solid #8c1d24;border-radius:7px;font-size:12px;width:155px;outline:none" />
              <button type="button" class="l2t-home-btn primary" data-home-add-ok="1">确定</button>
              <button type="button" class="l2t-home-btn" data-home-add-cancel="1">取消</button>
            ` : `<button type="button" class="l2t-home-btn primary" data-home-add-cat="1">＋ 新建分类</button>`}
            <button type="button" class="l2t-home-btn" data-home-reprobe="1" ${state.probingReplays ? 'disabled' : ''}>↻ 检测回放</button>
            <button type="button" class="l2t-home-btn" data-home-toggle-orig="1">${showOriginal ? '隐藏原始列表' : '原始列表'}</button>
          </div>
        </div>
        <div class="l2t-cat-list">${groupsHtml}</div>
      `;
    };

    const submitNewCategory = async () => {
      const inp = board.querySelector('#l2tNewCatInput');
      const name = (inp?.value || '').trim();
      if (!name) {
        state.addingCat = false;
        renderBoard();
        return;
      }
      const res = await api.pku_manage_home_category('add', name);
      state.addingCat = false;
      if (res && !res.error) {
        state.layout = res;
        renderBoard();
        showToast(`已新增分类「${name}」`);
      } else {
        renderBoard();
        showToast('新建分类失败：' + (res?.error || '未知错误'));
      }
    };

    board.addEventListener('keydown', (e) => {
      if (e.target && e.target.id === 'l2tNewCatInput') {
        if (e.key === 'Enter') { e.preventDefault(); submitNewCategory(); }
        else if (e.key === 'Escape') { state.addingCat = false; renderBoard(); }
      }
    });

    // 事件委托：新建分类 / 删除分类 / 折叠 / 原始列表 / 拖拽移动
    board.addEventListener('click', async (e) => {
      if (e.target.closest('[data-home-add-cat]')) {
        state.addingCat = true;
        renderBoard();
        board.querySelector('#l2tNewCatInput')?.focus();
        return;
      }
      if (e.target.closest('[data-home-add-ok]')) {
        await submitNewCategory();
        return;
      }
      if (e.target.closest('[data-home-add-cancel]')) {
        state.addingCat = false;
        renderBoard();
        return;
      }
      const delBtn = e.target.closest('[data-cat-del]');
      if (delBtn) {
        state.confirmDelCat = delBtn.dataset.catDel || '';
        renderBoard();
        return;
      }
      if (e.target.closest('[data-cat-del-no]')) {
        state.confirmDelCat = '';
        renderBoard();
        return;
      }
      const delOk = e.target.closest('[data-cat-del-ok]');
      if (delOk) {
        const cat = delOk.dataset.catDelOk;
        state.confirmDelCat = '';
        const res = await api.pku_manage_home_category('delete', cat);
        if (res && !res.error) {
          state.layout = res;
          renderBoard();
          showToast(`已删除分类「${cat}」`);
        } else {
          showToast('删除分类失败：' + (res?.error || '未知错误'));
        }
        return;
      }
      const tgl = e.target.closest('[data-cat-toggle]');
      if (tgl) {
        const cat = tgl.dataset.catToggle;
        if (state.collapsed.has(cat)) state.collapsed.delete(cat);
        else state.collapsed.add(cat);
        renderBoard();
        return;
      }
      if (e.target.closest('[data-home-toggle-orig]')) {
        setOrigVisible(!showOriginal);
        renderBoard();
        return;
      }
      if (e.target.closest('[data-home-reprobe]')) {
        probeAllReplays(true);
      }
    });

    board.addEventListener('dragstart', (e) => {
      const card = e.target.closest('[data-home-cid]');
      if (!card) return;
      state.draggingCid = card.dataset.homeCid || '';
      card.classList.add('is-dragging');
      try {
        e.dataTransfer.effectAllowed = 'move';
        e.dataTransfer.setData('text/plain', state.draggingCid);
      } catch (_) {}
    });

    board.addEventListener('dragend', () => {
      state.draggingCid = '';
      board.querySelectorAll('.is-dragging').forEach(el => el.classList.remove('is-dragging'));
      board.querySelectorAll('.is-dragover').forEach(el => el.classList.remove('is-dragover'));
    });

    board.addEventListener('dragover', (e) => {
      const grp = e.target.closest('[data-cat-drop]');
      if (!grp) return;
      e.preventDefault();
      try { e.dataTransfer.dropEffect = 'move'; } catch (_) {}
      board.querySelectorAll('.l2t-cat-group.is-dragover').forEach(el => {
        if (el !== grp) el.classList.remove('is-dragover');
      });
      grp.classList.add('is-dragover');
    });

    board.addEventListener('dragleave', (e) => {
      const grp = e.target.closest('[data-cat-drop]');
      if (grp && !grp.contains(e.relatedTarget)) {
        grp.classList.remove('is-dragover');
      }
    });

    board.addEventListener('drop', async (e) => {
      const grp = e.target.closest('[data-cat-drop]');
      if (!grp) return;
      e.preventDefault();
      grp.classList.remove('is-dragover');
      const targetCat = grp.dataset.catDrop;
      let cid = state.draggingCid;
      if (!cid) {
        try { cid = e.dataTransfer.getData('text/plain'); } catch (_) {}
      }
      if (!cid || !targetCat) return;
      // 立即乐观更新 UI 并按字典序重排
      state.layout.course_category = { ...(state.layout.course_category || {}), [cid]: targetCat };
      state.collapsed.delete(targetCat);
      renderBoard();
      const res = await api.pku_move_home_course(cid, targetCat);
      if (res && !res.error) {
        state.layout = res;
        renderBoard();
        showToast(`已移动到「${targetCat}」`);
      } else {
        showToast('移动失败：' + (res?.error || '未知错误'));
      }
    });

    const fetchDocFollow = async (url, maxHops = 2) => {
      let cur = url;
      for (let hop = 0; hop <= maxHops; hop++) {
        const got = await fetchDoc(cur);
        if (!got || !got.doc) return null;
        // 若 Blackboard 返回 launchLink 中转页（meta refresh 或 window.location 跳转），自动跟踪同源跳转
        const html = got.doc.documentElement?.innerHTML || '';
        const meta = got.doc.querySelector('meta[http-equiv="refresh" i]');
        let nextUrl = '';
        if (meta) {
          const m = (meta.getAttribute('content') || '').match(/url\s*=\s*['"]?([^'">\s]+)/i);
          if (m) nextUrl = absUrl(m[1], got.finalUrl);
        }
        if (!nextUrl && html.length < 4000) {
          const jm = html.match(/(?:window|top|self)?\.location(?:\.href)?\s*=\s*['"]([^'"]+)['"]/i);
          if (jm && !/^javascript:/i.test(jm[1])) nextUrl = absUrl(jm[1], got.finalUrl);
        }
        if (nextUrl && nextUrl !== cur && nextUrl !== got.finalUrl) {
          try {
            if (new URL(nextUrl).origin === location.origin) {
              cur = nextUrl;
              continue;
            }
          } catch (_) {}
        }
        return got;
      }
      return null;
    };

    const probeSingleCourseReplay = async (cid) => {
      const urls = [
        `${location.origin}/webapps/bb-streammedia-hqy-BBLEARN/videoList.action?course_id=${encodeURIComponent(cid)}&mode=view`,
        `${location.origin}/webapps/blackboard/content/launchLink.jsp?course_id=${encodeURIComponent(cid)}&tool_id=_1761_1&tool_type=TOOL&mode=view&mode=reset`,
      ];
      let empty = false;
      for (const u of urls) {
        try {
          const got = await fetchDocFollow(u, 2);
          if (!got || !got.doc) continue;
          const page = new URL(got.finalUrl, location.href);
          if (page.origin !== location.origin || parseCourseIdFromUrl(page.href) !== cid) continue;
          const list = got.doc.querySelector('#listContainer_databody, table.inventory, #listContainer');
          const vids = parseVideoListDoc(got.doc, got.finalUrl);
          if (vids.length) return { verified: true, has_replay: true, video_count: Math.max(vids.length, replayTotal(got.doc)) };
          if (list && (/找不到条目|暂无(?:课堂)?(?:实录|录像|视频|数据)|没有(?:可显示的)?(?:项目|记录|内容)|无可显示的项目/.test(list.textContent)
              || list.matches('#listContainer_databody') && !list.querySelector('tr'))) empty = true;
        } catch (_) {}
      }
      return empty ? { verified: true, has_replay: false, confirmed_empty: true, video_count: 0 } : null;
    };

    const probeAllReplays = async (force = false) => {
      if (state.probingReplays) return;
      const nowSec = Date.now() / 1000;
      const existing = state.layout.replay_status || {};
      const need = courses.filter(c => {
        if (force) return true;
        const r = existing[c.pku_course_id];
        return !r?.verified || (!r.has_replay && !r.confirmed_empty) || !r.checked_at || (nowSec - r.checked_at) > 21600;
      });
      if (!need.length) return;
      state.probingReplays = true;
      renderBoard();

      const updates = {};
      const concurrency = 4;
      let idx = 0;
      const worker = async () => {
        while (idx < need.length) {
          const cur = need[idx++];
          const res = await probeSingleCourseReplay(cur.pku_course_id);
          if (!board.isConnected) return;
          // 网络故障不是空列表；继续显示上次核实过的回放，过期状态下次仍会重试。
          if (!res) continue;
          updates[cur.pku_course_id] = res;
          state.layout.replay_status = {
            ...(state.layout.replay_status || {}),
            [cur.pku_course_id]: { ...res, checked_at: Date.now() / 1000 },
          };
          renderBoard();
        }
      };
      // 教学网重写了 Array.from，忽略第二个参数，必须显式启动检测任务。
    const tasks = [];
    for (let i = 0; i < Math.min(concurrency, need.length); i++) tasks.push(worker());
    await Promise.all(tasks);
      state.probingReplays = false;
      if (Object.keys(updates).length && typeof api.pku_update_home_replays === 'function') {
        const res = await api.pku_update_home_replays(updates);
        if (res?.replay_status) state.layout.replay_status = { ...res.replay_status, ...state.layout.replay_status };
      }
      renderBoard();
    };

    // 1. 先加载本地已缓存分类与回放状态，0 延迟秒渲染
    state.layout = initial;
    renderBoard();
    hostContainer.prepend(board);
    setOrigVisible(showOriginal);

    // 2. 若有新课程尚未分类，调用后端大模型自动分类并永久缓存
    const ccNow = state.layout.course_category || {};
    probeAllReplays(false).catch(err => console.warn('回放检测失败', err));
    const hasUnclassified = courses.some(c => !ccNow[c.pku_course_id] ||
      (isPolitics(c) && ccNow[c.pku_course_id] !== '思政课' && !initial.manual_overrides?.includes(c.pku_course_id)));
    if (hasUnclassified && typeof api.pku_classify_home_courses === 'function') {
      state.classifying = true;
      renderBoard();
      Promise.resolve().then(() => api.pku_classify_home_courses(
        courses.map(c => ({ pku_course_id: c.pku_course_id, name: c.raw_name })),
        false,
      )).then(clsRes => {
        if (clsRes && !clsRes.error) state.layout = { ...clsRes, replay_status: state.layout.replay_status };
      }).catch(err => console.warn('课程分类失败', err)).finally(() => {
        if (!board.isConnected) return;
        state.classifying = false;
        renderBoard();
      });
    }
    return { board, restore: () => hiddenOriginals.forEach(el => { el.style.display = ''; }) };
  }

  function watchHomeCourseOrganizer() {
    const preferences = { showOriginal: false, collapsed: new Set() };
    let current = null, timer, busy = false, retry = 400;
    const schedule = (delay = 100) => {
      if (timer && delay !== 0) return;
      clearTimeout(timer);
      timer = setTimeout(() => { timer = null; refresh(); }, delay);
    };
    const refresh = async () => {
      if (busy) return;
      const before = extractHomeCourseList();
      const signature = JSON.stringify(before.courses);
      if (current && current.board.isConnected && current.board.parentElement === before.hostContainer &&
          current.signature === signature && current.lists.length === before.origLists.length &&
          current.lists.every((el, i) => el === before.origLists[i])) return;
      if (current) {
        current.restore();
        current.board.remove();
        current = null;
      }
      if (!before.hostContainer || !before.courses.length) return;
      busy = true;
      try {
        const api = await waitPyApi(5000);
        if (!api?.pku_get_home_layout) throw Error('桥接尚未就绪');
        let deadline;
        const layout = await Promise.race([
          api.pku_get_home_layout(),
          new Promise((_, reject) => {
            deadline = setTimeout(() => reject(Error('读取分类布局超时')), 8000);
          }),
        ]).finally(() => clearTimeout(deadline));
        if (!layout?.categories?.length || layout.error) throw Error('分类布局暂不可用');
        // 等待桥接期间，教学网可能已经替换了整个课程模块。
        const latest = extractHomeCourseList();
        if (!latest.hostContainer || !latest.courses.length) return;
        current = { ...mountHomeCourseOrganizer(latest, api, layout, preferences),
                    signature: JSON.stringify(latest.courses), lists: latest.origLists };
        retry = 400;
      } catch (err) {
        console.warn('课程面板加载失败，将重试', err);
        schedule(retry);
        retry = Math.min(5000, retry * 2);
      } finally {
        busy = false;
      }
    };
    const obs = new MutationObserver(records => {
      if (records.some(r => !current?.board.contains(r.target))) schedule();
    });
    obs.observe(document.documentElement, { childList: true, subtree: true, characterData: true,
                                         attributes: true, attributeFilter: ['href'] });
    window.addEventListener('pywebviewready', () => schedule(0));
    refresh();
  }

  // ======================== 8. 课程左边栏：仅检测 9 个目标栏目，空内容/系统无用栏隐藏 + 底部展开开关 ========================
  const PRUNABLE_SIDEBAR_ITEMS = new Set([
    '课堂实录', '课程作业', '答疑讨论', '口语训练',
    '协作小组', '学习日志', '个人成绩', '教学工具', '系统帮助',
  ]);
  // 教学工具 / 系统帮助 属于每门课千篇一律的 Blackboard 系统固定入口，无课程实质内容，默认折叠进底部开关
  const ALWAYS_COLLAPSE_SIDEBAR_ITEMS = new Set(['教学工具', '系统帮助']);

  const EMPTY_PAGE_PATTERNS = /找不到条目|没有要显示的|没有可用|暂无训练任务|暂无(?:内容|记录|数据|通知|作业|成绩|讨论|小组|日志)|未找到(?:任何)?|无内容|无项目|还没有(?:任何|创建|发布)|当前没有|Nothing to display|No items found|no content|There are no|not available/i;

  async function fetchSidebarDoc(url, maxHops = 3) {
    let cur = url;
    for (let hop = 0; hop <= maxHops; hop++) {
      let parsed;
      try { parsed = new URL(cur, location.href); } catch (_) { return { crossOrigin: false, doc: null, finalUrl: cur, status: 0, err: 'bad_url' }; }
      if (parsed.origin !== location.origin) return { crossOrigin: true, doc: null, finalUrl: parsed.href, status: 0, err: 'cross_origin' };
      let resp;
      try {
        const ctrl = typeof AbortController === 'function' ? new AbortController() : null;
        const timer = ctrl ? setTimeout(() => ctrl.abort(), 8000) : null;
        resp = await fetch(parsed.href, { credentials: 'include', signal: ctrl ? ctrl.signal : undefined });
        if (timer) clearTimeout(timer);
      } catch (err) {
        // 302 跳转到跨域外链（如口语训练/外部 LTI）时浏览器 fetch 会直接抛 TypeError
        return { crossOrigin: true, doc: null, finalUrl: parsed.href, status: 0, err: String(err?.message || err) };
      }
      const finalUrl = resp.url || parsed.href;
      try {
        if (new URL(finalUrl).origin !== location.origin) {
          return { crossOrigin: true, doc: null, finalUrl, status: resp.status, err: 'redirect_cross_origin' };
        }
      } catch (_) {}
      if (!resp.ok) return { crossOrigin: false, doc: null, finalUrl, status: resp.status, err: `http_${resp.status}` };
      const html = await resp.text();
      const doc = new DOMParser().parseFromString(html, 'text/html');

      // 仅当页面本身没有正文容器（属于中转跳板页）时，才尝试跟踪 meta refresh / JS 跳转 / iframe；
      // 绝不在已有 #containerdiv/#contentPanel 的正常页面里误匹配导航脚本中的 location.href！
      const hasPageContainer = Boolean(doc.querySelector(
        '#containerdiv, #contentPanel, #content_listContainer, #listContainer_databody, #grades_wrapper, .grades_wrapper, #pageTitleDiv'
      ));
      let nextUrl = '';
      if (!hasPageContainer) {
        const meta = doc.querySelector('meta[http-equiv="refresh" i]');
        if (meta) {
          const m = (meta.getAttribute('content') || '').match(/url\s*=\s*['"]?([^'">\s]+)/i);
          if (m) nextUrl = absUrl(m[1], finalUrl);
        }
        if (!nextUrl && html.length < 12000) {
          const jm = html.match(/(?:window|top|self|document)?\.location(?:\.href)?\s*=\s*['"]([^'"]+)['"]/i)
            || html.match(/location\.replace\(\s*['"]([^'"]+)['"]\s*\)/i);
          if (jm && !/^javascript:/i.test(jm[1]) && !jm[1].startsWith('#') && /\/webapps\//i.test(jm[1])) {
            nextUrl = absUrl(jm[1], finalUrl);
          }
        }
        if (!nextUrl) {
          const ifr = doc.querySelector('iframe[src], frame[src]');
          if (ifr) {
            const s = ifr.getAttribute('src') || '';
            if (s && !/^javascript:/i.test(s) && !/^about:/i.test(s)) nextUrl = absUrl(s, finalUrl);
          }
        }
      }
      if (nextUrl && nextUrl !== cur && nextUrl !== finalUrl) {
        cur = nextUrl;
        continue;
      }
      return { crossOrigin: false, doc, finalUrl, status: resp.status, err: '' };
    }
    return { crossOrigin: false, doc: null, finalUrl: cur, status: 0, err: 'max_hops' };
  }

  async function probeSidebarItemIsEmpty(label, url) {
    if (ALWAYS_COLLAPSE_SIDEBAR_ITEMS.has(label)) return { empty: true, why: 'system_tool' };
    try {
      const got = await fetchSidebarDoc(url, 3);
      if (!got) return { empty: false, why: 'no_resp' };
      if (got.crossOrigin) {
        // 口语训练跳转到外链平台时无本地课程任务，默认收起
        return { empty: label === '口语训练', why: got.err || 'cross_origin' };
      }
      const doc = got.doc;
      if (!doc) return { empty: false, why: got.err || `status_${got.status}` };

      if (label === '课堂实录') {
        const vids = parseVideoListDoc(doc, got.finalUrl);
        if (vids.length > 0) return { empty: false, why: `videos=${vids.length}` };
        const nPlay = doc.querySelectorAll('a[href*="playVideo.action"]').length;
        return { empty: nPlay === 0, why: `playLinks=${nPlay}` };
      }

      const main = doc.querySelector('#containerdiv') || doc.querySelector('#contentPanel, #content, main') || doc.body;
      const bodyText = ((main || doc.body)?.textContent || '').replace(/\s+/g, ' ').trim();

      // 优先命中明确空状态提示（如「找不到条目。」「暂无训练任务，可进行自主学习」「没有要显示的内容。」）
      if (EMPTY_PAGE_PATTERNS.test(bodyText)) return { empty: true, why: 'empty_text' };

      if (label === '课程作业') {
        const n = (main || doc).querySelectorAll('#content_listContainer > li, a[href*="uploadAssignment"]').length;
        return { empty: n === 0, why: `hw=${n}` };
      }

      if (label === '答疑讨论') {
        const n = (main || doc).querySelectorAll(
          'a[href*="listThreads"], a[href*="forum_id="], a[href*="message_frame"], .dbThread, .forumRow'
        ).length;
        return { empty: n === 0, why: `forums=${n}` };
      }

      if (label === '个人成绩') {
        const n = (main || doc).querySelectorAll(
          '.grades_wrapper .sortable_item_row, .gradeTableNew .gradable_item_row, #grades_wrapper .sortable_item_row, #grades_wrapper .calculatedRow'
        ).length;
        return { empty: n === 0, why: `grades=${n}` };
      }

      if (label === '协作小组') {
        // 过滤北大教务系统自动创建的「X班(系统) / CREATE BY BDJIAOWU」占位小组，只有真正人工创建的协作小组才算有内容
        const rows = Array.from((main || doc).querySelectorAll(
          'tbody[id*="databody"] tr:not(.noItems), #content_listContainer > li, .groupItem, #listContainer_databody > tr, #pageList > li, .buildList > li'
        ));
        const realGroups = rows.filter(el => {
          const t = (el.textContent || '').replace(/\s+/g, ' ').trim();
          if (!t) return false;
          if (/CREATE\s+BY\s+BDJIAOWU|\(\s*系统\s*\)|（\s*系统\s*）/i.test(t)) return false;
          return true;
        });
        return { empty: realGroups.length === 0, why: `groups=${realGroups.length}/${rows.length}` };
      }

      if (label === '学习日志') {
        const n = (main || doc).querySelectorAll(
          'a[href*="journal_id="], a[href*="viewJournal"], a[href*="viewBlog"], .blog_entry, .journalEntry'
        ).length;
        return { empty: n === 0, why: `journals=${n}` };
      }

      if (label === '口语训练') {
        const n = (main || doc).querySelectorAll(
          '#content_listContainer > li, tbody[id*="databody"] tr:not(.noItems), .task-item, .assignment-item'
        ).length;
        return { empty: n === 0, why: `oral=${n}` };
      }

      return { empty: false, why: 'unknown' };
    } catch (err) {
      return { empty: false, why: 'err:' + String(err?.message || err) };
    }
  }

  async function pruneEmptyCourseSidebar(forceReprobe = false) {
    const menu = document.querySelector('#courseMenuPalette_contents');
    if (!menu) return;

    const seenLi = new Set();
    const targets = [];
    let detectedCid = parseCourseIdFromUrl(location.href);
    const links = Array.from(menu.querySelectorAll('a[href]'));
    for (const a of links) {
      const li = a.closest('li');
      if (!li || li.id === 'l2tEmptyNavToggle' || seenLi.has(li)) continue;
      const href = absUrl(a.getAttribute('href') || '', location.href);
      if (!detectedCid) detectedCid = parseCourseIdFromUrl(href);
      const label = (a.textContent || '').trim().replace(/\s*\(空\)\s*$/, '').trim();
      if (!PRUNABLE_SIDEBAR_ITEMS.has(label)) continue;
      seenLi.add(li);
      // 即便用户刚好点进了一个空栏目，也依然计入待隐藏列表（仅不阻断当前页浏览）
      const isActive = li.classList.contains('active') || href === location.href;
      targets.push({ li, a, label, href, isActive });
    }
    if (!targets.length || !detectedCid) return;
    const cid = detectedCid;

    const cacheKey = `__l2t_nav_empty_v5_${cid}`;
    let emptyMap = null;
    let debugMap = {};
    if (!forceReprobe) {
      try {
        const raw = sessionStorage.getItem(cacheKey);
        if (raw) {
          const parsed = JSON.parse(raw);
          if (parsed && parsed.ts && (Date.now() - parsed.ts) < 1800000 && parsed.map) {
            emptyMap = parsed.map;
            debugMap = parsed.debug || {};
          }
        }
      } catch (_) {}
    }

    let probingNow = false;
    const applyVisibility = (map, expanded = false) => {
      let hiddenCount = 0;
      for (const t of targets) {
        const isEmpty = Boolean(map[t.label]);
        t.li.querySelectorAll('.l2t-nav-empty-tag').forEach(el => el.remove());
        if (isEmpty) {
          hiddenCount += 1;
          if (expanded) {
            t.li.classList.remove('l2t-nav-hidden');
            t.li.style.removeProperty('display');
            t.li.classList.add('l2t-nav-dimmed');
            const tag = document.createElement('span');
            tag.className = 'l2t-nav-empty-tag';
            tag.textContent = '(空)';
            t.a.appendChild(tag);
          } else {
            t.li.classList.add('l2t-nav-hidden');
            t.li.style.setProperty('display', 'none', 'important');
            t.li.classList.remove('l2t-nav-dimmed');
          }
        } else {
          t.li.classList.remove('l2t-nav-hidden', 'l2t-nav-dimmed');
          t.li.style.removeProperty('display');
        }
      }

      const oldToggle = document.getElementById('l2tEmptyNavToggle');
      if (oldToggle) oldToggle.remove();
      if (hiddenCount > 0 || probingNow) {
        const dbgTip = Object.entries(debugMap).map(([k, v]) => `${k}:${v}`).join(' | ');
        const li = document.createElement('li');
        li.id = 'l2tEmptyNavToggle';
        li.innerHTML = `
          <button type="button" data-nav-expand="1">${probingNow ? `检测空栏目中 (${hiddenCount})…` : (expanded ? `收起空栏目 (${hiddenCount}) ▴` : `展开空栏目 (${hiddenCount}) ▾`)}</button>
          <button type="button" data-nav-reprobe="1" title="${esc(dbgTip ? `重新检测空栏目（${dbgTip}）` : '重新检测空栏目')}">↻</button>
        `;
        li.querySelector('[data-nav-expand]')?.addEventListener('click', () => {
          applyVisibility(map, !expanded);
        });
        li.querySelector('[data-nav-reprobe]')?.addEventListener('click', () => {
          pruneEmptyCourseSidebar(true);
        });
        menu.appendChild(li);
      }
    };

    if (emptyMap) {
      applyVisibility(emptyMap, false);
      return;
    }

    // 帧 0 立刻隐藏「教学工具 / 系统帮助」，其余栏目边测边藏、零闪烁
    const freshMap = {};
    for (const t of targets) {
      if (ALWAYS_COLLAPSE_SIDEBAR_ITEMS.has(t.label)) {
        freshMap[t.label] = true;
        debugMap[t.label] = 'system_tool';
      }
    }
    probingNow = true;
    applyVisibility(freshMap, false);

    // 并发探测剩余栏目内容状态并写入会话缓存
    const needProbe = targets.filter(t => !ALWAYS_COLLAPSE_SIDEBAR_ITEMS.has(t.label));
    let idx = 0;
    const concurrency = 4;
    const worker = async () => {
      while (idx < needProbe.length) {
        const t = needProbe[idx++];
        const r = await probeSidebarItemIsEmpty(t.label, t.href);
        freshMap[t.label] = Boolean(r.empty);
        debugMap[t.label] = `${r.empty ? '空' : '留'}(${r.why})`;
        if (freshMap[t.label]) applyVisibility(freshMap, false);
      }
    };
    // 教学网重写了 Array.from，忽略第二个参数，必须显式启动检测任务。
    const tasks = [];
    for (let i = 0; i < Math.min(concurrency, needProbe.length); i++) tasks.push(worker());
    await Promise.all(tasks);
    probingNow = false;
    window.__L2T_NAV_DEBUG__ = { cid, map: freshMap, debug: debugMap };
    try {
      sessionStorage.setItem(cacheKey, JSON.stringify({ ts: Date.now(), map: freshMap, debug: debugMap }));
    } catch (_) {}
    applyVisibility(freshMap, false);
  }

  function watchCourseSidebar() {
    const run = () => {
      const m = document.querySelector('#courseMenuPalette_contents');
      if (m && m.querySelector('a[href]')) {
        pruneEmptyCourseSidebar(false).catch(() => {});
        return true;
      }
      return false;
    };
    if (run()) return;
    const obs = new MutationObserver(() => {
      if (run()) obs.disconnect();
    });
    if (document.body) obs.observe(document.body, { childList: true, subtree: true });
    setTimeout(() => obs.disconnect(), 10000);
  }

  function boot() {
    mountTopCapsule();
    mountFastNavigation();
    if (/videoList\.action/i.test(HREF)) {
      takeoverVideoListPage(HREF, { spaMode: false });
      // 延迟侧边栏空项探测，避免在首次载入时与教学网页面资源及 pywebviewready 争抢连接
      setTimeout(watchCourseSidebar, 1200);
    } else {
      watchCourseSidebar();
      if (/portal\/execute\/tabs/i.test(HREF) || location.pathname === '/' || /tabAction/i.test(HREF)) {
        watchHomeCourseOrganizer();
        setTimeout(crawlHomeCourses, 2500);
      }
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
