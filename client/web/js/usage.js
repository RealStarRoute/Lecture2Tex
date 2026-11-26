import { apiGet, apiPost, esc, showToast, fmtTime } from './api.js';

const $ = (id) => document.getElementById(id);
const state = { bound: false, fresh: null };

const fmtYuan = (v) => '¥' + (Math.abs(Number(v) || 0) >= 100 ? (Number(v) || 0).toFixed(1) : (Number(v) || 0).toFixed(2));
const fmtInt = (v) => (Number(v) || 0).toLocaleString('zh-CN');
const fmtCredits = (v) => (Math.round((Number(v) || 0) * 10) / 10).toLocaleString('zh-CN');
const shortTs = (iso) => String(iso || '').slice(5, 16);
const shortText = (s, n) => { s = String(s || ''); return s.length > n ? s.slice(0, n) + '…' : s; };
const stageShort = (s) => (s === '（未标注阶段）' ? '未标注' : (s || '').split('（')[0]);

async function copyText(text, tip) {
  try {
    await navigator.clipboard.writeText(text);
    showToast(tip || '已复制');
  } catch (e) {
    showToast('复制失败：' + e.message, false);
  }
}

/* ---------------- 接入信息：中转 Key 与余额 ---------------- */
function renderKey(key) {
  const box = $('keyBody');
  if (!box) return;
  const bal = key.balance || { granted: 0, used: 0, remaining: 0 };
  const pct = bal.granted > 0 ? Math.max(0, Math.min(100, Math.round(bal.remaining / bal.granted * 100))) : 0;
  const fresh = state.fresh && key.key && state.fresh.id === key.key.id ? state.fresh : null;
  const models = (key.models || []).map((m) => {
    const rate = (u, name) => (u && u[name] != null ? Number(u[name]).toFixed(2) : '—');
    const prompt = m.peak ? `${rate(m.peak, 'prompt')} / ${rate(m.offpeak, 'prompt')}` : rate(m.flat, 'prompt');
    const cached = m.peak ? `${rate(m.peak, 'cached_prompt')} / ${rate(m.offpeak, 'cached_prompt')}` : rate(m.flat, 'cached_prompt');
    const completion = m.peak ? `${rate(m.peak, 'completion')} / ${rate(m.offpeak, 'completion')}` : rate(m.flat, 'completion');
    return `<tr><td>${esc(m.id)}</td><td class="num">${prompt}</td><td class="num">${cached}</td><td class="num">${completion}</td></tr>`;
  }).join('');
  box.innerHTML = `
    <div class="key-row"><span>接入地址</span>
      <div class="row"><input class="grow" readonly value="${esc(key.base_url)}" spellcheck="false">
        <button type="button" data-copy="${esc(key.base_url)}">复制</button></div>
    </div>
    <div class="key-row"><span>API Key</span>
      <div>${key.key
        ? `<code class="key-prefix">${esc(key.key.prefix)}••••••••••</code>
           <span class="hint">${esc(key.key.name || '默认')} · 生成于 ${esc(fmtTime(key.key.created_at))}</span>`
        : '<span class="hint">还没有中转 Key，点下面生成。</span>'}</div>
    </div>
    <div class="key-row"><span>积分余额</span>
      <div><b>${fmtCredits(bal.remaining)}</b> <span class="hint">/ ${fmtCredits(bal.granted)} · 已用 ${fmtCredits(bal.used)} · 1 积分 = ¥${key.credit_unit_cny}</span>
        <div class="quota-bar"><i style="width:${pct}%"></i></div>
      </div>
    </div>
    ${fresh ? `
    <div class="newkey">
      <b>新 Key 只显示这一次</b>，请立即复制保存：
      <code>${esc(fresh.key)}</code>
      <div class="row"><button type="button" class="primary" data-copy="${esc(fresh.key)}">复制 Key</button></div>
    </div>` : ''}
    <div class="row" style="margin-top:10px">
      <button type="button" class="primary" data-gen="1">${key.key ? '重置 Key（旧 Key 立即失效）' : '生成 API Key'}</button>
      ${key.key ? '<button type="button" data-revoke="1">撤销 Key</button>' : ''}
      <span class="badge ${key.configured ? 'ok' : 'bad'}">${key.configured ? '服务端上游已配置' : '⚠ 服务端未配上游模型 Key'}</span>
    </div>
    <p class="hint" style="margin-top:10px">客户端里把 OCR/写稿的 base_url 改成上面的接入地址、API Key 换成中转 Key 即可；费用按调用时刻的高峰/闲时价折算。</p>
    <p class="hint">${esc(key.price_note)}</p>
    <table class="ro-table key-models">
      <thead><tr><th>开放模型</th><th>输入（高峰/闲时）</th><th>缓存命中</th><th>输出</th></tr></thead>
      <tbody>${models || '<tr><td colspan="4" class="ro-empty">价目表为空</td></tr>'}</tbody>
    </table>
    <p class="hint" style="margin-top:6px">单价：元 / 百万 token。不在表里的模型不会被中转。</p>`;
  if (state.fresh && !fresh) state.fresh = null;
}

async function genKey() {
  const name = prompt('给这把 Key 起个名字（可留空）：', '') ?? null;
  if (name === null) return;
  try {
    const res = await apiPost('/api/relay/key', { name });
    state.fresh = res;
    showToast('Key 已生成');
    await loadUsage();
  } catch (e) {
    showToast(e.message, false);
  }
}
async function revokeKey() {
  if (!confirm('撤销当前 Key？正在使用它的客户端会立刻 401。')) return;
  try {
    await apiPost('/api/relay/key/revoke', {});
    state.fresh = null;
    showToast('已撤销');
    await loadUsage();
  } catch (e) {
    showToast(e.message, false);
  }
}

/* ---------------- 管理员：额度发放 ---------------- */
async function loadAdmin() {
  const body = $('usageAdminUsers');
  try {
    const { users } = await apiGet('/api/relay/users');
    if (!users.length) {
      body.innerHTML = '<tr><td colspan="7" class="ro-empty">还没有账号领过 Key。</td></tr>';
      return;
    }
    body.innerHTML = users.map((u) => `
      <tr>
        <td>${esc(u.owner_id)}</td>
        <td class="num">${fmtCredits(u.granted)}</td>
        <td class="num">${fmtCredits(u.used)}</td>
        <td class="num"><b>${fmtCredits(u.remaining)}</b></td>
        <td class="num">${fmtInt(u.requests)}</td>
        <td>${u.has_key ? '<span class="badge ok">有效</span>' : '<span class="badge">无</span>'}</td>
        <td class="grant-cell"><div class="row">
          <input type="number" min="0" step="50" value="500" data-amount="${esc(u.owner_id)}">
          <button type="button" data-grant="${esc(u.owner_id)}">发放</button>
          <label class="inline-label"><input type="checkbox" data-set="${esc(u.owner_id)}" style="width:auto"> 设为</label>
        </div></td>
      </tr>`).join('');
  } catch (e) {
    body.innerHTML = `<tr><td colspan="7" class="ro-error">${esc(e.message)}</td></tr>`;
  }
}
async function grant(owner, btn) {
  const input = document.querySelector(`[data-amount="${CSS.escape(owner)}"]`);
  const set = document.querySelector(`[data-set="${CSS.escape(owner)}"]`);
  const credits = Number(input && input.value);
  if (!credits && credits !== 0) return;
  btn.disabled = true;
  try {
    const res = await apiPost('/api/relay/quota', { username: owner, credits, set: !!(set && set.checked) });
    showToast(`已${set && set.checked ? '设为' : '发放'} ${fmtCredits(credits)} 积分，余额 ${fmtCredits(res.balance.remaining)}`);
    await Promise.all([loadAdmin(), loadUsage()]);
  } catch (e) {
    showToast(e.message, false);
  } finally {
    btn.disabled = false;
  }
}

/* ---------------- 看板 ---------------- */
function renderStats(t) {
  const failed = (t.errors || 0) + (t.denied || 0);
  $('usageStats').innerHTML = `
    <div class="stat"><b>${fmtYuan(t.cost_cny)}</b><span>费用合计（按价目表估算）</span></div>
    <div class="stat"><b>${fmtCredits(t.credits)}</b><span>折合积分</span></div>
    <div class="stat"><b>${fmtInt(t.ok || 0)}</b><span>次成功调用${failed ? ` · 失败 ${fmtInt(t.errors || 0)}${t.denied ? ` · 额度拒绝 ${fmtInt(t.denied)}` : ''}` : ''}</span></div>
    <div class="stat"><b>${fmtInt(t.prompt_tokens + t.completion_tokens)}</b><span>tokens（输入 ${fmtInt(t.prompt_tokens)} · 输出 ${fmtInt(t.completion_tokens)}）</span></div>`;
}

function renderDaily(days) {
  const box = $('usageDaily');
  if (!days.length) {
    box.innerHTML = '<div class="ro-empty">这段时间还没有成功的调用。</div>';
    return;
  }
  const max = Math.max(...days.map((d) => Number(d.cost_cny) || 0), 1e-9);
  const step = days.length > 16 ? Math.ceil(days.length / 12) : 1;
  box.innerHTML = days.map((d, i) => {
    const cost = Number(d.cost_cny) || 0;
    const h = Math.max(2, Math.round(cost / max * 100));
    return `<div class="cbar" title="${esc(d.day)}：${fmtYuan(cost)} · ${fmtInt(d.requests)} 次">
      <i style="height:${h}%"></i><span>${i % step === 0 ? esc(d.day.slice(5)) : ''}</span></div>`;
  }).join('');
}

function renderStages(stages) {
  const box = $('usageStages');
  if (!stages.length) {
    box.innerHTML = '<div class="ro-empty">还没有数据。跑一个视频后，这里会显示 OCR、互证、写稿各占多少钱。</div>';
    return;
  }
  box.innerHTML = stages.map((s) => `
    <div class="sbar">
      <span title="${esc(s.stage)}">${esc(shortText(stageShort(s.stage), 18))}</span>
      <div class="track"><i style="width:${Math.round((s.share || 0) * 100)}%"></i></div>
      <span class="val">${fmtYuan(s.cost_cny)} · ${Math.round((s.share || 0) * 100)}% · ${fmtInt(s.requests)} 次</span>
    </div>`).join('');
}

function renderVideos(videos) {
  const body = $('usageVideos');
  $('usageVideosMeta').textContent = videos.length ? `共 ${videos.length} 个视频 / 任务（按最近调用排序）` : '';
  if (!videos.length) {
    body.innerHTML = '<tr><td colspan="7" class="ro-empty">还没有按视频记账的数据：流水线经统一 API 跑一个视频后会出现一行。</td></tr>';
    return;
  }
  body.innerHTML = videos.map((v) => `
    <tr>
      <td title="${esc(v.job)}">${esc(shortText(v.job, 42))}</td>
      <td class="num">${fmtInt(v.requests)}</td>
      <td class="num" title="其中缓存命中 ${fmtInt(v.cached_tokens)}">${fmtInt(v.prompt_tokens)}</td>
      <td class="num">${fmtInt(v.completion_tokens)}</td>
      <td class="num">${fmtYuan(v.cost_cny)}</td>
      <td class="num">${fmtCredits(v.credits)}</td>
      <td class="num">${esc(shortTs(v.last_iso))}</td>
    </tr>`).join('');
}

function renderRecent(recent) {
  const body = $('usageRecent');
  $('usageRecentMeta').textContent = recent.length ? `显示最近 ${recent.length} 条` : '';
  if (!recent.length) {
    body.innerHTML = '<tr><td colspan="8" class="ro-empty">还没有调用记录。</td></tr>';
    return;
  }
  body.innerHTML = recent.map((r) => {
    const badge = r.status === 'ok' ? '<span class="badge ok">成功</span>'
      : r.status === 'denied' ? '<span class="badge bad">额度拒绝</span>'
      : `<span class="badge bad" title="${esc(r.error)}">HTTP ${r.http_status ?? '—'}</span>`;
    return `<tr>
      <td class="num">${esc(shortTs(r.created_iso))}</td>
      <td title="${esc(r.job)}">${esc(shortText(r.job, 26))}</td>
      <td title="${esc(r.stage)}">${esc(shortText(stageShort(r.stage), 22))}</td>
      <td>${esc(shortText(r.model, 22))}${r.tier === 'peak' ? ' <span class="conf mid">峰</span>' : (r.tier === 'offpeak' ? ' <span class="conf low">谷</span>' : '')}</td>
      <td class="num">${fmtInt(r.prompt_tokens)}</td>
      <td class="num">${fmtInt(r.completion_tokens)}</td>
      <td class="num">${r.status === 'ok' ? fmtYuan(r.cost_cny) : '—'}</td>
      <td>${badge}</td>
    </tr>`;
  }).join('');
}

export async function loadUsage() {
  bindUsage();
  const q = new URLSearchParams({ days: $('usageDays').value || '30' });
  const all = $('usageAllBox').hidden === false && $('usageAll').checked;
  if (all) q.set('all', '1');
  let key;
  try {
    const [ov, k] = await Promise.all([apiGet('/api/usage/overview?' + q), apiGet('/api/relay/key')]);
    key = k;
    renderStats(ov.totals || {});
    renderDaily(ov.by_day || []);
    renderStages(ov.by_stage || []);
    renderVideos(ov.videos || []);
    renderRecent(ov.recent || []);
  } catch (e) {
    $('usageStats').innerHTML = `<div class="ro-error">加载失败：${esc(e.message)}</div>`;
    $('keyBody').innerHTML = `<div class="ro-error">${esc(e.message)}</div>`;
    return;
  }
  renderKey(key);
  $('usageAllBox').hidden = !key.is_admin;
  $('usageAdminCard').hidden = !key.is_admin;
  if (key.is_admin) await loadAdmin();
}

function exportCsv() {
  const q = new URLSearchParams({ days: $('usageDays').value || '30' });
  if ($('usageAllBox').hidden === false && $('usageAll').checked) q.set('all', '1');
  const a = document.createElement('a');
  a.href = '/api/usage/export.csv?' + q;
  a.download = 'usage.csv';
  a.click();
}

export function bindUsage() {
  if (state.bound) return;
  if (!$('usageDays')) return;
  state.bound = true;
  $('usageDays').addEventListener('change', loadUsage);
  $('usageAll').addEventListener('change', loadUsage);
  $('usageRefresh').addEventListener('click', loadUsage);
  $('usageExport').addEventListener('click', exportCsv);
  $('keyBody').addEventListener('click', (e) => {
    const copy = e.target.closest('[data-copy]');
    if (copy) { copyText(copy.dataset.copy, '已复制到剪贴板'); return; }
    if (e.target.closest('[data-gen]')) { genKey(); return; }
    if (e.target.closest('[data-revoke]')) { revokeKey(); }
  });
  $('usageAdminUsers').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-grant]');
    if (btn) grant(btn.dataset.grant, btn);
  });
}
