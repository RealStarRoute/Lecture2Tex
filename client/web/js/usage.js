import { apiGet, esc } from './api.js';

const $ = (id) => document.getElementById(id);
const state = { bound: false, period: 'day', data: null };

function usageAmount(row) {
  if (!row || row.cost_cny == null) return '未定价';
  const missing = Number(row.unpriced_ok || 0);
  if (missing && missing === row.requests) return '未定价';
  return fmtYuan(row.cost_cny) + (missing ? '（另有 ' + missing + ' 次未定价）' : '');
}

function fmtYuan(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return '—';
  const a = Math.abs(n);
  if (a === 0) return '¥0.00';
  if (a < 0.01) return '¥' + n.toFixed(Math.abs(n) < 0.0001 ? 6 : 4);
  if (a < 100) return '¥' + n.toFixed(2);
  return '¥' + n.toFixed(1);
}

const fmtInt = (v) => (Number(v) || 0).toLocaleString('zh-CN');
const shortTs = (iso) => String(iso || '').slice(5, 16);
const shortText = (s, n) => { s = String(s || ''); return s.length > n ? s.slice(0, n) + '…' : s; };
const stageShort = (s) => (s === '（未标注阶段）' ? '未标注' : (s || '').split('（')[0]);

function fmtTokensShort(prompt, completion) {
  const total = (Number(prompt) || 0) + (Number(completion) || 0);
  if (total >= 1_000_000) return (total / 1_000_000).toFixed(2) + 'M tok';
  if (total >= 1_000) return (total / 1_000).toFixed(1) + 'k tok';
  return `${fmtInt(total)} tok`;
}

/* ---------------- 顶部合计卡片（累计 / 本月 / 本周 / 今日） ---------------- */
function renderStats(ov) {
  const cards = ov.summary_cards || {};
  const all = cards.all_time || ov.totals || {};
  const month = cards.month || {};
  const week = cards.week || {};
  const today = cards.today || {};
  const card = (title, item, subPrefix) => `
    <div class="stat">
      <b>${usageAmount(item)}</b>
      <span>${esc(title)} · ${fmtInt(item.ok || 0)} 次 · ${fmtTokensShort(item.prompt_tokens, item.completion_tokens)}${subPrefix ? `（${esc(subPrefix)}）` : ''}</span>
    </div>`;
  $('usageStats').innerHTML = [
    card('累计合计', all, ''),
    card('本月费用', month, month.label || ''),
    card('本周费用', week, week.label || ''),
    card('今日费用', today, today.label || ''),
  ].join('');
}

/* ---------------- 每天 / 每周 / 每月费用趋势 ---------------- */
function renderTrend() {
  const ov = state.data;
  const box = $('usageTrend');
  if (!ov || !box) return;
  const meta = {
    day: { title: '每天费用（元）', list: ov.by_day || [], unit: '天' },
    week: { title: '每周费用（元）', list: ov.by_week || [], unit: '周' },
    month: { title: '每月费用（元）', list: ov.by_month || [], unit: '个月' },
  }[state.period] || { title: '每天费用（元）', list: ov.by_day || [], unit: '天' };

  $('usageTrendTitle').textContent = meta.title;
  const t = ov.totals || {};
  const daysSel = $('usageDays') ? $('usageDays').value : '30';
  const spanLabel = daysSel === 'all' ? '全部时间' : `最近 ${daysSel} 天`;
  $('usageTrendMeta').textContent = meta.list.length
    ? `${spanLabel}合计 ${usageAmount(t)} · ${fmtInt(t.ok || 0)} 次成功调用（共 ${meta.list.length} ${meta.unit}）`
    : `${spanLabel}暂无成功调用`;

  if (!meta.list.length) {
    box.innerHTML = '<div class="ro-empty">这段时间还没有成功的云端 API 调用。</div>';
    return;
  }
  const max = Math.max(...meta.list.map((d) => Number(d.cost_cny) || 0), 1e-9);
  const step = meta.list.length > 16 ? Math.ceil(meta.list.length / 12) : 1;
  box.innerHTML = meta.list.map((d, i) => {
    const cost = Number(d.cost_cny) || 0;
    const h = cost > 0 ? Math.max(4, Math.round((cost / max) * 100)) : 2;
    const tipKey = state.period === 'week' ? `${d.key} (${d.label})` : d.key;
    const tip = `${tipKey}：${usageAmount(d)} · ${fmtInt(d.requests)} 次 · 输入 ${fmtInt(d.prompt_tokens)} / 输出 ${fmtInt(d.completion_tokens)}`;
    const xLabel = i % step === 0 ? esc(d.label || d.key) : '';
    return `<div class="cbar" title="${esc(tip)}">
      <em class="cbar-val">${meta.list.length <= 12 && cost > 0 ? esc(fmtYuan(cost)) : ''}</em>
      <i style="height:${h}%"></i>
      <span>${xLabel}</span>
    </div>`;
  }).join('');
}

/* ---------------- 各阶段费用 ---------------- */
function renderStages(stages) {
  const box = $('usageStages');
  $('usageStagesMeta').textContent = stages.length ? `共 ${stages.length} 个阶段` : '';
  if (!stages.length) {
    box.innerHTML = '<div class="ro-empty">还没有数据。使用讲义生成、纯语音总结、有问必答或刷题出题后，这里会按阶段展示费用占比。</div>';
    return;
  }
  box.innerHTML = stages.map((s) => `
    <div class="sbar">
      <span title="${esc(s.stage)}">${esc(shortText(stageShort(s.stage), 18))}</span>
      <div class="track"><i style="width:${Math.round((s.share || 0) * 100)}%"></i></div>
      <span class="val">${usageAmount(s)} · ${Math.round((s.share || 0) * 100)}% · ${fmtInt(s.requests)} 次</span>
    </div>`).join('');
}

/* ---------------- 各视频费用 ---------------- */
function renderVideos(videos) {
  const body = $('usageVideos');
  $('usageVideosMeta').textContent = videos.length ? `共 ${videos.length} 个视频 / 任务（按最近调用排序）` : '';
  if (!videos.length) {
    body.innerHTML = '<tr><td colspan="6" class="ro-empty">还没有按视频记账的数据。</td></tr>';
    return;
  }
  body.innerHTML = videos.map((v) => `
    <tr>
      <td title="${esc(v.job)}">${esc(shortText(v.job, 42))}</td>
      <td class="num">${fmtInt(v.requests)}</td>
      <td class="num" title="其中缓存命中 ${fmtInt(v.cached_tokens)}">${fmtInt(v.prompt_tokens)}</td>
      <td class="num">${fmtInt(v.completion_tokens)}</td>
      <td class="num"><b>${usageAmount(v)}</b></td>
      <td class="num">${esc(shortTs(v.last_iso))}</td>
    </tr>`).join('');
}

/* ---------------- 最近调用 ---------------- */
function renderRecent(recent) {
  const body = $('usageRecent');
  $('usageRecentMeta').textContent = recent.length ? `显示最近 ${recent.length} 条` : '';
  if (!recent.length) {
    body.innerHTML = '<tr><td colspan="8" class="ro-empty">还没有调用记录。</td></tr>';
    return;
  }
  body.innerHTML = recent.map((r) => {
    const badge = r.status === 'ok'
      ? '<span class="badge ok">成功</span>'
      : `<span class="badge bad" title="${esc(r.error)}">失败 ${r.http_status ?? ''}</span>`;
    const tierTag = r.price_source === 'gateway_estimate' ? ' <span class="conf low">估算</span>' : r.tier === 'peak' ? ' <span class="conf mid">峰</span>'
      : (r.tier === 'offpeak' ? ' <span class="conf low">谷</span>'
        : (r.price_source === 'custom' ? ' <span class="conf low">自定义</span>'
          : (r.price_source === 'api' ? ' <span class="conf low">实付</span>' : '')));
    const hasBilledError = r.status !== 'ok' && ((r.cost_cny != null && Number(r.cost_cny) > 0) || Number(r.prompt_tokens) > 0 || Number(r.completion_tokens) > 0);
    const costCell = (r.status !== 'ok' && !hasBilledError) ? '—'
      : (r.cost_cny == null ? '<span class="hint" title="未知模型，可在设置中填入单价">未定价</span>' : fmtYuan(r.cost_cny));
    return `<tr>
      <td class="num">${esc(shortTs(r.created_iso))}</td>
      <td title="${esc(r.job)}">${esc(shortText(r.job, 26))}</td>
      <td title="${esc(r.stage)}">${esc(shortText(stageShort(r.stage), 22))}</td>
      <td>${esc(shortText(r.model, 22))}${tierTag}</td>
      <td class="num">${fmtInt(r.prompt_tokens)}</td>
      <td class="num">${fmtInt(r.completion_tokens)}</td>
      <td class="num">${costCell}</td>
      <td>${badge}</td>
    </tr>`;
  }).join('');
}

function renderPricingNote(ov) {
  const el = $('usagePriceNote');
  if (!el) return;
  const p = ov.pricing || {};
  const parts = [];
  if (p.active_model) {
    if (p.custom_prompt != null || p.custom_completion != null) {
      parts.push(`当前设置模型 ${p.active_model} 已启用自定义单价（输入 ¥${p.custom_prompt ?? 0} / 输出 ¥${p.custom_completion ?? 0} 每百万 token）`);
    } else {
      parts.push(`当前设置模型：${p.active_model}`);
    }
  }
  if ((ov.totals || {}).unpriced_ok > 0) {
    parts.push(`有 ${fmtInt(ov.totals.unpriced_ok)} 次调用为未内置定价模型，可在右上角「设置」中填入输入/输出单价`);
  }
  parts.push(p.note || '');
  el.textContent = parts.filter(Boolean).join(' · ');
}

export async function loadUsage() {
  bindUsage();
  const q = new URLSearchParams({ days: ($('usageDays') && $('usageDays').value) || '30' });
  try {
    const ov = await apiGet('/api/usage/overview?' + q);
    state.data = ov;
    renderStats(ov);
    renderTrend();
    renderStages(ov.by_stage || []);
    renderVideos(ov.videos || []);
    renderRecent(ov.recent || []);
    renderPricingNote(ov);
  } catch (e) {
    $('usageStats').innerHTML = `<div class="ro-error">加载失败：${esc(e.message)}</div>`;
  }
}

function exportCsv() {
  const q = new URLSearchParams({ days: ($('usageDays') && $('usageDays').value) || '30' });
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
  $('usageRefresh').addEventListener('click', loadUsage);
  $('usageExport').addEventListener('click', exportCsv);
  const tabs = $('usagePeriodTabs');
  if (tabs) {
    tabs.addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-period]');
      if (!btn) return;
      state.period = btn.dataset.period || 'day';
      tabs.querySelectorAll('button[data-period]').forEach((b) => b.classList.toggle('active', b === btn));
      renderTrend();
    });
  }
}
