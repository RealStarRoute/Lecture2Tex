export async function apiGet(path, opts) {
  const r = await fetch(path, opts);
  const j = await r.json().catch(() => ({ error: '响应解析失败' }));
  if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
  return j;
}
export async function apiPost(path, body) {
  const r = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body || {}),
  });
  const j = await r.json().catch(() => ({ error: '响应解析失败' }));
  if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
  return j;
}

export function esc(s) {
  return String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

export function showToast(msg, ok = true) {
  if (typeof window.toast === 'function') window.toast(msg, ok);
  else console.log(msg);
}

export function fmtSec(s) {
  s = Math.max(0, Math.round(Number(s) || 0));
  const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), sec = s % 60;
  const mm = String(m).padStart(2, '0'), ss = String(sec).padStart(2, '0');
  return h > 0 ? `${h}:${mm}:${ss}` : `${m}:${ss}`;
}

export function fmtTime(ts) {
  if (!ts) return '';
  const d = new Date(Number(ts) * 1000);
  return d.toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' });
}

export function pct(v) {
  return Math.max(0, Math.min(100, Math.round((Number(v) || 0) * 100)));
}

export function importanceLabel(v) {
  v = Number(v) || 0;
  if (v >= 0.8) return `<span class="conf high">高</span>`;
  if (v >= 0.5) return `<span class="conf mid">中</span>`;
  return `<span class="conf low">一般</span>`;
}

export function masteryLabel(v) {
  v = Number(v) || 0;
  if (v >= 0.75) return `<span class="conf high">已掌握</span>`;
  if (v >= 0.4) return `<span class="conf mid">半掌握</span>`;
  return `<span class="conf low">未掌握</span>`;
}

export const STATUS_TEXT = {
  queued: '排队中', extracting: '抽取音频', transcribing: '转写中',
  pipeline: '讲义流水线', summarizing: '总结中', done: '完成',
  error: '失败', cancelled: '已取消',
};
