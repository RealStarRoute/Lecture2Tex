import { apiGet, apiPost, esc, showToast } from './api.js';

const $ = (id) => document.getElementById(id);
const state = { courses: [], jobs: [], items: [], course: '', selected: null };

function setHash(extra) {
  const u = new URLSearchParams((location.hash.split('?')[1] || ''));
  Object.entries(extra).forEach(([k, v]) => { if (v) u.set(k, v); else u.delete(k); });
  const qs = u.toString();
  history.replaceState(null, '', '#/generate' + (qs ? '?' + qs : ''));
}

function fmtDate(ts) {
  if (!ts) return '';
  return new Date(Number(ts) * 1000).toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' });
}

function renderJobs() {
  const sel = $('genJobs');
  let jobs = state.jobs;
  if (state.course) {
    const c = state.courses.find(x => x.id === state.course);
    const name = c ? c.name : '';
    const hit = jobs.filter(j => (j.category || '') === name);
    if (hit.length) jobs = hit;
  }
  sel.innerHTML = jobs.length ? jobs.map(j => {
    const mode = (j.params || {}).mode === 'notes' ? '讲义' : '总结';
    return `<option value="${esc(j.id)}">[${esc(j.category || '未分类')}] ${esc(j.title || j.id)} · ${mode} · ${esc(j.status || '')}</option>`;
  }).join('') : '<option value="">暂无任务，可直接用课程考点生成</option>';
}

function renderList() {
  const box = $('genList');
  $('genCount').textContent = state.items.length ? `共 ${state.items.length} 份` : '';
  if (!state.items.length) {
    box.innerHTML = '<div class="ro-empty">还没有生成资料。左侧选类型和课程，点“生成资料”。</div>';
    return;
  }
  box.innerHTML = state.items.map(it => `
    <div class="gen-item ${it.id === state.selected ? 'on' : ''}" data-gid="${esc(it.id)}">
      <div class="gen-item-main">
        <div class="course-top"><h3>${esc(it.title)}</h3><span class="ro-badge">${esc(it.kind_label || it.kind)}</span></div>
        <div class="sub">${esc(it.course || '全部课程')} · v${it.version || 1} · ${it.sections || 0} 节 · ${it.chars || 0} 字 · ${fmtDate(it.created)}</div>
      </div>
      <div class="gen-links">${(it.files || []).map(f => `<a href="${esc(f.url)}" download>${esc(f.name.replace('notes.', '').toUpperCase())}</a>`).join('')}
        <button type="button" data-preview="${esc(it.id)}">预览</button>
        <button type="button" data-diff="${esc(it.id)}">对比上一版</button>
        <button type="button" class="danger" data-del="${esc(it.id)}">删除</button>
      </div>
    </div>`).join('');
  box.querySelectorAll('button[data-preview]').forEach(b => b.onclick = () => preview(b.dataset.preview));
  box.querySelectorAll('button[data-diff]').forEach(b => b.onclick = () => compare(b.dataset.diff));
  box.querySelectorAll('button[data-del]').forEach(b => b.onclick = async () => {
    if (!confirm('删除这份生成资料？')) return;
    try {
      await apiPost(`/api/generated/${encodeURIComponent(b.dataset.del)}/delete`, {});
      showToast('已删除');
      await loadGenerate();
    } catch (e) { showToast(e.message, false); }
  });
}

function inline(text) {
  return esc(text)
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>')
    .replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2">$1</a>');
}

function mdToHtml(md) {
  const lines = String(md || '').split(/\r?\n/);
  const out = [];
  let table = null;
  const flush = () => { if (table) { out.push(`<table class="ro-table">${table.join('')}</table>`); table = null; } };
  for (const raw of lines) {
    const line = raw.trim();
    if (/^\|/.test(line)) {
      if (/^\|[\s:|-]+\|$/.test(line)) continue;
      const cells = line.replace(/^\||\|$/g, '').split('|').map(x => inline(x.trim()));
      if (!table) table = [];
      const tag = table.length === 0 ? 'th' : 'td';
      table.push(`<tr>${cells.map(c => `<${tag}>${c}</${tag}>`).join('')}</tr>`);
      continue;
    }
    flush();
    if (!line) { out.push(''); continue; }
    if (line.startsWith('### ')) out.push(`<h4>${inline(line.slice(4))}</h4>`);
    else if (line.startsWith('## ')) out.push(`<h3>${inline(line.slice(3))}</h3>`);
    else if (line.startsWith('# ')) out.push(`<h2>${inline(line.slice(2))}</h2>`);
    else if (line.startsWith('> ')) out.push(`<blockquote>${inline(line.slice(2))}</blockquote>`);
    else if (/^[-*] /.test(line)) out.push(`<li>${inline(line.slice(2))}</li>`);
    else if (/^\d+\. /.test(line)) out.push(`<li>${inline(line.replace(/^\d+\.\s*/, ''))}</li>`);
    else out.push(`<p>${inline(line)}</p>`);
  }
  flush();
  return out.join('\n').replace(/(<li>[\s\S]*?<\/li>)(?!\s*<li>)/g, '<ul>$1</ul>');
}

async function preview(gid) {
  state.selected = gid;
  renderList();
  const card = $('genPreviewCard');
  card.hidden = false;
  $('genPreviewTitle').textContent = '加载中…';
  $('genPreviewMeta').textContent = '';
  $('genPreview').innerHTML = '';
  try {
    const it = await apiGet('/api/generated/' + encodeURIComponent(gid));
    $('genPreviewTitle').textContent = it.title;
    $('genPreviewMeta').textContent = `${it.kind_label} · ${it.course || '全部课程'} · ${it.created_text || ''}`;
    $('genPreview').innerHTML = `<div class="gen-downloads">${(it.files || []).map(f => `<a class="button-link" href="${esc(f.url)}" download>下载 ${esc(f.name)}</a>`).join('')}</div>` + mdToHtml(it.markdown || '');
  } catch (e) {
    $('genPreview').innerHTML = `<div class="ro-error">${esc(e.message)}</div>`;
  }
}

async function compare(gid) {
  const cur = state.items.find(x => x.id === gid);
  const prev = state.items.find(x => x.id !== gid && x.kind === cur?.kind && x.course_id === cur?.course_id);
  if (!cur || !prev) { showToast('还没有同类型同课程的上一版可对比', false); return; }
  try {
    const res = await apiGet('/api/generated/diff?left=' + encodeURIComponent(prev.id) + '&right=' + encodeURIComponent(gid));
    $('genPreviewCard').hidden = false;
    $('genPreviewTitle').textContent = `版本对比 v${prev.version || 1} → v${cur.version || 1}`;
    $('genPreviewMeta').textContent = `+${res.added} / -${res.removed}`;
    $('genPreview').innerHTML = `<pre class="diff-pre">${esc(res.diff || '两版内容一致')}</pre>`;
  } catch (e) { showToast(e.message, false); }
}

export async function loadGenerate(params) {
  try {
    state.course = params?.get('course') || state.course || '';
    const [courses, jobs, generated] = await Promise.all([
      apiGet('/api/courses'), apiGet('/api/jobs'), apiGet('/api/generated' + (state.course ? '?course=' + encodeURIComponent(state.course) : '')),
    ]);
    state.courses = courses.courses || [];
    state.jobs = jobs.jobs || [];
    state.items = generated.items || [];
    const sel = $('genCourse');
    sel.innerHTML = '<option value="">全部课程</option>' + state.courses.map(c => `<option value="${esc(c.id)}">${esc(c.name)}</option>`).join('');
    sel.value = state.course;
    $('generateSource').textContent = state.items.length ? `${state.items.length} 份已生成` : '本地模板生成';
    renderJobs();
    renderList();
    const previewId = params?.get('preview') || '';
    const diffId = params?.get('diff') || '';
    if (previewId) await preview(previewId);
    else if (diffId) await compare(diffId);
  } catch (e) {
    $('genList').innerHTML = `<div class="ro-error">${esc(e.message)}</div>`;
  }
}

function syncKind() {
  const kind = $('genKind').value;
  $('genLevelBox').hidden = kind !== 'layered';
  $('genTopicBox').hidden = kind !== 'topic';
  $('genJobsBox').hidden = !['merge', 'layered'].includes(kind);
}

export function bindGenerate() {
  $('genKind').addEventListener('change', syncKind);
  $('genCourse').addEventListener('change', async () => {
    state.course = $('genCourse').value;
    setHash({ course: state.course });
    renderJobs();
  });
  $('genRefresh').addEventListener('click', () => loadGenerate(new URLSearchParams({ course: state.course })));
  $('genPreviewClose').addEventListener('click', () => { $('genPreviewCard').hidden = true; state.selected = null; renderList(); });
  $('genForm').addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const btn = $('genSubmit');
    btn.disabled = true;
    try {
      const jobIds = [...$('genJobs').selectedOptions].map(o => o.value).filter(Boolean);
      const payload = {
        kind: $('genKind').value, course_id: $('genCourse').value,
        title: $('genTitle').value.trim(), job_ids: jobIds,
        level: $('genLevel').value, topic: $('genTopic').value.trim(),
      };
      const res = await apiPost('/api/generated', payload);
      showToast('已生成：' + res.item.title);
      await loadGenerate();
      preview(res.item.id);
    } catch (e) { showToast(e.message, false); }
    finally { btn.disabled = false; }
  });
  syncKind();
}
