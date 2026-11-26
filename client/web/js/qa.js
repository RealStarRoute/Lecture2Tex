import { apiGet, apiPost, esc, showToast } from './api.js';

const $ = (id) => document.getElementById(id);

const qaState = {
  items: [],
  lectures: [],
  courses: [],
  courseId: '',
  vaultId: '',
  pointId: '',
  sending: false,
};

function safeSnippet(text, maxLen = 110) {
  const s = String(text || '').replace(/\s+/g, ' ').trim();
  if (s.length <= maxLen) return s;
  let cut = s.slice(0, maxLen);
  // 避免在 $...$ 公式中间腰斩，导致页面裸露半截 LaTeX
  const dollars = (cut.match(/\$/g) || []).length;
  if (dollars % 2 === 1) {
    const lastDollar = cut.lastIndexOf('$');
    if (lastDollar > 12) cut = cut.slice(0, lastDollar).trim();
  }
  return cut.replace(/\\[a-zA-Z]*$/, '').trim() + '…';
}

function renderMarkdownLite(md) {
  const safe = esc(md || '');
  return safe
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/^&gt;\s?(.*)$/gm, '<blockquote>$1</blockquote>')
    .replace(/\n/g, '<br>');
}

function renderStatus(st) {
  const badge = $('qaStatusBadge');
  if (!badge || !st) return;
  if (st.ready) {
    badge.className = 'badge ok';
    badge.textContent = `AI 已就绪 · ${st.model}（${st.source_label}）`;
  } else {
    badge.className = 'badge';
    badge.textContent = '离线检索模式 · 点右上角「⚙ 设置」填 API Key 启用 AI 解答';
  }
}

function renderHistory() {
  const list = $('qaList');
  if (!list) return;
  if (!qaState.items.length) {
    list.innerHTML = `<div class="qa-welcome card">
      <h3>有问必答 · 本地讲义与考点 AI 助教</h3>
      <p class="sub">我会先检索你的本地讲义（fuse.json）和已归纳考点，再给出带视频/PDF 溯源跳转的解答。</p>
      <div class="qa-quick-row">
        <button type="button" class="btn-sm" data-qa-prompt="总结当前讲次的核心公式、物理意义与适用条件">总结核心公式与适用条件</button>
        <button type="button" class="btn-sm" data-qa-prompt="这一部分最容易考的重点和常见易错点有哪些？">盘点重点与易错点</button>
        <button type="button" class="btn-sm" data-qa-prompt="用通俗直观的例子帮我理解本讲的核心定理">用直观例子讲透核心定理</button>
      </div>
    </div>`;
    return;
  }

  list.innerHTML = qaState.items.map((item) => {
    const cites = (item.citations || []).map((c, idx) => {
      const loc = `${c.title}${c.section && c.section !== c.title ? ' · ' + c.section : ''}${c.time_label ? ' [' + c.time_label + ']' : ''}`;
      return `<div class="qa-cite-card">
        <span class="qa-cite-idx">[${idx + 1}]</span>
        <div class="qa-cite-main">
          <strong>${esc(loc)}</strong>
          <div class="sub">${esc(safeSnippet(c.snippet || '', 110))}</div>
        </div>
        ${c.reader_url ? `<a class="btn-link btn-sm primary" href="${esc(c.reader_url)}">🎬 定位视频/PDF</a>` : ''}
      </div>`;
    }).join('');
    const firstCite = (item.citations || []).find(c => c.reader_url) || {};
    return `<article class="card qa-turn">
      <div class="qa-q"><span class="badge">我</span> <strong>${esc(item.question)}</strong></div>
      <div class="qa-a">
        <div class="qa-a-head">
          <span class="badge ${item.mode === 'llm' ? 'ok' : ''}">${item.mode === 'llm' ? 'AI 助教 · ' + esc(item.model || '') : '本地讲义检索'}</span>
          <button type="button" class="btn-sm" data-save-card="${esc(item.id)}">📌 存为闪卡</button>
        </div>
        <div class="qa-a-body">${renderMarkdownLite(item.answer)}</div>
        ${cites ? `<div class="qa-cites"><div class="sub" style="margin-bottom:6px">讲义与考点出处（点击直跳视频与 PDF）：</div>${cites}</div>` : ''}
      </div>
    </article>`;
  }).join('');

  if (typeof window.renderMathInElement === 'function') {
    try {
      window.renderMathInElement(list, {
        delimiters: [{ left: '$$', right: '$$', display: true }, { left: '$', right: '$', display: false }],
        throwOnError: false,
      });
    } catch (_) {}
  }
  list.scrollTop = list.scrollHeight;
}

export async function loadQa(params = new URLSearchParams()) {
  try {
    const [hist, vdata, cdata] = await Promise.all([
      apiGet('/api/qa/history'),
      apiGet('/api/vault/lectures'),
      apiGet('/api/courses'),
    ]);
    qaState.items = hist.items || [];
    qaState.lectures = vdata.lectures || [];
    qaState.courses = cdata.courses || [];
    renderStatus(hist.status);

    const cSel = $('qaCourse');
    if (cSel) {
      cSel.innerHTML = '<option value="">全部课程</option>' + qaState.courses.map(c =>
        `<option value="${esc(c.id)}">${esc(c.name)}</option>`
      ).join('');
    }
    const vSel = $('qaVault');
    if (vSel) {
      vSel.innerHTML = '<option value="">不限具体讲次</option>' + qaState.lectures.map(l =>
        `<option value="${esc(l.id)}">${esc(l.title)}</option>`
      ).join('');
    }

    qaState.courseId = params.get('course') || $('courseSelect')?.value || '';
    qaState.vaultId = params.get('vault') || '';
    qaState.pointId = params.get('point') || '';
    if (cSel && qaState.courseId && [...cSel.options].some(o => o.value === qaState.courseId)) {
      cSel.value = qaState.courseId;
    }
    if (vSel && qaState.vaultId && [...vSel.options].some(o => o.value === qaState.vaultId)) {
      vSel.value = qaState.vaultId;
    }
    const preQ = params.get('q') || '';
    if (preQ && $('qaInput')) {
      $('qaInput').value = preQ;
      $('qaInput').focus();
    }
    renderHistory();
  } catch (err) {
    if ($('qaList')) $('qaList').innerHTML = `<div class="ro-err">加载有问必答失败：${esc(err.message)}</div>`;
  }
}

async function sendQuestion() {
  if (qaState.sending) return;
  const input = $('qaInput');
  const q = (input?.value || '').trim();
  if (!q) return showToast('请输入你的问题');
  const btn = $('qaSend');
  qaState.sending = true;
  if (btn) { btn.disabled = true; btn.textContent = '思考中…'; }
  try {
    const history = qaState.items.slice(-4).flatMap(it => [
      { role: 'user', content: it.question },
      { role: 'assistant', content: it.answer },
    ]);
    const rec = await apiPost('/api/qa/ask', {
      question: q,
      course_id: $('qaCourse')?.value || '',
      vault_id: $('qaVault')?.value || '',
      point_id: qaState.pointId || '',
      history,
    });
    qaState.pointId = '';
    qaState.items.push(rec);
    if (input) input.value = '';
    renderHistory();
  } catch (err) {
    showToast(`提问失败：${err.message}`);
  } finally {
    qaState.sending = false;
    if (btn) { btn.disabled = false; btn.textContent = '发送提问'; }
  }
}

export function bindQa() {
  $('qaSend')?.addEventListener('click', sendQuestion);
  $('qaInput')?.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      sendQuestion();
    }
  });
  $('qaClear')?.addEventListener('click', async () => {
    if (!confirm('确定清空当前问答历史？')) return;
    await apiPost('/api/qa/clear', {});
    qaState.items = [];
    renderHistory();
    showToast('已清空问答历史');
  });
  $('qaList')?.addEventListener('click', async (e) => {
    const pbtn = e.target.closest('[data-qa-prompt]');
    if (pbtn && $('qaInput')) {
      $('qaInput').value = pbtn.dataset.qaPrompt;
      sendQuestion();
      return;
    }
    const sbtn = e.target.closest('[data-save-card]');
    if (sbtn) {
      const item = qaState.items.find(x => x.id === sbtn.dataset.saveCard);
      if (!item) return;
      const c0 = (item.citations || []).find(c => c.reader_url) || {};
      try {
        await apiPost('/api/qa/to-flashcard', {
          front: item.question,
          back: item.answer,
          course_id: item.scope?.course_id || c0.course_id || '',
          vault_id: item.scope?.vault_id || c0.vault_id || '',
          point_id: item.scope?.point_id || c0.point_id || '',
          reader_url: c0.reader_url || '',
        });
        showToast('已存入「刷题复盘 → 闪卡」队列');
      } catch (err) {
        showToast(`保存失败：${err.message}`);
      }
    }
  });
}
