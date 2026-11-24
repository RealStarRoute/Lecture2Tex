import { loadCourseSelect, loadCourses, loadExam, renderExam, exportExamCsv, closeExamDrawer, loadLibrary, renderLibrary, runSearch, loadJobs, renderJobs, loadSettings, bindExamRows } from './pages.js';
import { loadPlan, bindPlan } from './plan.js';
import { loadKnowledge, bindKnowledge } from './knowledge.js';
import { loadGenerate, bindGenerate } from './generate.js';
import { loadPractice, bindPractice } from './practice.js';
import { loadGrading, bindGrading } from './grading.js';

const PAGE = {
  workspace: 'page-workspace', courses: 'page-courses', exam: 'page-exam',
  knowledge: 'page-knowledge', plan: 'page-plan', practice: 'page-practice',
  library: 'page-library', generate: 'page-generate', grading: 'page-grading',
  search: 'page-search', jobs: 'page-jobs', settings: 'page-settings',
};
const TITLE = {
  workspace: '工作台', courses: '我的课程', exam: '考点汇总', knowledge: '知识库',
  plan: '复习计划', practice: '练习测验', library: '资料库', generate: '资料生成',
  grading: '作业批改', search: '跨讲搜索', jobs: '任务中心', settings: '设置',
};

function currentRoute() {
  const raw = (location.hash || '#/workspace').replace(/^#\/?/, '');
  const [name, qs] = raw.split('?');
  return { name: PAGE[name] ? name : 'workspace', params: new URLSearchParams(qs || '') };
}

function setPageHash(name, fields) {
  const u = new URLSearchParams();
  Object.entries(fields).forEach(([k, v]) => { if (v) u.set(k, v); });
  const qs = u.toString();
  history.replaceState(null, '', '#/' + name + (qs ? '?' + qs : ''));
}

function syncListHash(name) {
  if (name === 'exam') return setPageHash(name, {
    course: document.getElementById('examCourse').value,
    importance: document.getElementById('examImportance').value,
    mastery: document.getElementById('examMastery').value,
    q: document.getElementById('examSearch').value.trim(),
  });
  if (name === 'library') return setPageHash(name, {
    q: document.getElementById('libSearch').value.trim(),
    kind: document.getElementById('libKind').value,
  });
  if (name === 'jobs') return setPageHash(name, {
    kind: document.getElementById('jobsKind').value,
    status: document.getElementById('jobsStatus').value,
    course: document.getElementById('jobsCourse').value,
    q: document.getElementById('jobsSearch').value.trim(),
  });
}
async function applyRoute() {
  const { name, params } = currentRoute();
  document.querySelectorAll('.page').forEach(p => { p.hidden = p.id !== PAGE[name]; });
  document.querySelectorAll('.sidenav a').forEach(a => { a.classList.toggle('on', a.dataset.route === name); });
  document.title = (TITLE[name] || '学习工作台') + ' · Lecture2TeX';
  if (name === 'courses') await loadCourses();
  if (name === 'exam') {
    if (params.get('q') !== null) document.getElementById('examSearch').value = params.get('q');
    if (params.get('importance') !== null) document.getElementById('examImportance').value = params.get('importance');
    if (params.get('mastery') !== null) document.getElementById('examMastery').value = params.get('mastery');
    await loadExam();
    if (params.get('course')) document.getElementById('examCourse').value = params.get('course');
    renderExam();
  }
  if (name === 'knowledge') await loadKnowledge(params);
  if (name === 'plan') await loadPlan();
  if (name === 'practice') await loadPractice(params);
  if (name === 'library') {
    if (params.get('q') !== null) document.getElementById('libSearch').value = params.get('q');
    if (params.get('kind') !== null) document.getElementById('libKind').value = params.get('kind');
    await loadLibrary();
  }
  if (name === 'generate') await loadGenerate(params);
  if (name === 'grading') await loadGrading(params);
  if (name === 'jobs') {
    const jm = {kind:'jobsKind', status:'jobsStatus', q:'jobsSearch'};
    Object.entries(jm).forEach(([k,id]) => { if (params.get(k) !== null && document.getElementById(id)) document.getElementById(id).value = params.get(k); });
    await loadJobs();
    if (params.get('course')) document.getElementById('jobsCourse').value = params.get('course');
    renderJobs();
  }
  if (name === 'settings') await loadSettings();
  if (name === 'search') document.getElementById('searchInput').focus();
}

function bind() {
  ['examCourse', 'examImportance', 'examMastery'].forEach(id => document.getElementById(id).addEventListener('change', () => { renderExam(); syncListHash('exam'); }));
  document.getElementById('examSearch').addEventListener('input', () => { renderExam(); syncListHash('exam'); });
  document.getElementById('examExport').addEventListener('click', exportExamCsv);
  document.getElementById('examMask').addEventListener('click', closeExamDrawer);
  document.getElementById('examClose').addEventListener('click', closeExamDrawer);
  document.getElementById('libSearch').addEventListener('input', () => { renderLibrary(); syncListHash('library'); });
  document.getElementById('libKind').addEventListener('change', () => { renderLibrary(); syncListHash('library'); });
  document.getElementById('searchBtn').addEventListener('click', runSearch);
  document.getElementById('searchInput').addEventListener('keydown', (e) => { if (e.key === 'Enter') runSearch(); });
  document.getElementById('settingsOpen').addEventListener('click', () => { if (window.openSettings) window.openSettings(); });
  document.getElementById('courseSelect').addEventListener('change', () => {
    const v = document.getElementById('courseSelect').value;
    if (currentRoute().name === 'exam') {
      document.getElementById('examCourse').value = v;
      renderExam();
    }
  });
  ['jobsKind', 'jobsStatus', 'jobsCourse'].forEach(id => document.getElementById(id)?.addEventListener('change', () => { renderJobs(); syncListHash('jobs'); }));
  document.getElementById('jobsSearch')?.addEventListener('input', () => { renderJobs(); syncListHash('jobs'); });
  bindExamRows();
  bindPlan();
  bindKnowledge();
  bindGenerate();
  bindPractice();
  bindGrading();
  document.addEventListener('keydown', (e) => {
    const tag = (document.activeElement?.tagName || '').toLowerCase();
    if (e.key === 'Escape') {
      closeExamDrawer();
      const mask = document.getElementById('examMask');
      if (mask) mask.classList.remove('open');
    }
    if (e.key === '/' && !['input', 'textarea', 'select'].includes(tag)) {
      const map = { exam: 'examSearch', knowledge: 'knowledgeSearch', library: 'libSearch', search: 'searchInput', jobs: 'jobsSearch' };
      const id = map[currentRoute().name];
      if (id && document.getElementById(id)) { e.preventDefault(); document.getElementById(id).focus(); }
    }
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      const form = document.activeElement?.closest?.('form');
      if (form) { e.preventDefault(); form.requestSubmit(); }
    }
  });
  window.addEventListener('hashchange', applyRoute);
}

async function init() {
  bind();
  await loadCourseSelect();
  await applyRoute();
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
else init();
