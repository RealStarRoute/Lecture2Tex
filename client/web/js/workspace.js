
const $=id=>document.getElementById(id);
let CFG=null, SYS=null, JOBS=[], CUR=null, evNext=0, resCache={}, pollT=null, jobES=null, jobESId=null, resView='render', curRes=null, jobFilter='';
let curJob=null;        // 当前任务的详情快照（内容校验卡与报告渲染要用它的 started/attempt）
// 结果缓存的有效期：换任务/换 attempt（重试）/报告重新生成都要立刻失效，
// 否则重试后的新报告会被上一次的旧内容顶掉，看起来像“没更新”
let resEpoch='', reviewAutoEpoch='';

async function api(path, opts){
  const r=await fetch(path,opts);
  const j=await r.json().catch(()=>({error:'响应解析失败'}));
  if(!r.ok) throw Object.assign(new Error(j.error||('HTTP '+r.status)),{pkuChoices:j.pku_choices});
  return j;
}
function toast(msg,ok=true){const t=$('toast');t.textContent=msg;t.style.borderColor=ok?'var(--acc)':'var(--err)';t.style.display='block';clearTimeout(t._h);t._h=setTimeout(()=>t.style.display='none',2600);}
function fmtSize(n){const u=['B','KB','MB','GB','TB'];let i=0;while(n>=1024&&i<4){n/=1024;i++}return n.toFixed(i?1:0)+u[i]}
function fmtTime(ts){if(!ts)return '';const d=new Date(ts*1000);return d.toLocaleString('zh-CN',{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit'})}
function fmtRemain(s){if(s==null)return '';if(s<90)return Math.round(s)+' 秒';if(s<5400)return Math.round(s/60)+' 分钟';return (s/3600).toFixed(1)+' 小时'}
function fmtDur(s){s=Math.max(0,Math.round(s));const h=Math.floor(s/3600),m=Math.floor(s%3600/60),sec=s%60;
  if(h>0)return `${h}小时${m}分`;
  if(m>0)return `${m}分${sec}秒`;
  return `${sec}秒`}
function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;')}

/* ---------------- system & config ---------------- */
let notesBackendChosen=false;
async function loadSys(){
  SYS=await api('/api/system');
  if(SYS.hosted_service){
    const notice=$('localGenerationNotice');
    for(const child of notice.parentElement.children){
      if(child!==notice) child.style.display='none';
    }
    notice.hidden=false;
    return;
  }
  if(SYS.notes_api_only){
    const backend=$('backend');
    backend.querySelector('option[value="local"]')?.remove();
    backend.value='api';
    backend.disabled=true;
    $('sysline').textContent=SYS.mac_on_demand
      ? 'Mac · 本地转写优先 · 云端写稿 · 本机编译 PDF'
      : 'Mac CPU · 云端转写和写稿 · 本机编译 PDF';
    const label=document.querySelector('label[for="targetCourse"]');
    if(label) label.textContent='保存到课程资料目录';
    $('mediaPath').placeholder='选择或拖入 Mac 上的音视频文件';
    updateCourseHint();
    syncNotesBackend();
    return;
  }
  const isDsh=(SYS.writer_backend||'local').startsWith('dsh');
  const badges=[
    `<span class="badge ${SYS.device.includes('CUDA')?'ok':''}">${SYS.device.startsWith('CUDA')?'⚡ '+SYS.device:'🖥 '+SYS.device}</span>`,
    `<span class="badge ${SYS.asr_available?'ok':'bad'}">ASR: ${SYS.asr_model||'-'}${SYS.asr_available===false?'（环境未就绪）':''}</span>`,
    isDsh
      ? `<span class="badge ${SYS.dsh_available?'ok':'bad'}">🤖 DSH Agent${SYS.dsh_available?' 就绪':'（未检测到 dsh）'}</span>`
      : `<span class="badge">LLM: ${SYS.llm_model||'-'}${SYS.llm_provider_effective==='local'?'（本地）':'（云端）'}</span>`,
    `<span class="badge ${SYS.notes_api?'ok':''}">讲义: ${SYS.notes_api?(isDsh?'DSH + 云端 API':'云端 API'):'本地模型'}</span>`,
    SYS.managed ? '<span class="badge">团队模型</span>' : `<span class="badge ${SYS.has_key?'ok':'bad'}">${SYS.has_key?('🔑 '+SYS.key_masked):'⚠ 未配置 API Key'}</span>`,
  ].join('');
  $('sysline').innerHTML=badges;
  if(!notesBackendChosen) $('backend').value=SYS.default_backend||'local';
  syncNotesBackend();
}
function generationError(){
  if(SYS?.notes_api_only){
    if(!SYS.notes_api) return '未配置记学服务入口，请从 Mac 客户端启动。';
    if(!SYS.notes_pipeline || !SYS.asr_available) return '讲义生成组件缺失，请重新安装记学 Mac 客户端。';
  }
  if($('backend').value==='api' && SYS && !SYS.notes_api){
    return '讲义 API 未配置，请改用「本地模型」，或联系管理员';
  }
  return '';
}
function syncNotesBackend(chosen=false){
  if(chosen) notesBackendChosen=true;
  const isAudio=$('mode').value==='audio';
  const useApi=$('backend').value==='api';
  const isDsh=(SYS?.writer_backend||'local').startsWith('dsh');
  $('notesBackendInfo').hidden=false;
  const status=$('notesBackendStatus');
  if(SYS?.notes_api_only){
    const setup=SYS.mac_on_demand
      ? (isAudio?'首次生成会自动安装语音与排版组件，不下载视觉模型。':'首次生成会自动下载制稿脚本、工具和视觉模型，之后复用。') + '请保持校园网和互联网连接。'
      : '';
    const speech=SYS.mac_on_demand
      ? '音频优先本地转写，组件不可用、速度不足或结果异常时会将音频发送至云端转写。'
      : '音频发送至云端转写。';
    const inputs=isAudio?'文字':'板书截图、插图和文字';
    status.textContent=generationError() ||
      setup + speech + `${inputs}发送至云端，用于${isAudio?'':'板书识别、'}写稿和校验。PDF 在这台 Mac 上编译，匹配到课堂实录的讲义会自动同步到云端。`;
  }else if(!useApi){
    status.textContent=isAudio?'使用本地模型写稿。':'使用本地模型识别和写稿。';
  }else if(isDsh && SYS && SYS.dsh_available===false){
    status.textContent='未检测到本机 DSH（@deepseek-ai/dsh），请先安装并加入 PATH 后再启动讲义生成。';
  }else if(SYS?.managed){
    status.textContent=isDsh
      ? '本机使用 DSH 原生 Agent 写稿与编译（支持同一会话自动断点续写，跳过内容校验），通过统一入口调用团队模型。'
      : '本机生成讲义，文字和板书图片通过统一入口调用团队模型。';
  }else if(SYS?.notes_api_source==='settings'){
    status.textContent=isDsh
      ? (isAudio?'使用 DSH 原生 Agent 与已配置 API 写稿（支持断点续写，无 06b 校验）。':'使用 DSH 原生 Agent 与已配置 API 自主整理讲义并编译 PDF（支持同一会话断点续写，已跳过内容校验）。')
      : (isAudio?'自动使用已配置的 API 写稿。':'自动使用已配置的 API。板书识别需要模型支持图片输入。');
  }else if(SYS?.notes_api_source==='pipeline'){
    status.textContent=isDsh?'使用 DSH 原生 Agent 与已配置的讲义 API（已跳过内容校验）。':'使用已配置的讲义 API。';
  }else{
    status.textContent='讲义 API 尚未配置，请改用「本地模型」，或联系管理员。';
  }
}
async function openSettings(){
  CFG=await api('/api/config');
  $('sKey').value=''; $('sKey').placeholder=CFG.llm.api_key?('已配置 '+CFG.llm.api_key):'粘贴 API Key（支持任意 OpenAI 兼容接口）';
  $('sModel').value=CFG.llm.model; $('sBase').value=CFG.llm.base_url;
  $('sTemp').value=CFG.llm.temperature; $('sChunk').value=CFG.llm.chunk_chars;
  $('sWorkers').value=CFG.llm.max_workers; $('sTimeout').value=CFG.llm.timeout;
  if($('sPriceIn')) $('sPriceIn').value=(CFG.llm.price_prompt!=null && CFG.llm.price_prompt!=='')?CFG.llm.price_prompt:'';
  if($('sPriceOut')) $('sPriceOut').value=(CFG.llm.price_completion!=null && CFG.llm.price_completion!=='')?CFG.llm.price_completion:'';
  const img=CFG.image_api||{};
  if($('sImgKey')){
    $('sImgKey').value='';
    $('sImgKey').placeholder=img.api_key?('已配置 '+img.api_key):'粘贴生图 API Key（未填则跳过重绘，保留美化原图）';
  }
  if($('sImgModel')) $('sImgModel').value=img.model||'';
  if($('sImgBase')) $('sImgBase').value=img.base_url||'';
  const ch=CFG.cloud_hub||{};
  $('modelCredentials').hidden=Boolean(ch.managed);
  $('managedNotice').hidden=!ch.managed;
  $('sCloudUrl').readOnly=Boolean(ch.managed);
  $('sCloudEnabled').disabled=Boolean(ch.managed);
  $('sCloudAutoPub').disabled=Boolean(ch.managed);
  if($('sCloudEnabled')) $('sCloudEnabled').checked=Boolean(ch.enabled);
  if($('sCloudAutoPub')) $('sCloudAutoPub').checked=Boolean(ch.auto_publish);
  if($('sCloudUrl')) $('sCloudUrl').value=ch.base_url||'';
  if($('sCloudReadTok')){
    $('sCloudReadTok').value='';
    $('sCloudReadTok').placeholder=ch.read_token?('已配置 '+ch.read_token):'粘贴只读访问令牌（拉取课件用）';
  }
  if($('sCloudAdminTok')){
    $('sCloudAdminTok').closest('div').hidden=Boolean(ch.managed);
    $('sCloudAdminTok').value='';
    $('sCloudAdminTok').placeholder=ch.admin_token?('已配置 '+ch.admin_token):'粘贴管理员发布令牌（仅生产机填写）';
  }
  if($('cloudTestOut')) $('cloudTestOut').textContent='';
  $('sPrompt').value=CFG.asr.initial_prompt||'';
  $('mSettings').classList.add('open');
}
async function saveSettings(){
  try{
    const pinRaw=$('sPriceIn')?$('sPriceIn').value.trim():'';
    const poutRaw=$('sPriceOut')?$('sPriceOut').value.trim():'';
    const body={llm:{model:$('sModel').value.trim(),base_url:$('sBase').value.trim(),
      temperature:parseFloat($('sTemp').value)||0.6, chunk_chars:parseInt($('sChunk').value)||6000,
      max_workers:parseInt($('sWorkers').value)||2, timeout:parseInt($('sTimeout').value)||600,
      price_prompt:pinRaw===''?null:parseFloat(pinRaw),
      price_completion:poutRaw===''?null:parseFloat(poutRaw)},
      image_api:{
        model:$('sImgModel')?$('sImgModel').value.trim():'',
        base_url:$('sImgBase')?$('sImgBase').value.trim():'',
      },
      cloud_hub:{
        enabled:$('sCloudEnabled')?$('sCloudEnabled').checked:false,
        auto_publish:$('sCloudAutoPub')?$('sCloudAutoPub').checked:false,
        base_url:$('sCloudUrl')?$('sCloudUrl').value.trim():'',
      },
      asr:{initial_prompt:$('sPrompt').value.trim()}};
    const k=$('sKey').value.trim(); if(k) body.llm.api_key=k;
    const ik=$('sImgKey')?$('sImgKey').value.trim():''; if(ik) body.image_api.api_key=ik;
    const crt=$('sCloudReadTok')?$('sCloudReadTok').value.trim():''; if(crt) body.cloud_hub.read_token=crt;
    const cat=$('sCloudAdminTok')?$('sCloudAdminTok').value.trim():''; if(cat) body.cloud_hub.admin_token=cat;
    await api('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    toast('设置已保存'); closeModal('mSettings'); loadSys();
  }catch(e){toast('保存失败: '+e.message,false)}
}
async function testLLM(){
  $('testOut').textContent='测试中 …（模型带思考模式，可能需要十几秒）';
  try{const r=await api('/api/test-llm',{method:'POST'});
    $('testOut').innerHTML=r.ok?`<span style="color:var(--acc)">✓ 连接正常，模型 ${esc(r.model)} 回复：${esc(r.reply)}</span>`
      :`<span style="color:var(--err)">✗ ${r.error}</span>`;
  }catch(e){$('testOut').innerHTML=`<span style="color:var(--err)">✗ ${esc(e.message)}</span>`}
}
async function testCloudHub(){
  const out=$('cloudTestOut'); if(!out) return;
  out.textContent='测试连接中 …';
  try{
    const r=await api('/api/cloud/test',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
      base_url:$('sCloudUrl')?$('sCloudUrl').value.trim():'',
      read_token:$('sCloudReadTok')?$('sCloudReadTok').value.trim():'',
      admin_token:$('sCloudAdminTok')?$('sCloudAdminTok').value.trim():'',
    })});
    const roleMap={admin:'管理员（可发布 + 拉取）',read:'只读（可拉取课件）',none:'未授权（请检查令牌）'};
    out.innerHTML=r.ok
      ?`<span style="color:var(--acc)">✓ 连接正常 · 权限：${esc(roleMap[r.role]||r.role)} · 云端已有 ${r.courses_count||0} 门课</span>`
      :`<span style="color:var(--err)">✗ ${esc(r.error||'连接失败')}</span>`;
  }catch(e){out.innerHTML=`<span style="color:var(--err)">✗ ${esc(e.message)}</span>`}
}

/* ---------------- browse（类系统文件选择器） ---------------- */
let browseSel='', browseDir='', browseParent='', browseHist=[], browseIdx=-1;
function openBrowser(){
  const seed=$('mediaPath').value.trim();
  $('mBrowse').classList.add('open'); browseSel='';
  $('btnPick').disabled=true; $('pickName').textContent='双击文件夹进入；单击选择音视频文件';
  if(seed){
    const slash=Math.max(seed.lastIndexOf('/'), seed.lastIndexOf('\\'));
    browseGo(seed.slice(0,slash+1)||'.', true, seed);
  }
  else if(browseDir){ browseGo(browseDir, false); }
  else { browseGo(SYS.home||'/', true); }
}
async function browseGo(p, pushHist=true, preselect=null){
  try{
    const d=await api('/api/browse?path='+encodeURIComponent(p));
    if(pushHist!==false){
      browseHist=browseHist.slice(0,browseIdx+1); browseHist.push(d.path);
      browseIdx=browseHist.length-1;
    }
    $('fdlgBack').disabled=(browseIdx<=0);
    renderFileDlg(d, preselect);
  }catch(e){ toast(e.message,false) }
}
function browseBack(){ if(browseIdx>0){ browseIdx--; browseGo(browseHist[browseIdx], false) } }
function browseUp(){ if(browseParent) browseGo(browseParent, false) }
function renderFileDlg(d, preselect=null){
  browseDir=d.path;
  browseParent=d.parent;
  // 侧栏快速位置
  const side=$('fdlgSide'); side.innerHTML='';
  for(const s of d.special||[]){
    const el=document.createElement('div');
    el.textContent=s.label;
    if(s.path===d.path) el.classList.add('cur');
    el.onclick=()=>browseGo(s.path);
    side.appendChild(el);
  }
  // 面包屑
  const cr=$('fdlgCrumbs'); cr.innerHTML='';
  const parts=d.path.split('/').filter(Boolean);
  const mk=(label,path,here)=>{
    if(here){const sp=document.createElement('span');sp.className='here';sp.textContent=label;cr.appendChild(sp)}
    else{const a=document.createElement('a');a.textContent=label;a.onclick=()=>browseGo(path);cr.appendChild(a)}
  };
  mk('/', '/', parts.length>0);
  let acc='';
  parts.forEach((p,i)=>{
    acc+='/'+p;
    const sep=document.createElement('span'); sep.className='sep'; sep.textContent='/'; cr.appendChild(sep);
    mk(p, acc, i===parts.length-1);
  });
  cr.scrollTop=cr.scrollWidth;
  // 文件列表
  const box=$('fdlgList');
  [...box.querySelectorAll('.frow')].forEach(x=>x.remove());
  let empty=true;
  for(const dir of d.dirs){
    empty=false;
    const el=document.createElement('div'); el.className='frow dir';
    el.innerHTML=`<div class="nm">📁 <span>${esc(dir.name)}</span></div><div class="sz">—</div><div class="mt">${fmtTime(dir.mtime)}</div>`;
    el.classList.add('pickable');
    el.ondblclick=()=>browseGo(d.path+'/'+dir.name);
    box.appendChild(el);
  }
  for(const f of d.files){
    empty=false;
    const el=document.createElement('div'); el.className='frow '+(f.media?'media':'other');
    el.innerHTML=`<div class="nm">${f.media?'🎬':'📄'} <span>${esc(f.name)}</span></div><div class="sz">${f.media?fmtSize(f.size):''}</div><div class="mt">${fmtTime(f.mtime)}</div>`;
    const filePath=f.path||d.path+'/'+f.name;
    if(f.media){
      el.classList.add('pickable');
      el.onclick=()=>selectFile(filePath, el);
      el.ondblclick=()=>{ browseSel=filePath; pickFile(); };
      if(preselect===filePath){ selectFile(filePath, el); el.scrollIntoView({block:'center'}) }
    }
    box.appendChild(el);
  }
  if(empty) box.insertAdjacentHTML('beforeend','<div class="empty">空目录</div>');
}
function selectFile(fullpath, el){
  document.querySelectorAll('.frow.sel').forEach(x=>x.classList.remove('sel'));
  el.classList.add('sel'); browseSel=fullpath; $('btnPick').disabled=false;
  $('pickName').textContent='已选择：'+fullpath;
}
function pickFile(){
  if(browseSel){
    $('mediaPath').value=browseSel;
    closeModal('mBrowse');
    autoSelectCourseForMedia(browseSel);
  }
}
function closeModal(id){$(id).classList.remove('open')}

/* ---------------- course dirs（data/<课程名>/<讲次编号>/） ---------------- */
let COURSE_DIRS=[];
async function inferCourseForName(nameOrPath){
  if(!nameOrPath) return null;
  try{
    const r=await api('/api/pku/infer-course?name='+encodeURIComponent(nameOrPath));
    return (r && r.matched && r.course) ? r : null;
  }catch(_){ return null; }
}
async function autoSelectCourseForMedia(nameOrPath){
  const hit=await inferCourseForName(nameOrPath);
  if(!hit || !hit.course) return null;
  const sel=$('targetCourse');
  if(sel){
    if(!COURSE_DIRS.some(c=>c.name===hit.course)){
      COURSE_DIRS.push({name:hit.course,label:hit.course,lecture_count:0,next_no:1,from_pku:Boolean(hit.pku_course_id)});
      const opt=document.createElement('option');
      opt.value=hit.course;
      opt.textContent=`${hit.pku_course_id?'🎓 ':''}${hit.course}（已有 0 讲 · 下一讲 #1）`;
      const newOpt=sel.querySelector('option[value="__new__"]');
      if(newOpt) sel.insertBefore(opt, newOpt); else sel.appendChild(opt);
    }
    sel.value=hit.course;
    onTargetCourseChange();
    const hint=$('courseSaveHint');
    if(hint) hint.textContent=`已根据文件名自动匹配教学网课程：${hit.course}${hit.date?' · '+hit.date:''}`;
  }
  return hit;
}
async function loadCourseDirs(preferName=''){
  try{
    const r=await api('/api/vault/course-dirs');
    COURSE_DIRS=r.courses||[];
    const sel=$('targetCourse');
    if(!sel) return;
    const prev=preferName||sel.value;
    sel.innerHTML='<option value="__auto__">✨ 自动按视频文件名提取课程（支持批量混传）</option>'
      +COURSE_DIRS.map(c=>`<option value="${esc(c.name)}">${c.from_pku?'🎓 ':''}${esc(c.label)}（已有 ${c.lecture_count} 讲 · 下一讲 #${c.next_no}）</option>`).join('')
      +'<option value="__new__">＋ 新建自定义课程…</option>';
    if(prev==='__auto__' || !prev){
      sel.value='__auto__';
    }else if(COURSE_DIRS.some(c=>c.name===prev)){
      sel.value=prev;
    }else if(prev==='__new__'){
      sel.value='__new__';
    }else{
      sel.value='__auto__';
    }
    onTargetCourseChange();
  }catch(_){}
}
function selectedCourseName(){
  const sel=$('targetCourse');
  if(!sel) return '';
  if(sel.value==='__auto__') return '';
  if(sel.value==='__new__') return ($('newCourseName')?.value||'').trim();
  return sel.value||'';
}
function onTargetCourseChange(){
  const sel=$('targetCourse'), inp=$('newCourseName');
  if(!sel||!inp) return;
  const isNew=sel.value==='__new__';
  inp.style.display=isNew?'':'none';
  if(isNew) inp.focus();
  updateCourseHint();
}
function updateCourseHint(){
  const hint=$('courseSaveHint');
  if(!hint) return;
  const sel=$('targetCourse');
  if(sel && sel.value==='__auto__'){
    hint.textContent='导入或批量拖入视频时，自动从文件名（如「高等代数（I） - 2026-11-12第1-2节 - 王立中.mp4」）提取并归入对应的教学网标准课程目录。';
    return;
  }
  const name=selectedCourseName();
  if(SYS?.notes_api_only){
    hint.textContent=name ? `视频、中间文件和 PDF 会保存在「${name}」的讲次目录中。`
      : '请选择已有课程或输入新课程名。课程资料目录中的视频会在原位置处理。';
    return;
  }
  if(!name){
    hint.textContent='请先选择教学网/已有课程，或输入自定义课程名；若通过“浏览”选已在 data/ 内的视频则原地运行。';
    return;
  }
  const hit=COURSE_DIRS.find(c=>c.name===name);
  const nextNo=hit?hit.next_no:1;
  hint.textContent=`上传后将自动保存到 data/${name}/${nextNo}/（视频与后续中间文件、PDF 全部保存在此）；再上传自动顺延为 #${nextNo+1}。`;
}
async function openMergeCourse(){
  await loadCourseDirs();
  if(COURSE_DIRS.length<1) return toast('当前 data/ 下暂无可合并的课程目录',false);
  const names=COURSE_DIRS.map(c=>c.name).join('、');
  const src=prompt(`请输入要被合并（迁出）的源课程目录名：\n可选：${names}`);
  if(!src||!src.trim()) return;
  const dst=prompt(`请输入合并到的目标课程目录名（可填已有课程，或输入新中/英文课程名）：\n已有：${names}`);
  if(!dst||!dst.trim()) return;
  try{
    const r=await api('/api/vault/course-dirs/merge',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({source:src.trim(),target:dst.trim()}),
    });
    toast(`已将「${r.source}」的 ${r.moved_count} 讲按顺序合并到 data/${r.target}/`);
    await loadCourseDirs(r.target);
  }catch(e){ toast('合并失败: '+e.message,false); }
}

/* ---------------- upload（本机文件 → 服务器，支持单文件与多文件批量入队） ---------------- */
const UP_MEDIA_EXTS=['mp4','mkv','ts','flv','avi','mov','wmv','webm','m4v','mpg','mpeg','3gp','rmvb','rm','vob','m2ts','mts','mp3','wav','m4a','aac','flac','ogg','opus','wma'];
let upXHR=null;
let upBatchRunning=false;
let upBatchAborted=false;
function upMediaOk(name){const m=name.match(/\.([^.]+)$/);return !!m&&UP_MEDIA_EXTS.includes(m[1].toLowerCase())}
function pickLocalFile(){ if(!upXHR && !upBatchRunning) $('fileInput').click() }
function cancelUpload(){
  upBatchAborted=true;
  if(upXHR) upXHR.abort();
}
function uploadSingleFile(file, course, batchPrefix=''){
  if(file.size > 8*1024*1024) return uploadFileChunked(file, course, batchPrefix);
  return new Promise((resolve,reject)=>{
    const x=new XMLHttpRequest(), t0=Date.now();
    upXHR=x;
    $('upRow').style.display='block'; $('upBar').style.width='0%';
    $('upText').textContent=`${batchPrefix}上传中：${file.name} → data/${course}/（${fmtSize(file.size)}）`;
    x.open('POST','/api/upload?course='+encodeURIComponent(course));
    x.setRequestHeader('X-Upload-Course',encodeURIComponent(course));
    x.responseType='json';
    x.upload.onprogress=e=>{
      if(!e.lengthComputable)return;
      const pct=Math.round(e.loaded/e.total*100), el=(Date.now()-t0)/1000;
      const sp=el>0?e.loaded/el:0, remain=sp>0?(e.total-e.loaded)/sp:0;
      $('upBar').style.width=pct+'%';
      $('upText').textContent=`${batchPrefix}上传中 ${pct}% · ${fmtSize(e.loaded)}/${fmtSize(e.total)} · ${fmtSize(sp)}/s${remain?' · 剩余约 '+fmtRemain(remain):''}`;
    };
    x.onload=()=>{
      const r=x.response;
      if(x.status===200&&r&&r.path){
        $('upBar').style.width='100%';
        resolve(r);
      }else{
        reject(new Error((r&&r.error)||('HTTP '+x.status)));
      }
    };
    x.onerror=()=>reject(new Error('网络中断'));
    x.onabort=()=>reject(new Error('已取消'));
    x.addEventListener('loadend',()=>{ if(upXHR===x) upXHR=null });
    const fd=new FormData();
    fd.append('file',file,file.name);
    x.send(fd);
  });
}
async function uploadFile(file){
  if(upXHR || upBatchRunning) return toast('已有上传在进行中',false);
  if(!upMediaOk(file.name)) return toast('不支持的文件类型：'+file.name,false);
  let course=selectedCourseName();
  const hit=await inferCourseForName(file.name);
  if(hit && hit.course){
    course=hit.course;
    await autoSelectCourseForMedia(file.name);
  }
  if(!course){
    toast('无法从文件名识别课程，请先在下拉框选择课程或输入课程名',false);
    $('targetCourse')?.focus();
    return;
  }
  upBatchAborted=false;
  uploadSingleFile(file, course).then(r=>{
    const tag=r.lecture_tag||r.lecture_no||'';
    const destNote=r.course&&tag?`data/${r.course}/${tag}/${r.saved_name||r.name}`:r.name;
    $('upText').textContent=`已保存到 ${destNote}（${fmtSize(r.size)}），点“开始”原地运行`;
    $('mediaPath').value=r.path;
    loadCourseDirs(r.course||course);
    toast(`已保存到 data/${r.course||course}/${tag}`);
  }).catch(e=>{
    if(String(e.message)==='已取消'){ $('upRow').style.display='none'; toast('已取消上传',false); }
    else { $('upText').textContent='上传失败：'+e.message; toast('上传失败：'+e.message,false); }
  });
}
function uploadFileChunked(file, course='', batchPrefix=''){
  const chunkSize=16*1024*1024, total=file.size;
  const uid=('u'+Date.now()+Math.random().toString(16).slice(2)).replace(/[^A-Za-z0-9_-]/g,'').slice(0,40);
  const t0=Date.now();
  $('upRow').style.display='block'; $('upBar').style.width='0%';
  $('upText').textContent=`${batchPrefix}上传中：${file.name}${course?' → data/'+course+'/':''}（${fmtSize(total)}）`;
  let offset=0, aborted=false;
  function put(start){
    return new Promise((resolve,reject)=>{
      const x=new XMLHttpRequest(); upXHR=x;
      x.open('POST','/api/upload/chunk');
      x.responseType='json';
      x.setRequestHeader('Content-Type','application/octet-stream');
      x.setRequestHeader('X-Upload-Id',uid);
      x.setRequestHeader('X-Upload-Name',encodeURIComponent(file.name));
      x.setRequestHeader('X-Upload-Offset',String(start));
      x.setRequestHeader('X-Upload-Total',String(total));
      if(course) x.setRequestHeader('X-Upload-Course',encodeURIComponent(course));
      x.upload.onprogress=e=>{
        const done=start+(e.loaded||0), pct=Math.round(done/total*100);
        const el=(Date.now()-t0)/1000, sp=el>0?done/el:0, remain=sp>0?(total-done)/sp:0;
        $('upBar').style.width=pct+'%';
        $('upText').textContent=`${batchPrefix}上传中 ${pct}% · ${fmtSize(done)}/${fmtSize(total)} · ${fmtSize(sp)}/s${remain?' · 剩余约 '+fmtRemain(remain):''}`;
      };
      x.onload=()=>{
        const r=x.response||{};
        if(x.status===200) resolve(r);
        else if(x.status===409 && typeof r.offset==='number') resolve({complete:false,offset:r.offset,resync:true});
        else reject(new Error(r.error||('HTTP '+x.status)));
      };
      x.onerror=()=>reject(new Error('网络中断'));
      x.onabort=()=>{aborted=true; reject(new Error('已取消'))};
      x.addEventListener('loadend',()=>{ if(upXHR===x) upXHR=null });
      x.send(file.slice(start, Math.min(total,start+chunkSize)));
    });
  }
  return (async()=>{
    while(offset < total && !aborted && !upBatchAborted){
      let r=null, err=null;
      for(let n=0;n<3 && !aborted && !upBatchAborted;n++){
        try{ r=await put(offset); err=null; break }
        catch(e){ err=e; if(String(e.message)==='已取消') break; await new Promise(z=>setTimeout(z,800*(n+1))) }
      }
      if(aborted || upBatchAborted) throw new Error('已取消');
      if(!r) throw err||new Error('上传失败');
      if(typeof r.offset==='number') offset=r.offset;
      if(r.complete){
        $('upBar').style.width='100%';
        return r;
      }
    }
    throw new Error('已取消');
  })();
}
function chooseRecording(choices, path){
  return new Promise(resolve=>{
    const dialog=document.createElement('dialog');
    const title=document.createElement('h3');
    title.textContent='选择对应的课堂实录';
    const name=document.createElement('p');
    name.textContent=path.split(/[\\/]/).pop();
    dialog.append(title,name);
    const finish=selected=>{
      dialog.onclose=null;
      dialog.close();
      dialog.remove();
      resolve(selected);
    };
    for(const v of choices){
      const button=document.createElement('button');
      button.type='button';
      const position=v.source_position ? '教学网第'+v.source_position+'条' : '';
      button.textContent=[position,v.title,v.date,v.teacher,v.term,v.pku_course_id].filter(Boolean).join(' · ');
      button.onclick=()=>finish([v.pku_course_id,v.video_id]);
      dialog.append(button,document.createElement('br'));
    }
    const cancel=document.createElement('button');
    cancel.textContent='取消本次生成';
    cancel.onclick=()=>finish(null);
    dialog.append(cancel);
    dialog.onclose=()=>finish(null);
    document.body.append(dialog);
    dialog.showModal();
  });
}
async function createJobForPath(p, course, offpeak=false){
  const audio=$('mode').value==='audio';
  const payload={path:p,offpeak_batch:offpeak,mode:'notes',backend:$('backend').value,
                         edition:audio?undefined:$('lecturePalette')?.querySelector('select')?.value,
                         input_source:audio?'audio':undefined,
                         course:course||selectedCourseName(),
                         summarize:!audio&&$('alsoSum').checked,
                         language:$('lang').value,style:$('style').value,
                         extra_request:$('extraReq').value.trim()};
  const submit=()=>api('/api/jobs',{method:'POST',headers:{'Content-Type':'application/json'},
                                     body:JSON.stringify(payload)});
  try{return await submit()}catch(e){
    if(!e.pkuChoices?.length) throw e;
    payload.pku_selection=await chooseRecording(e.pkuChoices,p);
    if(!payload.pku_selection) throw new Error('已取消本讲生成');
    return submit();
  }
}
async function uploadFiles(fileList){
  const files=Array.from(fileList||[]);
  if(!files.length) return;
  if(files.length===1){ uploadFile(files[0]); return; }
  if(upXHR || upBatchRunning) return toast('已有上传在进行中',false);
  const fallbackCourse=selectedCourseName();
  const problem=generationError();
  if(problem) return toast(problem,false);
  const bad=files.filter(f=>!upMediaOk(f.name));
  const valid=files.filter(f=>upMediaOk(f.name))
    .sort((a,b)=>a.name.localeCompare(b.name,undefined,{numeric:true,sensitivity:'base'}));
  if(bad.length) toast(`已跳过 ${bad.length} 个不支持的文件`,false);
  if(!valid.length) return;

  const offpeak=valid.length>1 && $('mode').value!=='audio' &&
    window.confirm('批量生成要优先用闲时价格吗？\n确定：避开北京时间工作日 09–12 点、14–18 点启动新任务。请保持客户端运行。\n取消：立即排队。已开始的任务不会暂停。');
  upBatchRunning=true;
  upBatchAborted=false;
  let queued=0, failed=0, firstJobId=null;
  const touchedCourses=new Set();
  try{
    for(let i=0;i<valid.length;i++){
      if(upBatchAborted) break;
      const f=valid[i];
      const prefix=`[${i+1}/${valid.length}] `;
      try{
        // 每个视频各自按文件名提取对应教学网课程名；识别不到再退回下拉框当前选中的课程
        const hit=await inferCourseForName(f.name);
        const fileCourse=(hit && hit.course) ? hit.course : fallbackCourse;
        if(!fileCourse){
          throw new Error('无法从文件名提取课程名，请先在下拉框指定兜底课程');
        }
        const r=await uploadSingleFile(f, fileCourse, prefix);
        if(upBatchAborted) break;
        const finalCourse=r.course||fileCourse;
        touchedCourses.add(finalCourse);
        $('upText').textContent=`${prefix}上传完成，正在加入队列：${f.name} → ${finalCourse}`;
        const jr=await createJobForPath(r.path, finalCourse, offpeak);
        queued++;
        if(!firstJobId && jr && jr.job && jr.job.id) firstJobId=jr.job.id;
        loadCourseDirs();
        await refreshJobs();
        if(!CUR && firstJobId) selectJob(firstJobId);
      }catch(e){
        if(String(e.message)==='已取消' || upBatchAborted) break;
        failed++;
        toast(`${prefix}${f.name} 失败：${e.message}`,false);
      }
    }
    if(upBatchAborted){
      $('upRow').style.display='none';
      toast(queued?`已取消剩余上传（已入队 ${queued} 个任务）`:'已取消批量上传',false);
    }else{
      $('upBar').style.width='100%';
      const courseSummary=touchedCourses.size>1?`（自动归入 ${touchedCourses.size} 门课：${Array.from(touchedCourses).join('、')}）`:'';
      const msg=failed
        ?`批量完成${offpeak?"（闲时启动）":""}：已入队 ${queued}/${valid.length} 个任务（失败 ${failed} 个）${courseSummary}`
        :`批量完成${offpeak?"（闲时启动）":""}：已顺序上传并入队 ${queued} 个任务${courseSummary}`;
      $('upText').textContent=msg;
      toast(msg, failed===0);
      if(firstJobId && !CUR) selectJob(firstJobId);
    }
  }finally{
    upBatchRunning=false;
    upBatchAborted=false;
  }
}

function setupUpload(){
  const z=$('dropZone'), fi=$('fileInput');
  z.addEventListener('click',()=>pickLocalFile());
  fi.addEventListener('change',e=>{ if(e.target.files&&e.target.files.length) uploadFiles(e.target.files); e.target.value=''; });
  ['dragenter','dragover'].forEach(ev=>z.addEventListener(ev,e=>{e.preventDefault();z.classList.add('drag')}));
  ['dragleave','drop'].forEach(ev=>z.addEventListener(ev,e=>{e.preventDefault();z.classList.remove('drag')}));
  z.addEventListener('drop',e=>{ if(e.dataTransfer&&e.dataTransfer.files&&e.dataTransfer.files.length) uploadFiles(e.dataTransfer.files) });
  // 拖拽没对准上传区时，别让浏览器直接打开本地文件
  ['dragover','drop'].forEach(ev=>window.addEventListener(ev,e=>e.preventDefault()));
  $('btnUpCancel').addEventListener('click',cancelUpload);
}

/* ---------------- jobs ---------------- */
function catColor(name){
  if(!name) return {bg:'#eef0f3',fg:'#7a8494'};
  let h=0; for(const c of name) h=(h*31+c.codePointAt(0))>>>0;
  const hue=h%360;
  return {bg:`hsl(${hue} 75% 90%)`, fg:`hsl(${hue} 55% 30%)`};
}
function currentTitle(){ const j=JOBS.find(x=>x.id===CUR); return j?j.title:'' }
async function metaSave(jid,patch){
  try{
    await api(`/api/jobs/${jid}/meta`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(patch)});
    await refreshJobs();
    if(CUR===jid) pollDetail();
    toast('已更新');
  }catch(e){toast(e.message,false)}
}
function renameJob(jid,cur){
  const v=prompt('重命名任务：', cur||currentTitle());
  if(v===null)return; const t=v.trim(); if(!t)return;
  metaSave(jid,{title:t});
}
function openCatMenu(ev,jid){
  ev.stopPropagation();
  const m=$('catMenu'); m.innerHTML='';
  const hd=document.createElement('div'); hd.className='hd'; hd.textContent='设置分类'; m.appendChild(hd);
  const seen=new Set();
  for(const j of JOBS){ const c=(j.category||'').trim(); if(c&&!seen.has(c)){seen.add(c);
    const d=document.createElement('div'); d.textContent=c;
    const cc=catColor(c); d.style.borderLeft=`3px solid ${cc.fg}`;
    d.onclick=()=>{m.style.display='none';metaSave(jid,{category:c})}; m.appendChild(d); } }
  const add=document.createElement('div'); add.textContent='＋ 新建分类…';
  add.onclick=()=>{m.style.display='none'; const v=prompt('分类名称（限20字）：'); if(v===null)return;
    const c=v.trim().slice(0,20); metaSave(jid,{category:c})}; m.appendChild(add);
  const j=JOBS.find(x=>x.id===jid);
  if(j&&j.category){ const rm=document.createElement('div'); rm.textContent='✕ 移出分类';
    rm.onclick=()=>{m.style.display='none';metaSave(jid,{category:''})}; m.appendChild(rm); }
  m.style.left=Math.min(ev.clientX,innerWidth-170)+'px';
  m.style.top=Math.min(ev.clientY+6,innerHeight-220)+'px';
  m.style.display='block';
}
document.addEventListener('click',()=>{const m=$('catMenu'); if(m) m.style.display='none'});
async function startJob(){
  const p=$('mediaPath').value.trim();
  if(!p) return toast('请先选择音视频文件',false);
  $('btnStart').disabled=true;
  try{
    const problem=generationError();
    if(problem) return toast(problem,false);
    const r=await createJobForPath(p, selectedCourseName());
    toast('任务已创建'); $('mediaPath').value=''; $('extraReq').value='';
    loadCourseDirs();
    await refreshJobs(); selectJob(r.job.id);
  }catch(e){toast('创建失败: '+e.message,false)}
  finally{$('btnStart').disabled=false}
}
function syncMode(){
  const notes=$('mode').value==='notes';
  const palette=$('lecturePalette');
  if(palette && window.JixueEditions){
    palette.hidden=!notes;
    if(!palette.firstChild){
      palette.innerHTML=window.JixueEditions.picker(window.JixueEditions.preferred('workspace'));
      palette.onchange=e=>window.JixueEditions.remember('workspace',e.target.value);
    }
  }
  $('sumBox').style.display=notes?'block':'none';
  $('summaryInputHint').hidden=notes;
  const summarize=notes&&$('alsoSum').checked;
  $('summaryOptions').hidden=!summarize;
  $('summaryRequest').hidden=!summarize;
  syncNotesBackend();
  $('btnStart').textContent=notes?($('alsoSum').checked?'▶ 生成讲义并总结':'▶ 生成讲义 PDF'):'▶ 生成仅语音讲义 PDF';
}
function weight(st,p,j){ // 各阶段 -> 总进度
  if(st==='done')return 1; if(st==='error'||st==='cancelled')return 0;
  const notes=j&&j.params&&j.params.mode==='notes', sum=!j||!j.params||j.params.summarize;
  if(notes){ if(st==='pipeline')return p*(sum?.9:1); if(st==='summarizing')return .9+p*.1; return sum?.9:0 }
  if(st==='extracting')return .02+p*.03;
  if(st==='transcribing')return .05+p*.60;
  if(st==='summarizing')return .65+p*.33;
  return 0;
}
async function refreshJobs(){
  try{
    const r=await api('/api/jobs'); JOBS=r.jobs;
    // 分类过滤栏
    const bar=$('catBar');
    const cats=new Map(); for(const j of JOBS){const c=j.category||''; cats.set(c,(cats.get(c)||0)+1)}
    const hasCat=[...cats.keys()].some(c=>c);
    if(hasCat||jobFilter){
      bar.style.display='flex'; bar.innerHTML='';
      const mk=(val,label,n)=>{const d=document.createElement('div');d.textContent=label+(n!=null?' '+n:'');
        if(jobFilter===val)d.classList.add('on');
        d.onclick=()=>{jobFilter=val;refreshJobs()};bar.appendChild(d)};
      mk('','全部',JOBS.length);
      for(const [c,n] of cats){ if(c) mk(c,c,n) }
      if(cats.get('')) mk('__none__','未分类',cats.get(''));
    } else bar.style.display='none';
    // 任务卡片（按分类过滤）
    const shown = jobFilter==='' ? JOBS : (jobFilter==='__none__' ? JOBS.filter(j=>!j.category) : JOBS.filter(j=>j.category===jobFilter));
    const box=$('jobList');
    if(!shown.length){box.innerHTML='<div class="empty">'+(jobFilter?'该分类下暂无任务':'暂无任务<br><span class="hint">选择一个视频开始吧</span>')+'</div>';return}
    box.innerHTML='';
    for(const j of shown){
      const el=document.createElement('div');el.className='jitem'+(CUR===j.id?' active':'');
      const revWait=isReviewBlockedJob(j);
      const pct=revWait?95:Math.round(weight(j.stage,j.progress,j)*100);
      const stCls=revWait?'review_wait':j.stage;
      const stLbl=revWait?'待确认':j.stage_label;
      const eta=(j.status==='running'&&j.eta>0)?('剩 '+fmtRemain(j.eta)):'';
      el.innerHTML=`<div class="t" title="双击重命名">${esc(j.title)}</div>
        <div class="m"><span class="chip" title="点击设置分类">${esc(j.category||'未分类')}</span><span class="st ${stCls}">${stLbl}</span><span>${fmtTime(j.created)}</span><span style="margin-left:auto">${j.status==='done'?'✓':(eta||pct+'%')}</span></div>
        <div class="minibar"><i style="width:${j.status==='done'?100:pct}%"></i></div>`;
      const chip=el.querySelector('.chip'); const cc=catColor(j.category);
      chip.style.background=cc.bg; chip.style.color=cc.fg;
      chip.onclick=(ev)=>{ev.stopPropagation();openCatMenu(ev,j.id)};
      el.ondblclick=(ev)=>{if(ev.target===chip)return;renameJob(j.id,j.title)};
      el.onclick=(ev)=>{if(ev.target===chip)return;selectJob(j.id)};
      box.appendChild(el);
    }
    if(CUR&&JOBS.some(j=>j.id===CUR)) updateMeta();
    else if(!CUR&&JOBS.length){selectJob(JOBS[0].id)}
  }catch(e){}
}
function updateMeta(){
  if(!CUR) return;
  const item=JOBS.find(j=>j.id===CUR);
  if(!item) return;
  const changed=!curJob
    || item.status!==curJob.status
    || item.stage!==curJob.stage
    || (item.attempt!==undefined && item.attempt!==curJob.attempt);
  const needStream=!isTerminalJob(item) && (!jobES || jobESId!==CUR);
  if(changed || needStream) pollDetail();
}
function closeJobStream(){
  if(jobES){
    try{ jobES.close(); }catch(e){}
    jobES=null; jobESId=null;
  }
}
function isReviewBlockedJob(j){
  if(!j || j.status!=='error'||String(j.pipeline_step||'').startsWith('7/7')) return false;
  if(SYS && SYS.content_review_enabled===false) return false;
  const st=j.review?.state||'';
  if(['errors','errors_after_patch','patch_refused','errors_no_rewrite','partial_commit'].includes(st)) return true;
  return /内容校验未通过|仍有共识问题/.test(String(j.error||''));
}
function isTerminalJob(j){
  return ['done','error','succeeded','failed','cancelled','interrupted'].includes(j?.status||'');
}
function startJobStream(jobId){
  if(!jobId || CUR!==jobId || typeof EventSource==='undefined'){
    if(CUR===jobId) pollT=setTimeout(pollDetail,800);
    return;
  }
  if(jobES && jobESId===jobId) return;
  closeJobStream();
  clearTimeout(pollT);
  const url=`/api/jobs/${encodeURIComponent(jobId)}/stream?after=${evNext}`;
  let es;
  try{ es=new EventSource(url); }catch(e){ pollT=setTimeout(pollDetail,800); return; }
  jobES=es; jobESId=jobId;
  es.addEventListener('state', ev=>{
    if(CUR!==jobId || jobES!==es) return;
    try{
      const j=JSON.parse(ev.data);
      applyJobDetail(j, jobId);
    }catch(e){}
  });
  es.addEventListener('done', ()=>{
    if(jobES===es) closeJobStream();
  });
  es.addEventListener('timeout', ()=>{
    if(jobES===es) closeJobStream();
    if(CUR===jobId) startJobStream(jobId);
  });
  es.addEventListener('error', ()=>{
    if(jobES===es) closeJobStream();
    if(CUR===jobId) pollT=setTimeout(pollDetail,1200);
  });
}
window.addEventListener('beforeunload', closeJobStream);
function selectJob(id){
  closeJobStream();
  clearTimeout(pollT);
  CUR=id; evNext=0; resCache={}; resView='render'; curRes=null;
  resEpoch=''; reviewAutoEpoch='';       // 换任务：上一次的尝试指纹与报告都不再适用
  curJob=null; reviewLoadTk='';
  $('vwRender').classList.add('active'); $('vwSource').classList.remove('active');
  $('restool').style.display='none';
  $('asrLive').style.display='none';
  $('detail').style.display='block';
  for(const b of $('detail').querySelectorAll('.tabs button')){
    b.disabled=true;
    b.classList.remove('active');
    b.style.display='none';
  }
  $('resBox').className='res';
  $('resBox').innerHTML='<div class="empty">完成后可在此查看结果</div>';
  $('dlRow').innerHTML='';
  refreshJobs(); pollDetail();
}
async function pollDetail(){
  if(!CUR) return;
  clearTimeout(pollT);
  const jobId=CUR;
  try{
    const j=await api(`/api/jobs/${jobId}?after=${evNext}`);
    if(CUR!==jobId) return;
    applyJobDetail(j, jobId);
    if(CUR===jobId && !isTerminalJob(j)){
      if(typeof EventSource!=='undefined'){
        startJobStream(jobId);
      }else{
        pollT=setTimeout(pollDetail,800);
      }
    }
    return;
  }catch(e){}
  if(CUR===jobId) pollT=setTimeout(pollDetail,1200);
}
function applyJobDetail(j, jobId){
  if(CUR!==jobId) return;
    for(const ev of j.events||[]){
      if(ev.type!=='live') continue;  // 运行日志不再展示，仅处理 ASR 实时状态
      const box=$('asrLive');
        if(j.stage==='transcribing'||j.status==='running'){
          box.style.display='flex';
          $('asrSpeed').textContent=`${ev.speed}x 实时 · ${ev.pct}% · 剩余约 ${fmtRemain(ev.remain)}`;
          $('asrText').textContent='“'+ev.text+'”';
        }
    }
    evNext=j.next||evNext;
    $('dTitle').textContent=j.title; $('dPath').textContent=j.media_path;
    const dc=$('dCat'); dc.textContent=j.category||'未分类';
    const cc=catColor(j.category); dc.style.background=cc.bg; dc.style.color=cc.fg;
    const revWait=isReviewBlockedJob(j);
    const st=$('dStatus'); st.textContent=revWait?'待确认':j.stage_label; st.className='st '+(revWait?'review_wait':j.stage);
    const pct=revWait?95:Math.round(weight(j.stage,j.progress,j)*100);
    $('dBar').style.width=(j.status==='done'?100:pct)+'%';
    $('dPct').textContent=(j.status==='done'?'100%':pct+'%')+
      (j.status==='running'&&j.eta>0?(' · 剩约 '+fmtRemain(j.eta)):'');
    $('dStage').textContent=j.status==='running'?('阶段：'+j.stage_label+(j.stage==='pipeline'&&j.pipeline_step?' · '+j.pipeline_step:'')):(j.status==='done'?'全部完成':(revWait?'已完成 95% · 待人工确认后编译 PDF':''));
    if(j.stage!=='transcribing') $('asrLive').style.display='none';
    const dErr=$('dErr');
    dErr.className='errbox'+(revWait?' warn':'');
    dErr.style.display=j.error?'block':'none'; dErr.textContent=j.error;
    const ex=(j.params&&j.params.extra_request)||'';
    $('dReq').style.display=ex?'block':'none';
    $('dReq').innerHTML=ex?`<b>本任务附加要求：</b>${esc(ex)}`:'';
    const isNotes=j.params?.mode==='notes';
    const isAudioNotes=isNotes&&j.params?.input_source==='audio';
    const rv=j.review||null;
    // 本次尝试的指纹：重试（attempt 变）/重新开始（started 变）→ 旧缓存与旧报告作废
    const epoch=`${j.attempt||1}:${j.started||0}`;
    // 同一 attempt 内报告也会被重写（先出初审、补丁后再覆盖），所以缓存键还要带
    // 报告自身的签名：只按 attempt/started 会一直显示第一次拿到的那份。
    const rvSig=rv?`${rv.generated_at||''}|${rv.state||''}|${rv.committed?1:0}|${rv.errors||0}|${rv.attempts||0}`:'';
    const sig=`${epoch}@${rvSig}|${j.status}|${!!rv?.stale}`;
    let refreshReview=false;
    if(sig!==resEpoch){
      const attemptChanged=epoch!==resEpoch.split('@')[0];
      resEpoch=sig;
      if(attemptChanged) reviewAutoEpoch='';
      // 报告签名变了 → 上一份缓存（尤其校验报告）不能再当这次的结论
      resCache={};
      const staleView=curRes&&curRes!=='transcript.txt'&&curRes!=='transcript.srt';
      if(attemptChanged&&staleView&&curRes!=='content_review.md'){
        curRes=null; $('resBox').className='res';
        $('resBox').innerHTML='<div class="empty">等待本次任务的结果 …</div>';
      }else if(staleView&&curRes==='content_review.md'){
        // 用户正看着报告、报告又被重写了（初审 → 补丁后终审）：原地重取，不先清屏打断操作
        refreshReview=true;
      }
    }
    // 任务详情可能早于系统配置到达。按服务端默认开启审校，避免首屏漏掉卡片。
    const reviewEnabled=SYS?.content_review_enabled!==false;
    const hasReviewFiles=!!(rv&&(rv.has_json||rv.has_markdown));
    const showReview=isNotes&&hasReviewFiles;
    const delivered=rvDelivered(j);
    const backgroundReview=j.status==='running'||delivered;
    const rvPrev=rvIsPrev(j, rv);
    const rtab=$('tab-content_review.md');
    if(rtab){
      rtab.style.display=showReview?'':'none';
      rtab.disabled=showReview?false:true;
      rtab.textContent=(!backgroundReview&&rv&&rv.blocking&&!rvPrev)?'🔍 内容校验报告（有问题）':'🔍 内容校验报告';
    }
    const rbox=$('dReview');
    curJob=j;
    if(rbox){
      if(isNotes && (reviewEnabled || hasReviewFiles) && !delivered){
        rbox.style.display='block';
        renderReviewCard(j, rv, rvPrev);
      }else{
        rbox.style.display='none';
      }
    }
    const stepNow=String(j.pipeline_step||'');
    const inReview=reviewEnabled && stepNow.startsWith('6b/7');
    const errText=String(j.error||'');
    const reviewErr=reviewEnabled && j.status==='error'&&(inReview||errText.includes('内容校验')||
      errText.includes('局部纠错'));
    const reviewBlocked=!!(!backgroundReview&&reviewEnabled&&rv&&rv.blocking&&!rv.stale&&!rvPrev&&showReview&&rtab);
    if(reviewBlocked&&(inReview||reviewErr)&&reviewAutoEpoch!==epoch){
      reviewAutoEpoch=epoch;
      if(!curRes||curRes==='content_review.md') showRes('content_review.md',rtab);
    }else if(refreshReview&&curRes==='content_review.md'){
      ensureRes('content_review.md');     // 报告被重写：按新键重取，旧正文不留在屏上
    }
    let dmetaPrefix=isAudioNotes?'仅语音讲义':(isNotes?'讲义':'仅语音');
    if(j.started) dmetaPrefix+=' · 开始 '+fmtTime(j.started);
    let dur=null;
    if((j.status==='running'||j.status==='queued')&&j.started){
      dur=Date.now()/1000-j.started;      // 运行中：实时用时
      window._liveDurState={jobId:j.id,prefix:dmetaPrefix,started:j.started};
      if(!window._liveDurTimer){
        window._liveDurTimer=setInterval(()=>{
          const st=window._liveDurState;
          const el=$('dMeta');
          if(!st||!el||CUR!==st.jobId) return;
          el.textContent=st.prefix+(st.prefix?' · ':'')+'用时 '+fmtDur(Date.now()/1000-st.started);
        },1000);
      }
    }else{
      window._liveDurState=null;
      if(j.finished&&j.started&&j.finished>=j.started) dur=j.finished-j.started;                 // 已结束：最终用时
    }
    let dmeta=dmetaPrefix;
    if(dur!=null) dmeta+=(dmeta?' · ':'')+'用时 '+fmtDur(dur);
    $('dMeta').textContent=dmeta;
    $('btnCancel').style.display=(j.status==='running'||j.status==='queued')?'':'none';
    const canResume=j.status==='error'||j.status==='cancelled'||
      (j.status==='done'&&(!isNotes||j.params?.summarize));
    $('btnResume').style.display=canResume?'':'none';
    $('btnResume').textContent=j.status!=='done'?'↻ 从断点继续':
      (isNotes?'↻ 重新总结（可调整要求）':'↻ 生成仅语音讲义');
    for(const [n,ok] of Object.entries(j.files||{})){
      // 报告标签页由上面的 showReview 统一决定（JSON/Markdown 有一份就能看），
      // 否则只有 JSON 的旧任务会被这一行按 Markdown 缺失置灰
      if(n==='content_review.md'||n==='content_review.json') continue;
      const b=$('tab-'+n);
      if(b){
        b.disabled=!ok;
        if(n==='notes.pdf'||n==='notes.tex') b.style.display=isNotes?'':'none';
        if(n==='summary.pdf'||n==='summary.tex') b.style.display=ok?'':'none';
      }
    }
    const hasNotesSummary=isNotes && j.files?.['summary.md'];
    $('tab-summary.md').style.display=hasNotesSummary?'':'none';
    const liveTab=$('tab-live_preview');
    if(liveTab){
      const showLive=isNotes&&(j.status==='running'||j.files?.['notes.tex']||j.files?.['notes.pdf']);
      liveTab.style.display=showLive?'':'none';
      liveTab.disabled=!showLive;
      if(showLive&&j.status==='running'&&!curRes&&!reviewBlocked){
        showRes('live_preview',liveTab);
      }else if(curRes==='live_preview'&&j.status==='running'){
        const nowTs=Date.now();
        if(!window._lastLivePoll||nowTs-window._lastLivePoll>=2800){
          window._lastLivePoll=nowTs;
          ensureLivePreview(true);
        }
      }
    }
    if(delivered&&curRes==='live_preview'){
      ensureLivePreview(true);
    }else if(j.status==='done' && !curRes){
      if(hasNotesSummary){
        showRes('summary.md',$('tab-summary.md'));
      }else if(isNotes&&!isAudioNotes){
        $('resBox').textContent='可打开讲义 PDF，或选择讲义 TeX 查看源码。';
      }else if(isAudioNotes&&j.files?.['notes.tex']){
        showRes('notes.tex',$('tab-notes.tex'));
      }else if(j.files?.['summary.tex']){
        showRes('summary.tex',$('tab-summary.tex'));
      }
    }
    const readerBtn=(isNotes&&j.files?.['notes.pdf'])?`<a href="/reader.html?job=${encodeURIComponent(j.id)}" target="_blank"><button>🎬 视频-讲义联动</button></a>`:'';
    // 校验报告的 JSON/Markdown 下载只在报告区里给一次（见 renderReviewReport），
    // 这里排除掉，免得同一份报告出现两套入口。
    $('dlRow').innerHTML=readerBtn+Object.entries(j.files||{})
      .filter(([n,ok])=>ok&&n!=='transcript.json'&&n!=='audio.wav'&&
        n!=='content_review.json'&&n!=='content_review.md')
      .map(([n])=>`<a href="/api/jobs/${j.id}/file?name=${n}" download><button>⬇ ${n}</button></a>`).join('');
}
function openResultFile(name){
  if(!CUR) return;
  window.open('/api/jobs/'+encodeURIComponent(CUR)+'/file?name='+encodeURIComponent(name),'_blank');
}
function ck(name, html=false){
  // 缓存键带上本次尝试的指纹：同一个任务重试/重跑后不会命中上一轮的旧内容
  return (CUR||'none')+'@'+resEpoch+'|'+(html?'html:':'')+name;
}
function showRes(name,btn){
  document.querySelectorAll('.tabs button').forEach(b=>b.classList.remove('active'));
  btn.classList.add('active');
  curRes=name;
  ensureRes(name);
}
function ensureRes(name){
  if(!CUR) return;
  if(name==='content_review.md'){ensureReviewRes();return}
  if(name==='live_preview'){ensureLivePreview(false);return}
  const htmlKey = (name==='summary.md' && resView==='render');
  const key = ck(name, htmlKey);
  if(resCache[key]!==undefined){renderRes(name);return}
  $('restool').style.display='none';
  const box=$('resBox');
  box.className='res';
  box.innerHTML=htmlKey
    ? '<div class="empty">加载中 …<br><span class="hint">渲染视图首次需调用本地 LaTeX 编译公式，可能需要十几秒</span></div>'
    : '<div class="empty">加载中 …</div>';
  resCache._loading=key;
  const url = htmlKey ? `/api/jobs/${CUR}/result-html?name=${name}` : `/api/jobs/${CUR}/result?name=${name}`;
  api(url).then(r=>{
    resCache[key] = (r.html!==undefined) ? r.html : r.content;
    if(resCache._loading===key) renderRes(name);
  }).catch(e=>{
    if(resCache._loading===key) box.innerHTML=`<div class="empty">${e.message.includes('尚未')?'该文件尚未生成':'加载失败: '+e.message}</div>`;
  }).finally(()=>{if(resCache._loading===key) delete resCache._loading});
}
function setView(v){
  resView=v;
  $('vwRender').classList.toggle('active',v==='render');
  $('vwSource').classList.toggle('active',v==='source');
  if(curRes==='summary.md') ensureRes('summary.md');
}
async function copyMd(){
  try{
    let c=resCache[ck('summary.md')];
    if(c===undefined){c=(await api(`/api/jobs/${CUR}/result?name=summary.md`)).content;resCache[ck('summary.md')]=c}
    await navigator.clipboard.writeText(c);toast('已复制 Markdown 源码')
  }catch(e){toast('复制失败：'+e.message,false)}
}
function renderRes(name){
  const box=$('resBox');
  if(name==='content_review.md'){
    // 校验报告：JSON 优先渲染结构化视图，坏/旧/缺失时退回 Markdown 原文
    $('restool').style.display='none';
    const doc=resCache[ck('content_review.json')];
    const md=resCache[ck('content_review.md')];
    if(doc===undefined&&md===undefined){ensureReviewRes();return}
    box.className='res';
    const files=(curJob&&curJob.files)||{};
    const rvSum=(curJob&&curJob.review)||{};
    const hasJson=files['content_review.json']!==false&&(rvSum.has_json!==false);
    const hasMd=files['content_review.md']!==false&&(rvSum.has_markdown!==false);
    const dl=[];
    if(hasJson) dl.push(`<a href="/api/jobs/${encodeURIComponent(CUR)}/file?name=content_review.json" download><button type="button">⬇ 报告 JSON</button></a>`);
    if(hasMd) dl.push(`<a href="/api/jobs/${encodeURIComponent(CUR)}/file?name=content_review.md" download><button type="button">⬇ 报告 Markdown</button></a>`);
    box.innerHTML=renderReviewReport(doc||null, md||'', curJob||{}, rvSum||null)+
      (dl.length?('<div class="rv-dl">'+dl.join('')+'</div>'):'');
    if(typeof window.renderMathInElement==='function'){
      try{
        window.renderMathInElement(box,{
          delimiters:[
            {left:'$$',right:'$$',display:true},
            {left:'$',right:'$',display:false},
            {left:'\\(',right:'\\)',display:false},
            {left:'\\[',right:'\\]',display:true}
          ],
          ignoredTags:['script','noscript','style','textarea','pre','code'],
          throwOnError:false
        });
      }catch(_){}
    }
    return;
  }
  if(name==='summary.md'){
    $('restool').style.display='flex';
    if(resView==='render'){
      const h=resCache[ck('summary.md',true)];
      if(h!==undefined){box.className='res';box.innerHTML='<div class="md">'+h+'</div>';return}
    }else{
      const c=resCache[ck('summary.md')];
      if(c!==undefined){box.className='res pre';box.textContent=c;return}
    }
  }else{
    $('restool').style.display='none';
    const c=resCache[ck(name)];
    if(c!==undefined){box.className='res pre';box.textContent=c;return}
  }
  ensureRes(name);
}
async function jobAction(act){
  if(!CUR)return;
  if(act==='cancel'&&!confirm('确认取消该任务？'))return;
  try{await api(`/api/jobs/${CUR}/${act}`,{method:'POST'});toast(act==='cancel'?'已请求取消':'已从断点恢复');await refreshJobs();pollDetail()}
  catch(e){toast(e.message,false)}
}
function onResumeClick(){
  const j=JOBS.find(x=>x.id===CUR); if(!j)return;
  if(j.status==='done'&&j.params?.mode==='notes'){
    $('rsStyle').value=(j.params&&j.params.style)||'course';
    $('rsExtra').value=(j.params&&j.params.extra_request)||'';
    $('mRespec').classList.add('open');
  }else jobAction('resume');
}
function confirmRespec(){
  if(!CUR)return;
  const style=$('rsStyle').value, extra=$('rsExtra').value.trim();
  closeModal('mRespec');
  api(`/api/jobs/${CUR}/resume`,{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({style,extra_request:extra})})
    .then(()=>{toast('已按新要求开始重新总结');refreshJobs();pollDetail()})
    .catch(e=>toast(e.message,false));
}
async function deleteJob(){
  if(!CUR||!confirm('删除任务及其所有输出文件？'))return;
  try{await api(`/api/jobs/${CUR}/delete`,{method:'POST'});closeJobStream();clearTimeout(pollT);CUR=null;$('detail').style.display='none';refreshJobs();toast('已删除')}
  catch(e){toast(e.message,false)}
}

/* ---------------- ⑥b 内容校验：状态卡 + 结构化报告 ----------------
 * 数据来源只有两个既有接口：任务详情里的 review 摘要（卡片用）和
 * content_review.json / content_review.md（报告用）。报告是模型产物，
 * 一律 esc() 后进 DOM；解析不出来就退回 Markdown 原文，绝不当 HTML 执行。
 */
// 与后端 REVIEW_STATE_LABEL 对齐：只用于报告本身缺 label 时兜底文案
const RV_STATE_TEXT={
  pass:'校验通过（未发现共识问题）', reused:'复用已通过的校验报告',
  patched:'已局部纠错，复查通过后提交', errors:'仍有共识问题（未通过校验）',
  errors_after_patch:'局部纠错后仍有共识问题', errors_no_rewrite:'只出报告，未自动改稿',
  patch_refused:'局部纠错被拒，讲义原稿未改动', patch_failed:'局部纠错未能完成',
  unverified:'未完成模型评审', unverified_after_patch:'补丁后复查未完成',
  unavailable:'评审端点不可用', partial:'评审不完整', not_reviewed:'未做模型评审',
  failed:'内容校验自身失败', no_notes:'没有可校验的讲义', missing:'本次没有校验报告',
  unreadable:'校验报告不可读', stale:'旧校验报告（与当前讲义不一致）',
  skipped:'本次未执行内容校验'
};
const RV_BLOCKING=new Set(['errors','errors_after_patch','errors_no_rewrite',
  'patch_refused','patch_failed','unverified_after_patch','failed']);
const RV_UNCOVERED=new Set(['not_reviewed','unavailable','partial','unverified',
  'unverified_after_patch']);
const RV_CAT_LABEL={
  formula_error:'公式算错/变形错误', derivation_gap:'推导跳步', definition_error:'定义写错',
  condition_error:'条件缺失/写错', conclusion_error:'结论写错', notation_error:'记号不一致',
  citation_error:'引用/来源不符', typo:'笔误', logic_error:'逻辑错误'
};

function rvArr(v){return Array.isArray(v)?v:[]}
function rvObj(v){return v&&typeof v==='object'&&!Array.isArray(v)?v:{}}
function rvNum(v){const n=Number(v);return Number.isFinite(n)?n:0}
function rvTxt(v){return typeof v==='string'?v:(v==null?'':String(v))}
function rvLine(a,b){
  const s=rvNum(a), e=rvNum(b)||s;
  if(!s) return '';
  return s===e?('第 '+s+' 行'):('第 '+s+'–'+e+' 行');
}
function rvCatLabel(it){
  const raw=rvTxt(it.category_label)||rvTxt(it.category);
  return RV_CAT_LABEL[rvTxt(it.category)]||raw||'未分类';
}
// 后端把 patch_refused / patch_failed 等都归成 state=failed（label 一律「内容校验自身失败」）；
// 报告里的 commit_reason 更具体，有就用它，免得把「补丁被拒」说成「校验自己崩了」。
function rvStateText(rv, st){
  const reason=rvTxt(rv&&rv.reason);
  if(st==='failed'&&reason) return '内容校验未通过：'+reason;
  return RV_STATE_TEXT[st]||rvTxt(rv&&rv.label)||'未完成评审';
}
// 状态标签只放一句话，长原因交给下面的说明行
function rvClip(text, n){
  const t=rvTxt(text).replace(/\s+/g,' ').trim();
  if(!t) return '';
  if(t.length<=n) return t;
  const cut=t.slice(0,n);
  const stop=Math.max(cut.lastIndexOf('：'), cut.lastIndexOf('，'), cut.lastIndexOf('；'), cut.lastIndexOf('。'));
  return (stop>=Math.max(6,Math.floor(n/3))?cut.slice(0,stop):cut)+'…';
}
// 报告是不是上一轮留下的（与 pollDetail 共用同一判据，避免两处口径漂移）
function rvIsPrev(j, rv){
  const ts=rv&&rv.generated_at?(Date.parse(rv.generated_at)||0):0;
  const started=j&&j.started?Math.floor(j.started)*1000:0;
  // 仅后端确认本轮复用且讲义哈希匹配时，旧时间的报告才属于本次任务。
  if(rv?.state==='reused'&&!rv.stale&&!rv.blocking) return false;
  return !!(ts&&(j?.status==='queued'||(started&&ts<started)));
}

/* ---- 卡片：四个阶段 + 一句结论 ---- */
function rvDelivered(j){
  return (j?.status==='done'||j?.status==='succeeded')&&!!j.files?.['notes.pdf'];
}
function rvIsPartialCommit(rv, st){
  return !!(rv&&rv.committed&&(rv.partial_commit||RV_BLOCKING.has(st)||st==='errors'||rvNum(rv.errors)>0));
}

function rvStageModel(j, rv, prev){
  const step=String((j&&j.pipeline_step)||'');
  const num=parseInt(step,10)||0;
  const isVerify=step.indexOf('6b/7 内容校验')===0;
  const isPatch=step.indexOf('6b/7 局部纠错')===0;
  const isCompile=step.indexOf('7/7')===0;
  const running=j&&j.status==='running', queued=j&&j.status==='queued';
  const isErr=j&&j.status==='error', cancelled=j&&j.status==='cancelled';
  const done=j&&(j.status==='done'||j.status==='succeeded');
  const hasPdf=!!(j&&j.files&&j.files['notes.pdf']);
  const fresh=!!(rv&&!prev&&rv.state&&rv.state!=='missing'&&rv.state!=='unreadable');
  const st=(rv&&rv.state)||'missing';
  const blocked=!!(rv&&rv.blocking);
  const uncovered=RV_UNCOVERED.has(st);
  const writeDone=fresh||isVerify||isPatch||num>=7||done;
  const s=(name,label,cls,note)=>({name,label,cls,note:note||''});

  let write;
  if(queued) write=s('写稿','待处理','wait');
  else if(running&&num===6&&!isVerify&&!isPatch) write=s('写稿','进行中','run','正在逐节写稿');
  else if(writeDone) write=s('写稿','已完成','done');
  else if((isErr||cancelled)&&num>=6) write=s('写稿','已中断','bad');
  else if(isErr||cancelled) write=s('写稿','未开始','muted');
  else write=s('写稿',fresh?'已完成':'待处理',fresh?'done':'wait');

  let verify;
  if(running&&isVerify) verify=s('校验','进行中','run','正在分块独立评审');
  else if(fresh&&(st==='pass'||st==='reused'||st==='patched')) verify=s('校验','已通过','done',rvStateText(rv,st));
  else if(fresh&&RV_BLOCKING.has(st)) verify=s('校验','有共识问题','bad',rvStateText(rv,st));
  else if(fresh&&uncovered) verify=s('校验','未完成评审','warn',rvStateText(rv,st));
  else if(fresh&&st==='stale') verify=s('校验','报告已过期','warn');
  else if(running&&(isPatch||isCompile)) verify=s('校验','已完成','done');
  else if((isErr||cancelled)&&(isVerify||isPatch||isCompile)&&!fresh) verify=s('校验','未完成','bad','没跑出结论');
  else if(prev) verify=s('校验','待处理','wait','上一轮的报告不算本次结论');
  else if(queued) verify=s('校验','待处理','wait');
  else if(running) verify=s('校验','待处理','wait');
  else verify=s('校验','未完成评审','warn','本次没有结论');

  let patch;
  const partialCommit=rvIsPartialCommit(rv, st);
  if(running&&isPatch) patch=s('局部修补','进行中','run','只改错误所在单元并复查');
  else if(fresh&&st==='reused') patch=s('局部修补','无需修补','muted');
  else if(fresh&&partialCommit) patch=s('局部修补','部分已提交','warn',
    rvClip(rvTxt(rv.reason)||'部分补丁复查通过已落盘，其余已回滚',34));
  else if(fresh&&rv.committed) patch=s('局部修补','已提交','done',
    rv.scope==='changed_regions'
      ?('复查仅覆盖改动区域 '+(rv.covered_lines||0)+'/'+(rv.lecture_lines||0)+' 行')
      :'复查通过后写入 notes.tex');
  else if(fresh&&(st==='patch_refused'||st==='patch_failed'||st==='errors_no_rewrite'))
    patch=s('局部修补','未提交','bad',rvClip(rvTxt(rv.reason),34));
  else if(fresh&&(st==='errors'||st==='errors_after_patch')) patch=s('局部修补','未提交','bad','源码保持原样');
  else if(fresh&&st==='pass') patch=s('局部修补','无需修补','muted');
  // 上一轮的报告只能描述上一轮，不能冒充本次的修补结果
  else if(prev&&rv&&rv.committed) patch=s('局部修补','上一轮已提交','muted');
  else if(prev&&rv&&rv.blocking) patch=s('局部修补','上一轮未提交','wait');
  else if(queued) patch=s('局部修补','待处理','wait');
  else if(running&&isCompile) patch=s('局部修补','已完成','done');
  else if((isErr||cancelled)&&isPatch){
    // 停在「局部纠错」且报告说明了原因（多为补丁被拒/失败）：说「未提交」，别含糊成「中断」
    patch=(fresh&&rvTxt(rv.reason))?s('局部修补','未提交','bad',rvTxt(rv.reason))
      :s('局部修补','已中断','bad');
  }
  else if(isErr&&blocked) patch=s('局部修补','已阻断','bad');
  else if(done&&!fresh) patch=s('局部修补','未进行','muted');
  else patch=s('局部修补','待处理','wait');

  let compile;
  if(done&&hasPdf) compile=s('编译','已完成','done');
  else if(running&&isCompile) compile=s('编译','进行中','run','正在本地编译 PDF');
  else if((isErr||cancelled)&&isCompile) compile=s('编译','已失败','bad','见上方错误');
  else if(running&&(isVerify||isPatch)) compile=s('编译','等待复查','wait','复查结束后自动编译 PDF');
  else if(blocked&&!prev) compile=s('编译','已阻断','bad','校验未通过，未进入编译');
  else if(done&&!hasPdf) compile=s('编译','无 PDF','warn');
  else compile=s('编译','待处理','wait');
  return [write,verify,patch,compile];
}

function rvCardState(j, rv, prev){
  const step=String((j&&j.pipeline_step)||'');
  const st=(rv&&rv.state)||'missing';
  if(prev) return {cls:'warn',text:'上一轮报告'};
  if(j&&j.status==='queued') return {cls:'wait',text:'等待开始'};
  if(j&&j.status==='running'&&step.indexOf('6b/7 内容校验')===0) return {cls:'run',text:'校验中'};
  if(j&&j.status==='running'&&step.indexOf('6b/7 局部纠错')===0) return {cls:'run',text:'修补与复查中'};
  if(rv&&rv.stale) return {cls:'warn',text:'报告与讲义不一致'};
  if(st==='reused') return {cls:'ok',text:'已通过（复用报告）'};
  if(rvDelivered(j)&&(RV_BLOCKING.has(st)||RV_UNCOVERED.has(st)||rvNum(rv?.errors)>0))
    return {cls:'warn',text:'PDF 已生成，审校有待核实项'};
  if(rvIsPartialCommit(rv, st)) return {cls:'warn',text:'部分已提交（仍有共识问题）'};
  if(rv&&rv.committed) return {cls:'ok',text:'已通过（修补已提交）'};
  if(st==='pass') return {cls:'ok',text:'已通过（无需修补）'};
  if(st==='missing'&&rv&&rv.has_markdown) return {cls:'warn',text:'报告只有 Markdown'};
  if(RV_BLOCKING.has(st)) return {cls:'bad',text:rvClip(rvStateText(rv, st), 30)};
  if(RV_UNCOVERED.has(st)) return {cls:'warn',text:rvClip(rvStateText(rv, st), 30)};
  if(st==='missing'||st==='unreadable'||st==='stale') return {cls:'warn',text:RV_STATE_TEXT[st]||'无报告'};
  if(j&&j.status==='running') return {cls:'wait',text:'尚未开始校验'};
  if(j&&(j.status==='error'||j.status==='cancelled')) return {cls:'warn',text:'未完成评审'};
  return {cls:'wait',text:'待处理'};
}

function rvCardNote(j, rv, prev){
  const st=(rv&&rv.state)||'missing';
  if(prev) return '结果区显示的是上一轮留下的报告，本次任务还没出结论。';
  if(rv&&rv.stale) return '报告与当前讲义不一致，不能当作本次结论；重试会重新校验。';
  if(j&&j.status==='running'&&String(j.pipeline_step||'').indexOf('6b/7')===0)
    return '校验期间进度条照常推进，结论以报告为准。';
  if(st==='reused') return '本次复用已通过的校验报告，讲义和评审配置均未变化。';
  if(rvDelivered(j)&&(RV_BLOCKING.has(st)||RV_UNCOVERED.has(st)||rvNum(rv?.errors)>0))
    return '可直接阅读 PDF。未确认的修改没有写入讲义，详情见内容校验报告。';
  if(rvIsPartialCommit(rv, st))
    return rvTxt(rv&&rv.reason)||'已按区提交复查通过的补丁，但仍有未消除的共识问题，编译已阻断。';
  if(rv&&rv.committed) return '已按报告做局部修补，复查只覆盖改动范围；其余部分仍是第一次评审的结论。';
  // 长原因（补丁被拒 / 校验失败）放这里，卡片上只看得到短标签
  if(RV_BLOCKING.has(st)) return rvTxt(rv&&rv.reason)||'校验未通过，编译被拦下；逐条问题与反例见「内容校验报告」。';
  if(RV_UNCOVERED.has(st)) return '本次评审没有覆盖全文，不能算「已检查」。';
  if(st==='pass') return '全文分块评审未发现共识问题。';
  if(st==='missing'||st==='unreadable') return '本次任务还没有可读的校验报告。';
  return '';
}

function renderReviewCard(j, rv, prev){
  const box=$('dReview');
  if(!box) return;
  const automatic=j.status==='running'&&/^(6b|7)\/7/.test(j.pipeline_step||'');
  const stage=automatic&&String(j.pipeline_step).startsWith('7/7')?{cls:'run',text:'正在编译'}:rvCardState(j, rv, prev);
  const steps=rvStageModel(j, rv, prev);
  const st=$('dReviewState');
  st.className='rc-state '+stage.cls;
  st.textContent=stage.text;
  const meta=[];
  if(rv&&rv.generated_at&&!prev) meta.push('报告 '+(Date.parse(rv.generated_at)?fmtTime(Date.parse(rv.generated_at)/1000):rv.generated_at));
  if(prev&&rv&&rv.generated_at) meta.push('上一轮报告 '+(Date.parse(rv.generated_at)?fmtTime(Date.parse(rv.generated_at)/1000):rv.generated_at));
  if(j.status!=='running'&&rv&&rv.errors&&!prev) meta.push('共识问题 '+rv.errors+' 条');
  if(j.status!=='running'&&rv&&rv.pending&&!prev) meta.push('待复核 '+rv.pending+' 条');
  if(rv&&rv.committed&&rv.scope==='changed_regions')
    meta.push('复查 '+(rv.covered_lines||0)+'/'+(rv.lecture_lines||0)+' 行');
  $('dReviewMeta').textContent=meta.join(' · ');
  $('dReviewSteps').innerHTML=automatic?'':steps.map(s=>
    '<li class="rc-step '+s.cls+'"'+(s.note?' title="'+esc(s.note)+'"':'')+'>'+
    '<span class="rc-k">'+esc(s.name)+'</span>'+
    '<span class="rc-v">'+esc(s.label)+'</span>'+
    (s.note?'<span class="rc-n">'+esc(rvClip(s.note, 34))+'</span>':'')+'</li>').join('');
  const note=$('dReviewNote');
  if(automatic){note.textContent='';note.hidden=true;return}
  const txt=rvCardNote(j, rv, prev);
  note.hidden=!txt; note.textContent=txt;
}

/* ---- 报告：JSON → 结构化视图，坏/旧/缺失 → Markdown 原文 ---- */
function parseReviewJson(text){
  if(!text) return null;
  let doc;
  try{doc=JSON.parse(text)}catch(e){return null}
  if(!doc||typeof doc!=='object'||Array.isArray(doc)) return null;
  // 只认像报告的对象；别的（旧格式/别的 JSON）一律退回 Markdown 原文
  const keys=['status','confirmed_errors','pending','patch','coverage','attempts','report_version'];
  return keys.some(k=>k in doc)?doc:null;
}

function rvIssueHtml(it, idx, canEdit=false){
  const o=rvObj(it);
  const line=rvLine(o.tex_line, o.tex_line_end);
  const quote=rvTxt(o.quote);
  const reason=rvTxt(o.reason);
  const counter=rvTxt(o.counterexample)||rvTxt(o.check);
  const ev=rvObj(o.evidence);
  const excerpt=rvTxt(ev.excerpt);
  const section=[rvTxt(o.section), rvTxt(o.subsection)].filter((v,i,a)=>v&&a.indexOf(v)===i).join(' · ');
  const conf=rvTxt(o.confidence);
  const votes=rvNum(o.independent_votes)||rvNum(o.votes);
  const more=[];
  if(quote) more.push('<div class="rv-label">原文</div><div class="rv-quote">'+esc(quote)+'</div>');
  if(counter) more.push('<div class="rv-label">'+(o.counterexample?'反例/核验':'核验')+'</div>'+
    '<div class="rv-quote rv-counter">'+esc(counter)+'</div>');
  if(excerpt) more.push('<div class="rv-label">来源证据</div><div class="rv-quote">'+
    esc(excerpt)+(ev.clock?'（'+esc(rvTxt(ev.clock))+'）':'')+'</div>');
  const lnNum=rvNum(o.tex_line);
  const lnEnd=rvNum(o.tex_line_end)||lnNum;
  const editBtn=(canEdit&&lnNum>0&&o.confirmed!==false)
    ?('<button type="button" class="rv-edit-btn" style="margin-left:auto;font-size:11px;padding:2px 8px;cursor:pointer" '+
      'onclick="rvEditTexLine(this,'+lnNum+','+lnEnd+')">✎ 修改此行并重编</button>')
    :'';
  return '<div class="rv-item">'+
    '<div class="rv-item-top"><span class="rv-cat">'+esc([o.issue_id,o.severity,rvCatLabel(o)].filter(Boolean).join(' · '))+'</span>'+
    (line?'<span class="rv-lines">'+esc(line)+'</span>':'')+
    (section?'<span class="rv-sec-name">'+esc(section)+'</span>':'')+
    (conf?'<span class="rv-conf">'+esc(conf==='high'?'高置信':conf==='low'?'低置信':conf)+'</span>':'')+
    (votes>1?'<span class="rv-conf">'+votes+' 路一致</span>':'')+
    editBtn+'</div>'+
    (reason?'<p class="rv-reason">'+esc(reason)+'</p>':'')+
    (more.length?'<details class="rv-more"><summary>原文与核验</summary>'+more.join('')+'</details>':'')+
    '</div>';
}

async function rvIgnoreAndCompile(btn){
  if(!CUR||btn.disabled) return;
  const jid=CUR;
  if(!isTerminalJob(curJob)){toast('任务仍在处理，请等修补和复查结束。',false);return}
  btn.disabled=true;
  try{
    const r=await api(`/api/jobs/${encodeURIComponent(CUR)}/ignore-review`,{method:'POST'});
    if(CUR!==jid) return;
    if(r&&r.ok){toast('已排队，标红剩余疑点并编译，原稿保留');await refreshJobs()}
    else toast('任务状态已变化，正在刷新进度。',false);
  }catch(e){if(CUR===jid){btn.disabled=false;toast(e.message||'操作失败',false)}}
  finally{if(CUR===jid) pollDetail()}
}

async function rvEditTexLine(btn, startLn, endLn){
  if(!CUR||!startLn) return;
  const item=btn.closest('.rv-item');
  if(!item) return;
  let box=item.querySelector('.rv-inline-edit');
  if(box){box.remove();return}
  let tex=resCache[ck('notes.tex')];
  if(tex===undefined){
    try{
      const r=await api(`/api/jobs/${encodeURIComponent(CUR)}/result?name=notes.tex`);
      tex=String((r&&r.content)||'');
      resCache[ck('notes.tex')]=tex;
    }catch(e){toast('无法读取 notes.tex：'+(e.message||e),false);return}
  }
  const lines=tex.split('\n');
  const slice=lines.slice(Math.max(0,startLn-1), Math.min(lines.length,endLn)).join('\n');
  box=document.createElement('div');
  box.className='rv-inline-edit';
  box.style.cssText='margin-top:8px;padding:8px;background:#fafbfc;border:1px solid #d0d7de;border-radius:6px';
  box.innerHTML='<div style="font-size:12px;color:#57606a;margin-bottom:4px">编辑 notes.tex 第 '+startLn+(endLn>startLn?'–'+endLn:'')+' 行：</div>'+
    '<textarea class="rv-edit-ta" rows="3" style="width:100%;font-family:monospace;font-size:12px;box-sizing:border-box"></textarea>'+
    '<div style="margin-top:6px;display:flex;gap:8px">'+
    '<button type="button" class="rv-save-btn">保存并重编 PDF</button>'+
    '<button type="button" class="rv-cancel-btn">取消</button></div>';
  box.querySelector('.rv-edit-ta').value=slice;
  box.querySelector('.rv-cancel-btn').onclick=()=>box.remove();
  box.querySelector('.rv-save-btn').onclick=async()=>{
    const val=box.querySelector('.rv-edit-ta').value;
    try{
      const r=await api(`/api/jobs/${encodeURIComponent(CUR)}/edit-tex`,{
        method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({start_line:startLn,end_line:endLn,replacement:val,recompile:true})
      });
      if(r&&r.ok){
        delete resCache[ck('notes.tex')];
        box.remove();
        toast('已保存修改，正在重编 PDF');
        await refreshJobs();
        pollDetail();
      }else toast('保存失败',false);
    }catch(e){toast(e.message||'保存失败',false)}
  };
  item.appendChild(box);
}

function rvPatchHtml(p){
  const o=rvObj(p);
  const range=[rvNum(o.start),rvNum(o.end)].filter(Boolean);
  const line=range.length?(range[0]===range[1]?('第 '+range[0]+' 行'):('第 '+range[0]+'–'+range[1]+' 行')):'';
  const quote=rvTxt(o.quote), repl=rvTxt(o.replacement), why=rvTxt(o.why);
  const body=[];
  if(quote) body.push('<div class="rv-label">原文</div><div class="rv-quote">'+esc(quote)+'</div>');
  if(repl) body.push('<div class="rv-label">改后</div><div class="rv-quote rv-new">'+esc(repl)+'</div>');
  if(why) body.push('<div class="rv-label">为什么这么改</div><div class="rv-reason">'+esc(why)+'</div>');
  return '<div class="rv-item"><div class="rv-item-top">'+
    (line?'<span class="rv-lines">'+esc(line)+'</span>':'')+
    (o.kind?'<span class="rv-sec-name">'+esc(rvTxt(o.kind))+'</span>':'')+
    '</div>'+
    (body.length?'<details class="rv-more"><summary>改动内容</summary>'+body.join('')+'</details>':'')+'</div>';
}

function rvRegionsText(regions){
  return rvArr(regions).map(r=>{
    const a=rvNum(rvObj(r).start), b=rvNum(rvObj(r).end)||a;
    return a?(a===b?String(a):(a+'–'+b)):'';
  }).filter(Boolean).join(' / ');
}

function renderReviewReport(doc, md, j, rv){
  const prev=rvIsPrev(j, rv);
  const stale=!!(rv&&rv.stale);
  const banner=[];
  if(prev) banner.push('这是上一轮留下的报告，本次任务还没出结论。');
  if(stale) banner.push('报告与当前讲义不一致，不能当作本次结论。');
  const head=banner.length?'<div class="rv-banner">'+banner.map(esc).join(' ')+'</div>':'';
  if(!doc){
    if(md) return '<div class="rv">'+head+
      '<div class="rv-note">没有可用的结构化 JSON（旧格式、缺失或解析失败），以下是原始 Markdown 报告。</div>'+
      '<pre class="rv-raw">'+esc(md)+'</pre></div>';
    return '<div class="rv">'+head+'<div class="empty">该任务还没有内容校验报告</div></div>';
  }
  const status=rvTxt(doc.status);
  const patch=rvObj(doc.patch);
  const committed=patch.committed===true;
  const performed=patch.performed===true;
  const applied=rvArr(patch.applied);
  const refused=rvArr(patch.refused);
  const confirmed=rvArr(doc.confirmed_errors);
  const pending=rvArr(doc.pending);
  const coverage=rvObj(doc.coverage);
  const scope=rvObj(patch.re_review&&patch.re_review.scope) ;
  const covScope=rvObj(coverage.scope);
  const reStatus=rvTxt(rvObj(patch.re_review).status);
  const notCovered=rvArr(coverage.not_covered);
  const attempts=rvArr(doc.attempts);
  const blocks=rvObj(coverage.blocks);
  // 复查范围以补丁后的 re_review 为准，旧报告退回 coverage.scope；
  // 行数一律从 scope 读，不再用 blocks 的全文行数冒充复查范围。
  const scopeKind=rvTxt(scope.kind)||rvTxt(covScope.kind);
  const changedOnly=scopeKind==='changed_regions';
  const scRegions=rvArr(scope.regions).length?rvArr(scope.regions):rvArr(covScope.regions);
  const scCovered=rvNum(scope.covered_lines)||rvNum(covScope.covered_lines);
  const scLecture=rvNum(scope.lecture_lines)||rvNum(covScope.lecture_lines);
  // 报告自称 pass，但评审没跑完整（有分块没评完/评审端点异常）→ 不能算通过
  const reviewStatus=rvTxt(rvObj(coverage.review).status);
  const incomplete=!!((reviewStatus&&reviewStatus!=='ok')||rvNum(blocks.failed)>0);

  // 标题：先看补丁，再看评审状态；未覆盖绝不写成「通过」
  let cls='warn', title=RV_STATE_TEXT[status]||'状态未记录';
  if(status==='pass'||status==='reused'){
    if(incomplete){cls='warn';title='校验未覆盖全文（不能算通过）'}
    else if(!prev&&!stale&&rv?.state==='reused'){cls='ok';title='已通过（复用报告）'}
    else if(committed){cls='ok';title='已通过（局部修补已提交）'}
    else{cls='ok';title='已通过（无需修补）'}
  }else if(RV_BLOCKING.has(status)||status==='errors'){
    cls='bad'; title=RV_STATE_TEXT[status]||'仍有共识问题';
  }else if(RV_UNCOVERED.has(status)){
    cls='warn'; title=RV_STATE_TEXT[status]||'未完成评审';
  }
  // 补丁结论单独一行，不被总状态盖住：被拒/未提交/部分提交必须说清楚
  const isPartialPatch=!!(committed&&(patch.partial_commit===true||RV_BLOCKING.has(status)||status==='errors'));
  let patchFlag='', patchCls='muted';
  if(isPartialPatch){
    patchFlag='部分已提交（仍有未通过补丁已回滚）';
    patchCls='warn';
  }else if(committed){patchFlag='已提交（补丁已写入 notes.tex）';patchCls='ok'}
  else if(performed){patchFlag='未提交：'+(rvTxt(patch.commit_reason)||'复查未通过');patchCls='bad'}
  else if(applied.length||refused.length||rvTxt(patch.reason)||rvTxt(patch.commit_reason)){
    const why=[rvTxt(patch.commit_reason), rvTxt(patch.reason)]
      .filter((t,i,a)=>t&&a.indexOf(t)===i).join('；')||
      ((refused.length?refused.length+' 处无法安全修补':'补丁未落盘'));
    patchFlag='未提交：'+why; patchCls='bad';
  }else if(RV_BLOCKING.has(status)||status==='errors'){
    // 首审报告通常在「局部纠错」之前写出，里面还没有修补记录：如实说没有，不替它下结论
    patchFlag='未修补：报告里没有修补结果'; patchCls='bad';
  }else{patchFlag='本轮未做局部修补';patchCls='muted'}

  const kv=[];
  // 覆盖/复查范围只在这里说一次（行数一律取 scope），「复查范围」小节只列行段，
  // 同页不重复同一句结论。
  if(changedOnly){
    const chunks=rvNum(blocks.total)?('分块 '+rvNum(blocks.reviewed)+'/'+rvNum(blocks.total)+' 块'+
      (rvNum(blocks.failed)?('，'+rvNum(blocks.failed)+' 块没评完'):'')+'，'):'';
    kv.push(['复查覆盖','改动区域'+chunks+'讲义 '+scCovered+'/'+scLecture+' 行']);
    kv.push(['复查范围','仅改动区域，不是全文复查']);
    if(reStatus) kv.push(['复查结果',reStatus==='pass'?'复查通过':RV_STATE_TEXT[reStatus]||reStatus]);
  }else{
    if(rvNum(blocks.total)) kv.push(['评审覆盖','全文分块 '+rvNum(blocks.reviewed)+'/'+rvNum(blocks.total)+' 块'+
      (rvNum(blocks.failed)?('，'+rvNum(blocks.failed)+' 块没评完'):'')+
      (rvNum(blocks.lecture_lines)?('，讲义 '+rvNum(blocks.lecture_lines)+' 行'):'')]);
    if(reStatus) kv.push(['复查结果',reStatus==='pass'?'复查通过':RV_STATE_TEXT[reStatus]||reStatus]);
  }
  if(incomplete&&reviewStatus&&reviewStatus!=='ok')
    kv.push(['评审完整度','评审端点状态 '+reviewStatus+'，本轮没评完']);
  if(rvNum(doc.attempt_count)) kv.push(['评审次数',rvNum(doc.attempt_count)+' 次'+
    (rvNum(doc.pending_truncated)?('（另有 '+rvNum(doc.pending_truncated)+' 条待复核未列出）'):'')]);
  if(rvObj(coverage.evidence).available===false) kv.push(['来源证据','无 fuse.json：只能按正文自检，来源一致性未覆盖']);
  const delivered=rvDelivered(j);
  if(delivered) kv.push(['讲义','PDF 已生成，可直接阅读。']);
  else if(j?.status==='running') kv.push(['讲义','自动处理并编译中，无需手动操作。']);
  else if(rvTxt(doc.next_action)) kv.push(['下一步',rvTxt(doc.next_action)]);
  if(rvTxt(doc.generated_at)) kv.push(['报告时间',rvTxt(doc.generated_at)]);

  const canEdit=isTerminalJob(j)&&!stale&&rv?.has_json!==false;
  const hasErrors=status==='errors'&&confirmed.length>0;
  if(hasErrors&&!delivered&&isTerminalJob(j)&&stale){
    kv.push(['人工处理','讲义已改变，请重新校验后再处理。']);
  }else if(hasErrors&&!delivered&&prev&&canEdit){
    kv.push(['人工处理','上轮报告与当前原稿一致，可保留疑点重新标红编译。']);
  }
  const ignoreBtn=(!delivered&&canEdit&&hasErrors&&['errors','annotated'].includes(rv?.state))
    ?('<div class="rv-actions" style="margin-top:8px;display:flex;gap:8px;flex-wrap:wrap">'+
      '<button type="button" class="rv-ignore-btn" onclick="rvIgnoreAndCompile(this)">保留疑点，标红编译并按设置上传</button>'+
      '</div>')
    :'';
  const sum='<div class="rv-sum '+cls+'">'+
    '<div class="rv-sum-main"><span class="rv-sum-title">'+esc(title)+'</span>'+
    '<span class="rv-flag '+patchCls+'">'+esc(patchFlag)+'</span></div>'+
    (kv.length?'<div class="rv-kv">'+kv.map(([k,v])=>
      '<span class="rv-k">'+esc(k)+'</span><span class="rv-v">'+esc(v)+'</span>').join('')+'</div>':'')+
    ignoreBtn+'</div>';

  // 问题：本轮已修补时，顶层 confirmed_errors 会空 —— 原始问题在 attempts 快照里。
  // 快照优先取「全文评审」那一轮（full_document / 旧版没有 scope）：改动区域的复查
  // 快照只覆盖改动行，代表不了初审结论。措辞只在真的提交后说「已修补」。
  const patched=!!(applied.length||committed||performed||refused.length);
  let issues=confirmed, issuesNote='';
  if(!rvArr(doc.issue_history).length&&!issues.length&&(patched||status==='pass'||status==='patched')){
    const isFull=a=>{const k=rvTxt(rvObj(rvObj(a).scope).kind);return !k||k==='full_document'};
    const withErrs=a=>rvArr(rvObj(a).confirmed_errors).length>0;
    let pick=null;
    for(let i=attempts.length-1;i>=0;i--) if(withErrs(attempts[i])&&isFull(attempts[i])){pick=attempts[i];break}
    if(!pick) for(let i=attempts.length-1;i>=0;i--) if(withErrs(attempts[i])){pick=attempts[i];break}
    if(pick){
      const o=rvObj(pick);
      issues=rvArr(o.confirmed_errors);
      issuesNote=(committed?'已修补的原始问题':'初审确认的问题')+
        '（第 '+(rvNum(o.attempt)||1)+' 次评审快照）';
    }
  }
  // 报告说「有问题」却没列出条目时不能写成「没有问题」——只能说报告里没写
  const issueEmpty=(RV_BLOCKING.has(status)||status==='errors')
    ? '报告判定未通过，但没有列出具体问题；原因见上面的状态与原始 Markdown 报告。'
    : (incomplete?'本轮没有列出共识问题；但评审没覆盖全文，不能据此认为没问题。'
      : '没有确认的共识问题。');
  const issueSec='<section class="rv-sec"><h4>共识问题 <span class="rv-count">'+
    issues.length+' 条</span></h4>'+
    (issuesNote?'<p class="rv-sub">'+esc(issuesNote)+'</p>':'')+
    (issues.length?issues.map((item,i)=>rvIssueHtml(item,i,canEdit)).join(''):
      '<p class="rv-empty">'+esc(issueEmpty)+'</p>')+'</section>';

  // 待复核：单独折叠，不与「确认错误」混在一起
  const pendingSec=pending.length?'<details class="rv-sec"><summary>待复核 <span class="rv-count">'+
    pending.length+' 条</span></summary>'+
    '<p class="rv-sub">C 为可补充的推导，D 为表达建议，E 为待核实线索。均不触发自动改稿。</p>'+
    pending.map((item,i)=>rvIssueHtml(item,i,canEdit)).join('')+'</details>':'';

  // 补丁：只列真正写进去的改动与拒绝原因
  const records=rvArr(doc.issue_history);
  const names={confirmed:'确认错误',withdrawn:'已撤销',pending:'待核实',resolved:'已验收',
    candidate_rolled_back:'仅候选稿，已回滚'};
  const historySec=records.length?'<details class="rv-sec"><summary>问题追踪（'+records.length+'）</summary>'+
    records.map(row=>{
      const item=rvObj(row);
      const events=rvArr(item.events).map(raw=>{
        const ev=rvObj(raw), f=rvObj(ev.finding);
        const why=f.rebuttal||rvObj(f.arbitration).proof||f.reason;
        return '<div class="rv-sub">'+esc([names[ev.state]||ev.state,f.severity,
          f.tex_line?'L'+f.tex_line:'',why].filter(Boolean).join(' · '))+'</div>';
      }).join('');
      return '<div class="rv-item">'+esc(rvTxt(item.id))+events+'</div>';
    }).join('')+'</details>':'';
  const patchLines=[];
  if(applied.length) patchLines.push('<div class="rv-sub">共 '+applied.length+' 处改动</div>'+
    applied.map(rvPatchHtml).join(''));
  if(refused.length) patchLines.push('<div class="rv-label">未采纳</div>'+
    refused.map(r=>{const o=rvObj(r);
      const line=rvLine(o.tex_line,(rvArr(o.range).length?rvObj(o.range).end:o.tex_line));
      const rng=rvArr(o.range).length?('第 '+rvArr(o.range).join('–')+' 行'):line;
      return '<div class="rv-item"><div class="rv-item-top">'+
        (rng?'<span class="rv-lines">'+esc(rng)+'</span>':'')+'</div>'+
        '<p class="rv-reason">'+esc(rvTxt(o.reason)||'未说明原因')+'</p></div>'}).join(''));
  const rolledBack=rvArr(patch.rolled_back);
  if(rolledBack.length) patchLines.push('<div class="rv-label">复查未通过已回滚</div>'+
    rolledBack.map(r=>{const o=rvObj(r);
      const rng=rvArr(o.range).length?('第 '+rvArr(o.range).join('–')+' 行'):'';
      return '<div class="rv-item"><div class="rv-item-top">'+
        (rng?'<span class="rv-lines">'+esc(rng)+'</span>':'')+'</div>'+
        '<p class="rv-reason">'+esc(rvTxt(o.reason)||'所在区域复查仍有共识问题，已回滚')+'</p></div>'}).join(''));
  const patchSec=(patchLines.length||rvTxt(patch.commit_reason))?
    '<section class="rv-sec"><h4>局部修补</h4>'+
    '<p class="rv-flag-line '+patchCls+'">'+esc(patchFlag)+'</p>'+
    patchLines.join('')+'</section>':'';

  // 复查范围：结论与行数已在摘要里说过，这里只列行段，同页不再重复整句。
  const regions=rvRegionsText(scRegions);
  // 复查范围只在真的做过复查时单独成节：首审（coverage.scope=full_document、没有
  // patch.re_review）范围已经写在「评审覆盖」摘要里，再来一节「全文分块复查」是重复。
  const hasReReview=Object.keys(rvObj(patch.re_review)).length>0;
  const scopeSec=(changedOnly||hasReReview)?
    '<section class="rv-sec"><h4>复查范围</h4>'+
    (changedOnly
      ?(regions?'<p class="rv-line rv-mono">覆盖行段：'+esc(regions)+'</p>'
        :'<p class="rv-line">报告没有记录具体改动行段。</p>')
      :('<p class="rv-line">全文分块复查'+
        ((scLecture||rvNum(blocks.lecture_lines))?('（'+(scLecture||rvNum(blocks.lecture_lines))+' 行）'):'')+'</p>'+
        (regions?'<p class="rv-line rv-mono">覆盖行段：'+esc(regions)+'</p>':'')))+
    '</section>':'';

  const notCoveredSec=notCovered.length?
    '<details class="rv-sec"><summary>未覆盖说明 <span class="rv-count">'+
    notCovered.length+' 条</span></summary><ul class="rv-list">'+
    notCovered.map(t=>'<li>'+esc(rvTxt(t))+'</li>').join('')+'</ul></details>':'';

  const history=attempts.length?'<details class="rv-sec"><summary>评审历史 <span class="rv-count">'+
    attempts.length+' 次</span></summary><ul class="rv-list">'+
    attempts.map(a=>{const o=rvObj(a);
      const bits=[rvTxt(o.when)||'—', RV_STATE_TEXT[rvTxt(o.status)]||rvTxt(o.status)||'—',
        rvTxt(o.scope)==='changed_regions'?'仅复查改动区域':'全文评审',
        '问题 '+rvArr(o.confirmed_errors).length+' 条'];
      return '<li>第 '+rvNum(o.attempt)+' 次：'+esc(bits.join(' · '))+'</li>'}).join('')+
    '</ul></details>':'';

  const rawMd=md?'<details class="rv-sec"><summary>原始 Markdown 报告（逐字）</summary>'+
    '<pre class="rv-raw">'+esc(md)+'</pre></details>':'';
  return '<div class="rv">'+head+sum+issueSec+pendingSec+historySec+patchSec+scopeSec+
    notCoveredSec+history+rawMd+'</div>';
}

/* ---- 渐进式实时预览：ASR 大纲 + ⑥ 逐节 KaTeX 渲染 ---- */
function _texToPreviewHtml(tex){
  let s=String(tex||'');
  // 去掉时间戳宏，保留核心数学与中文内容
  s=s.replace(/\\tsmarkcopy\{[^}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}/g,'$1');
  s=s.replace(/\\tstamp\{([^}]*)\}\{[^}]*\}/g,'<span style="color:#6e7781;font-size:11px"> [$1]</span>');
  s=s.replace(/\\section\*?\{([^}]+)\}/g,'');
  s=s.replace(/\\subsection\*?\{([^}]+)\}/g,'\n<h5>$1</h5>\n');
  s=s.replace(/\\paragraph\{([^}]+)\}/g,'\n<strong>$1：</strong>');
  s=s.replace(/\\begin\{(definition|theorem|lemma|proposition|corollary|example|proof|remark)\}(?:\[([^\]]*)\])?/g,
    (_,env,t)=>`\n<div style="border-left:3px solid #0969da;padding:4px 10px;margin:6px 0;background:#f6f8fa"><strong>${esc(env+(t?' ('+t+')':''))}</strong><br>`);
  s=s.replace(/\\end\{(definition|theorem|lemma|proposition|corollary|example|proof|remark)\}/g,'</div>\n');
  s=s.replace(/\\adjustbox\{[^{}]*\}\{\\?\$\\displaystyle\s*/g,'$$');
  s=s.replace(/\$\}/g,'$$');
  s=s.replace(/\\begin\{center\}([\s\S]*?)\\end\{center\}/g,(_,inner)=>{
    if(/\\includegraphics|\\begin\{tikzpicture\}/.test(inner))
      return '<div style="color:#57606a;font-size:12px;font-style:italic">[插图将在终版 PDF 中排版]</div>';
    return inner;
  });
  s=s.replace(/\\item\b/g,'<br>• ');
  s=s.replace(/\\begin\{(itemize|enumerate)\}|\\end\{(itemize|enumerate)\}/g,'');
  // 转义非占位 HTML 尖括号（保留上面生成的安全标签）
  const safeTags=[];
  s=s.replace(/<(\/?(?:h5|strong|div|br|span)(?:\s+style="[^"]*")?)>/g,(m)=>{
    safeTags.push(m);return `@@TAG${safeTags.length-1}@@`;
  });
  s=esc(s).replace(/@@TAG(\d+)@@/g,(_,i)=>safeTags[Number(i)]);
  return s.replace(/\n{2,}/g,'<br><br>').replace(/\n/g,' ');
}

function renderLivePreview(data){
  const box=$('resBox');
  if(!box) return;
  $('restool').style.display='none';
  box.className='res';
  const secs=Array.isArray(data.sections)?data.sections:[];
  const done=Number(data.sections_done)||0;
  const total=Number(data.sections_total)||secs.length;
  let banner='';
  if(data.pdf_ready){
    banner='<div style="padding:10px 12px;border-radius:8px;background:#dafbe1;border:1px solid #4ac26b;margin-bottom:12px;display:flex;align-items:center;justify-content:space-between">'+
      '<span>✅ <strong>终版 PDF 已就绪</strong>（以下为讲义章节预览）</span>'+
      '<button type="button" onclick="openResultFile(\'notes.pdf\')">📄 打开终版 PDF</button></div>';
  }else if(total>0){
    banner=`<div style="padding:10px 12px;border-radius:8px;background:#ddf4ff;border:1px solid #54aeff;margin-bottom:12px">`+
      `⚡ <strong>正在逐节生成讲义</strong>：已完成 <strong>${done} / ${total}</strong> 节（每完成一节自动刷新）</div>`;
  }else if(data.asr_ready){
    banner=`<div style="padding:10px 12px;border-radius:8px;background:#fff8c5;border:1px solid #d4a72c;margin-bottom:12px">`+
      `⚡ <strong>语音转写已完成</strong>（共 ${data.transcript_total||0} 句），正在整理板书并生成讲义，下方可先浏览转写内容</div>`;
  }else{
    banner='<div style="padding:10px 12px;border-radius:8px;background:#f6f8fa;border:1px solid #d0d7de;margin-bottom:12px">'+
      '⚡ 正在采集视频板书与语音转写，完成后将在此实时流出转写与讲义内容…</div>';
  }
  let body='';
  if(secs.length){
    body=secs.map(sec=>{
      const span=(sec.t_start!=null&&sec.t_end!=null)?` <span style="font-size:11px;color:#57606a">[${fmtDur(sec.t_start)}–${fmtDur(sec.t_end)}]</span>`:'';
      if(sec.status==='done'&&sec.tex){
        return `<section class="lp-sec" style="margin-bottom:14px;padding:10px 12px;border:1px solid #e5e7eb;border-radius:8px">`+
          `<h4 style="margin:0 0 8px 0">${sec.index}. ${esc(sec.title||'')}${span}</h4>`+
          `<div class="lp-body" style="line-height:1.75;font-size:14px">${_texToPreviewHtml(sec.tex)}</div></section>`;
      }
      return `<section class="lp-sec lp-pending" style="margin-bottom:10px;padding:8px 12px;border:1px dashed #d0d7de;border-radius:8px;color:#57606a">`+
        `⏳ ${sec.index}. ${esc(sec.title||'')}${span}（生成中…）</section>`;
    }).join('');
  }else if(data.asr_ready&&Array.isArray(data.transcript_preview)&&data.transcript_preview.length){
    body='<div class="lp-asr" style="line-height:1.8;font-size:13px">'+
      data.transcript_preview.map(u=>`<div style="margin-bottom:4px"><span style="color:#0969da;font-family:monospace;margin-right:8px">[${fmtDur(u.start||0)}]</span>${esc(u.text||'')}</div>`).join('')+
      (data.transcript_total>data.transcript_preview.length?`<div style="color:#57606a;margin-top:8px">… 其余 ${data.transcript_total-data.transcript_preview.length} 句（共 ${data.transcript_total} 句）</div>`:'')+
      '</div>';
  }
  box.innerHTML='<div class="lp-wrap">'+banner+body+'</div>';
  if(typeof window.renderMathInElement==='function'){
    try{
      window.renderMathInElement(box,{
        delimiters:[
          {left:'$$',right:'$$',display:true},
          {left:'$',right:'$',display:false},
          {left:'\\(',right:'\\)',display:false},
          {left:'\\[',right:'\\]',display:true}
        ],
        ignoredTags:['script','noscript','style','textarea','pre','code'],
        throwOnError:false
      });
    }catch(_){}
  }
}

function ensureLivePreview(silent){
  if(!CUR) return;
  const jid=CUR;
  if(!silent){
    const box=$('resBox');
    if(box){box.className='res';box.innerHTML='<div class="empty">加载实时预览 …</div>'}
  }
  api(`/api/jobs/${encodeURIComponent(jid)}/live-preview`).then(data=>{
    if(CUR!==jid||curRes!=='live_preview') return;
    renderLivePreview(data||{});
  }).catch(e=>{
    if(!silent&&CUR===jid&&curRes==='live_preview'){
      const box=$('resBox');
      if(box) box.innerHTML='<div class="empty">实时预览加载失败：'+esc(e.message||String(e))+'</div>';
    }
  });
}

/* ---- 报告取数：JSON + Markdown 一起拿，只渲染当前任务/当前标签页 ---- */
let reviewLoadTk='';
function ensureReviewRes(){
  if(!CUR) return;
  const jKey=ck('content_review.json'), mKey=ck('content_review.md');
  const box=$('resBox');
  $('restool').style.display='none';
  if(resCache[jKey]!==undefined||resCache[mKey]!==undefined){renderRes('content_review.md');return}
  box.className='res';
  box.innerHTML='<div class="empty">加载校验报告 …</div>';
  const tk=(reviewLoadTk=CUR+'@'+resEpoch), jid=CUR;
  Promise.allSettled([
    api(`/api/jobs/${jid}/result?name=content_review.json`).then(r=>r.content),
    api(`/api/jobs/${jid}/result?name=content_review.md`).then(r=>r.content)
  ]).then(([js,md])=>{
    if(reviewLoadTk!==tk||CUR!==jid) return;        // 换任务/重试：旧回包作废
    resCache[jKey]=js.status==='fulfilled'?parseReviewJson(js.value):null;
    resCache[mKey]=md.status==='fulfilled'?String(md.value||''):'';
    if(curRes!=='content_review.md') return;        // 人已经切走：只入缓存，不抢视图
    renderRes('content_review.md');
  });
}

/* ---------------- boot ---------------- */
syncMode();
setupUpload();
loadCourseDirs().catch(()=>{});
loadSys().catch(()=>{});
refreshJobs().then(()=>{ if(JOBS.length&&!CUR) selectJob(JOBS[0].id); });
setInterval(refreshJobs,2500);
document.addEventListener('visibilitychange',()=>{
  if(!document.hidden){
    refreshJobs();
    if(CUR) pollDetail();
  }
});
setInterval(loadSys,30000);
