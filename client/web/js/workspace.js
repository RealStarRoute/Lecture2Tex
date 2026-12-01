
const $=id=>document.getElementById(id);
let CFG=null, SYS=null, JOBS=[], CUR=null, evNext=0, resCache={}, pollT=null, resView='render', curRes=null, jobFilter='';

async function api(path, opts){
  const r=await fetch(path,opts);
  const j=await r.json().catch(()=>({error:'响应解析失败'}));
  if(!r.ok) throw new Error(j.error||('HTTP '+r.status));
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
  const badges=[
    `<span class="badge ${SYS.device.includes('CUDA')?'ok':''}">${SYS.device.startsWith('CUDA')?'⚡ '+SYS.device:'🖥 '+SYS.device}</span>`,
    `<span class="badge ${SYS.asr_available?'ok':'bad'}">ASR: ${SYS.asr_model||'-'}${SYS.asr_available===false?'（环境未就绪）':''}</span>`,
    `<span class="badge">LLM: ${SYS.llm_model||'-'}${SYS.llm_provider_effective==='local'?'（本地）':'（云端）'}</span>`,
    `<span class="badge ${SYS.notes_api?'ok':''}">讲义: ${SYS.notes_api?'云端 API':'本地模型'}</span>`,
    `<span class="badge ${SYS.has_key?'ok':'bad'}">${SYS.has_key?('🔑 '+SYS.key_masked):'⚠ 未配置 API Key'}</span>`,
  ].join('');
  $('sysline').innerHTML=badges;
  if(!notesBackendChosen) $('backend').value=SYS.default_backend||'local';
  syncNotesBackend();
}
function syncNotesBackend(chosen=false){
  if(chosen) notesBackendChosen=true;
  const isAudio=$('mode').value==='audio';
  const useApi=$('backend').value==='api';
  $('notesBackendInfo').hidden=false;
  $('notesApiSettings').hidden=SYS?.notes_api_source==='pipeline' && useApi;
  const status=$('notesBackendStatus');
  if(!useApi){
    status.textContent=isAudio?'使用本地模型写稿。':'使用本地模型识别和写稿。';
  }else if(SYS?.notes_api_source==='settings'){
    status.textContent=isAudio?'自动使用设置中的 API 写稿。':'自动使用设置中的 API。板书识别需要模型支持图片输入。';
  }else if(SYS?.notes_api_source==='pipeline'){
    status.textContent='使用已配置的讲义 API。';
  }else{
    status.textContent='请在设置中填写 API 地址、模型和密钥。';
  }
}
async function openSettings(){
  CFG=await api('/api/config');
  $('sKey').value=''; $('sKey').placeholder=CFG.llm.api_key?('已配置 '+CFG.llm.api_key):'粘贴 API Key（支持任意 OpenAI 兼容接口）';
  $('sProvider').value=(CFG.llm.provider==='glm'?'api':(CFG.llm.provider||'auto'));
  $('sModel').value=CFG.llm.model; $('sBase').value=CFG.llm.base_url;
  $('sTemp').value=CFG.llm.temperature; $('sChunk').value=CFG.llm.chunk_chars;
  $('sWorkers').value=CFG.llm.max_workers; $('sTimeout').value=CFG.llm.timeout;
  if($('sPriceIn')) $('sPriceIn').value=(CFG.llm.price_prompt!=null && CFG.llm.price_prompt!=='')?CFG.llm.price_prompt:'';
  if($('sPriceOut')) $('sPriceOut').value=(CFG.llm.price_completion!=null && CFG.llm.price_completion!=='')?CFG.llm.price_completion:'';
  $('sPrompt').value=CFG.asr.initial_prompt||'';
  $('mSettings').classList.add('open');
}
async function saveSettings(){
  try{
    const pinRaw=$('sPriceIn')?$('sPriceIn').value.trim():'';
    const poutRaw=$('sPriceOut')?$('sPriceOut').value.trim():'';
    const body={llm:{provider:$('sProvider').value,model:$('sModel').value.trim(),base_url:$('sBase').value.trim(),
      temperature:parseFloat($('sTemp').value)||0.6, chunk_chars:parseInt($('sChunk').value)||6000,
      max_workers:parseInt($('sWorkers').value)||2, timeout:parseInt($('sTimeout').value)||600,
      price_prompt:pinRaw===''?null:parseFloat(pinRaw),
      price_completion:poutRaw===''?null:parseFloat(poutRaw)},
      asr:{initial_prompt:$('sPrompt').value.trim()}};
    const k=$('sKey').value.trim(); if(k) body.llm.api_key=k;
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
function pickFile(){ if(browseSel){ $('mediaPath').value=browseSel; closeModal('mBrowse'); } }
function closeModal(id){$(id).classList.remove('open')}

/* ---------------- course dirs（data/<课程名>/<讲次编号>/） ---------------- */
let COURSE_DIRS=[];
async function loadCourseDirs(preferName=''){
  try{
    const r=await api('/api/vault/course-dirs');
    COURSE_DIRS=r.courses||[];
    const sel=$('targetCourse');
    if(!sel) return;
    const prev=preferName||sel.value;
    sel.innerHTML=COURSE_DIRS.map(c=>`<option value="${esc(c.name)}">${esc(c.label)}（已有 ${c.lecture_count} 讲 · 下一讲 #${c.next_no}）</option>`).join('')
      +'<option value="__new__">＋ 新建自定义课程…</option>';
    if(prev && COURSE_DIRS.some(c=>c.name===prev)){
      sel.value=prev;
    }else if(COURSE_DIRS.length && prev!=='__new__'){
      sel.value=COURSE_DIRS[COURSE_DIRS.length-1].name;
    }else{
      sel.value='__new__';
    }
    onTargetCourseChange();
  }catch(_){}
}
function selectedCourseName(){
  const sel=$('targetCourse');
  if(!sel) return '';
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
  const name=selectedCourseName();
  if(!name){
    hint.textContent='请先选择已有课程或输入自定义课程名（中/英文，如：高等代数）；若通过“浏览”选已在 data/ 内的视频则原地运行。';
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

/* ---------------- upload（本机文件 → 服务器） ---------------- */
const UP_MEDIA_EXTS=['mp4','mkv','ts','flv','avi','mov','wmv','webm','m4v','mpg','mpeg','3gp','rmvb','rm','vob','m2ts','mts','mp3','wav','m4a','aac','flac','ogg','opus','wma'];
let upXHR=null;
function upMediaOk(name){const m=name.match(/\.([^.]+)$/);return !!m&&UP_MEDIA_EXTS.includes(m[1].toLowerCase())}
function pickLocalFile(){ if(!upXHR) $('fileInput').click() }
function cancelUpload(){ if(upXHR) upXHR.abort() }
function uploadFile(file){
  if(upXHR) return toast('已有上传在进行中',false);
  if(!upMediaOk(file.name)) return toast('不支持的文件类型：'+file.name,false);
  const course=selectedCourseName();
  if(!course){
    toast('请先选择已有课程，或输入要新建的课程名（中/英文）',false);
    $('newCourseName')?.focus();
    return;
  }
  if(file.size > 8*1024*1024) return uploadFileChunked(file, course);
  const x=new XMLHttpRequest(), t0=Date.now();
  upXHR=x;
  $('upRow').style.display='block'; $('upBar').style.width='0%';
  $('upText').textContent=`上传中：${file.name} → data/${course}/（${fmtSize(file.size)}）`;
  x.open('POST','/api/upload?course='+encodeURIComponent(course));
  x.setRequestHeader('X-Upload-Course',encodeURIComponent(course));
  x.responseType='json';
  x.upload.onprogress=e=>{
    if(!e.lengthComputable)return;
    const pct=Math.round(e.loaded/e.total*100), el=(Date.now()-t0)/1000;
    const sp=el>0?e.loaded/el:0, remain=sp>0?(e.total-e.loaded)/sp:0;
    $('upBar').style.width=pct+'%';
    $('upText').textContent=`上传中 ${pct}% · ${fmtSize(e.loaded)}/${fmtSize(e.total)} · ${fmtSize(sp)}/s${remain?' · 剩余约 '+fmtRemain(remain):''}`;
  };
  x.onload=()=>{
    const r=x.response;
    if(x.status===200&&r&&r.path){
      $('upBar').style.width='100%';
      const destNote=r.course&&r.lecture_no?`data/${r.course}/${r.lecture_no}/${r.saved_name||r.name}`:r.name;
      $('upText').textContent=`已保存到 ${destNote}（${fmtSize(r.size)}），点“开始”原地运行`;
      $('mediaPath').value=r.path;
      loadCourseDirs(r.course||course);
      toast(`已保存到 data/${r.course||course}/${r.lecture_no||''}`);
    }else{
      const msg=(r&&r.error)||('HTTP '+x.status);
      $('upText').textContent='上传失败：'+msg;
      toast('上传失败：'+msg,false);
    }
  };
  x.onerror=()=>{ $('upText').textContent='上传失败：网络中断'; toast('上传失败：网络中断',false) };
  x.onabort=()=>{ $('upRow').style.display='none'; toast('已取消上传',false) };
  x.addEventListener('loadend',()=>{ if(upXHR===x) upXHR=null });
  const fd=new FormData();
  fd.append('file',file,file.name);
  x.send(fd);
}
function uploadFileChunked(file, course=''){
  const chunkSize=16*1024*1024, total=file.size;
  const uid=('u'+Date.now()+Math.random().toString(16).slice(2)).replace(/[^A-Za-z0-9_-]/g,'').slice(0,40);
  const t0=Date.now();
  $('upRow').style.display='block'; $('upBar').style.width='0%';
  $('upText').textContent=`上传中：${file.name}${course?' → data/'+course+'/':''}（${fmtSize(total)}）`;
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
        $('upText').textContent=`上传中 ${pct}% · ${fmtSize(done)}/${fmtSize(total)} · ${fmtSize(sp)}/s${remain?' · 剩余约 '+fmtRemain(remain):''}`;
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
  (async()=>{
    while(offset < total && !aborted){
      let r=null, err=null;
      for(let n=0;n<3 && !aborted;n++){
        try{ r=await put(offset); err=null; break }
        catch(e){ err=e; if(String(e.message)==='已取消') break; await new Promise(z=>setTimeout(z,800*(n+1))) }
      }
      if(aborted) return;
      if(!r) throw err||new Error('上传失败');
      if(typeof r.offset==='number') offset=r.offset;
      if(r.complete){
        $('upBar').style.width='100%';
        const destNote=r.course&&r.lecture_no?`data/${r.course}/${r.lecture_no}/${r.saved_name||r.name}`:r.name;
        $('upText').textContent=`已保存到 ${destNote}（${fmtSize(r.size)}），点“开始”原地运行`;
        $('mediaPath').value=r.path;
        loadCourseDirs(r.course||course);
        toast(`已保存到 data/${r.course||course}/${r.lecture_no||''}`);
        return;
      }
    }
  })().catch(e=>{
    if(String(e.message)==='已取消'){ $('upRow').style.display='none'; toast('已取消上传',false); }
    else { $('upText').textContent='上传失败：'+e.message; toast('上传失败：'+e.message,false); }
  });
}

function setupUpload(){
  const z=$('dropZone'), fi=$('fileInput');
  z.addEventListener('click',()=>pickLocalFile());
  fi.addEventListener('change',e=>{ const f=e.target.files[0]; if(f) uploadFile(f); e.target.value=''; });
  ['dragenter','dragover'].forEach(ev=>z.addEventListener(ev,e=>{e.preventDefault();z.classList.add('drag')}));
  ['dragleave','drop'].forEach(ev=>z.addEventListener(ev,e=>{e.preventDefault();z.classList.remove('drag')}));
  z.addEventListener('drop',e=>{ const f=e.dataTransfer&&e.dataTransfer.files&&e.dataTransfer.files[0]; if(f) uploadFile(f) });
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
    if($('backend').value==='api' && SYS && !SYS.notes_api){
      toast('请先配置讲义 API',false);
      await openSettings();
      return;
    }
    const audio=$('mode').value==='audio';
    const r=await api('/api/jobs',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({path:p,mode:'notes',backend:$('backend').value,
                           input_source:audio?'audio':undefined,
                           course:selectedCourseName(),
                           summarize:!audio&&$('alsoSum').checked,
                           language:$('lang').value,style:$('style').value,
                           extra_request:$('extraReq').value.trim()})});
    toast('任务已创建'); $('mediaPath').value=''; $('extraReq').value='';
    loadCourseDirs();
    await refreshJobs(); selectJob(r.job.id);
  }catch(e){toast('创建失败: '+e.message,false)}
  finally{$('btnStart').disabled=false}
}
function syncMode(){
  const notes=$('mode').value==='notes';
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
      const pct=Math.round(weight(j.stage,j.progress,j)*100);
      const eta=(j.status==='running'&&j.eta>0)?('剩 '+fmtRemain(j.eta)):'';
      el.innerHTML=`<div class="t" title="双击重命名">${esc(j.title)}</div>
        <div class="m"><span class="chip" title="点击设置分类">${esc(j.category||'未分类')}</span><span class="st ${j.stage}">${j.stage_label}</span><span>${fmtTime(j.created)}</span><span style="margin-left:auto">${j.status==='done'?'✓':(eta||pct+'%')}</span></div>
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
function updateMeta(){ /* 由 pollDetail 统一刷新，列表轮询不再重复请求 */ }
function selectJob(id){
  CUR=id; evNext=0; resCache={}; resView='render'; curRes=null;
  $('vwRender').classList.add('active'); $('vwSource').classList.remove('active');
  $('restool').style.display='none';
  $('asrLive').style.display='none';
  $('detail').style.display='block';
  for(const b of $('detail').querySelectorAll('.tabs button')){
    b.disabled=true;
    b.classList.remove('active');
    if(!b.id.startsWith('tab-transcript.')) b.style.display='none';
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
    const st=$('dStatus'); st.textContent=j.stage_label; st.className='st '+j.stage;
    const pct=Math.round(weight(j.stage,j.progress,j)*100);
    $('dBar').style.width=(j.status==='done'?100:pct)+'%';
    $('dPct').textContent=(j.status==='done'?'100%':pct+'%')+
      (j.status==='running'&&j.eta>0?(' · 剩约 '+fmtRemain(j.eta)):'');
    $('dStage').textContent=j.status==='running'?('阶段：'+j.stage_label+(j.stage==='pipeline'&&j.pipeline_step?' · '+j.pipeline_step:'')):(j.status==='done'?'全部完成':'');
    if(j.stage!=='transcribing') $('asrLive').style.display='none';
    $('dErr').style.display=j.error?'block':'none'; $('dErr').textContent=j.error;
    const ex=(j.params&&j.params.extra_request)||'';
    $('dReq').style.display=ex?'block':'none';
    $('dReq').innerHTML=ex?`<b>本任务附加要求：</b>${esc(ex)}`:'';
    const isNotes=j.params?.mode==='notes';
    const isAudioNotes=isNotes&&j.params?.input_source==='audio';
    let dmeta=isAudioNotes?'仅语音讲义':(isNotes?'完整讲义':'仅语音');
    if(j.started) dmeta+=' · 开始 '+fmtTime(j.started);
    let dur=null;
    if((j.status==='running'||j.status==='queued')&&j.started) dur=Date.now()/1000-j.started;      // 运行中：实时用时
    else if(j.finished&&j.started&&j.finished>=j.started) dur=j.finished-j.started;                 // 已结束：最终用时
    if(dur!=null) dmeta+=(dmeta?' · ':'')+'用时 '+fmtDur(dur);
    $('dMeta').textContent=dmeta;
    $('btnCancel').style.display=(j.status==='running'||j.status==='queued')?'':'none';
    const canResume=j.status==='error'||j.status==='cancelled'||
      (j.status==='done'&&(!isNotes||j.params?.summarize));
    $('btnResume').style.display=canResume?'':'none';
    $('btnResume').textContent=j.status!=='done'?'↻ 从断点继续':
      (isNotes?'↻ 重新总结（可调整要求）':'↻ 生成仅语音讲义');
    for(const [n,ok] of Object.entries(j.files||{})){
      const b=$('tab-'+n);
      if(b){
        b.disabled=!ok;
        if(n==='notes.pdf'||n==='notes.tex') b.style.display=isNotes?'':'none';
        if(n==='summary.pdf'||n==='summary.tex') b.style.display=ok?'':'none';
      }
    }
    const hasNotesSummary=isNotes && j.files?.['summary.md'];
    $('tab-summary.md').style.display=hasNotesSummary?'':'none';
    if(j.status==='done' && !curRes){
      if(hasNotesSummary){
        showRes('summary.md',$('tab-summary.md'));
      }else if(isNotes&&!isAudioNotes){
        $('resBox').textContent='可打开讲义 PDF，或选择讲义 TeX 查看源码。';
      }else if(j.files?.['transcript.txt']){
        showRes('transcript.txt',$('tab-transcript.txt'));
      }else if(isAudioNotes&&j.files?.['notes.tex']){
        showRes('notes.tex',$('tab-notes.tex'));
      }else if(j.files?.['summary.tex']){
        showRes('summary.tex',$('tab-summary.tex'));
      }
    }
    const readerBtn=(isNotes&&j.files?.['notes.pdf'])?`<a href="/reader.html?job=${encodeURIComponent(j.id)}" target="_blank"><button>🎬 视频-讲义联动</button></a>`:'';
    $('dlRow').innerHTML=readerBtn+Object.entries(j.files||{}).filter(([n,ok])=>ok&&n!=='transcript.json'&&n!=='audio.wav')
      .map(([n])=>`<a href="/api/jobs/${j.id}/file?name=${n}" download><button>⬇ ${n}</button></a>`).join('');
  }catch(e){}
  if(CUR===jobId) pollT=setTimeout(pollDetail,800);
}
function openResultFile(name){
  if(!CUR) return;
  window.open('/api/jobs/'+encodeURIComponent(CUR)+'/file?name='+encodeURIComponent(name),'_blank');
}
function ck(name, html=false){ return (CUR||'none')+'|'+(html?'html:':'')+name; }
function showRes(name,btn){
  document.querySelectorAll('.tabs button').forEach(b=>b.classList.remove('active'));
  btn.classList.add('active');
  curRes=name;
  ensureRes(name);
}
function ensureRes(name){
  if(!CUR) return;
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
  try{await api(`/api/jobs/${CUR}/${act}`,{method:'POST'});toast(act==='cancel'?'已请求取消':'已从断点恢复');refreshJobs()}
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
  try{await api(`/api/jobs/${CUR}/delete`,{method:'POST'});CUR=null;$('detail').style.display='none';refreshJobs();toast('已删除')}
  catch(e){toast(e.message,false)}
}

/* ---------------- boot ---------------- */
syncMode();
setupUpload();
loadCourseDirs().catch(()=>{});
loadSys().catch(()=>{});
refreshJobs().then(()=>{ if(JOBS.length&&!CUR) selectJob(JOBS[0].id); });
setInterval(refreshJobs,2500);
setInterval(loadSys,30000);
