// Regression: reproduce PKU-Art's viewport-sized descendants in a native lightbox.
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const assert = require('node:assert/strict');
const {spawnSync} = require('node:child_process');
const {pathToFileURL} = require('node:url');
const edge = process.env.EDGE_BINARY || 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const source = fs.readFileSync(path.join(__dirname, '../web/js/pku_dialogs.js'), 'utf8');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'l2t-dialog-'));
try {
  for (const [width,height] of [[1280,720],[800,600],[600,400]]) {
    const html = `<!doctype html><html><head><meta charset="utf-8"><style>
      #content>div,#content>div>div,#content>div>div>div {height:fit-content;min-height:100vh;padding:0}
      .lb-wrapper {position:fixed;inset:0;width:100vw;height:100vh;background:transparent}
      .lb-content.CookieConsent {overflow:auto;height:100vh}
      #content {width:445px;margin:auto}.privacyPolicyContainer {position:relative}
      .consent-title,.consent-footer {padding:12px}.consent-message {padding:10px}
      [hidden]{display:none!important}
    </style></head><body><div class="lb-overlay"></div>
    <div class="lb-wrapper lb-wrapper-absolute" role="dialog" id="nativeShell">
    <div class="lb-content CookieConsent"><div id="content"><div id="containerdiv" class="container privacyPolicyContainer clearfix">
    <div role="dialog" aria-labelledby="dialog-consent-title" aria-describedby="dialog-consent-message" id="privacy">
    <h1 class="consent-title" id="dialog-consent-title">隐私、Cookie 和使用条款</h1>
    <div class="consent-message" id="dialog-consent-message">${'<p>Blackboard 隐私政策和 Cookie 使用条款。</p>'.repeat(50)}</div>
    <div class="consent-footer"><button id="confirm" onclick="window.accepted=true">确定</button></div>
    </div></div></div></div></div>
    <div role="dialog" id="other">普通课程对话框</div>
    <div role="dialog" hidden id="hidden">Privacy Cookie Terms</div>
    <script>window.accepted=false;window.beforeHeight=document.getElementById('privacy').getBoundingClientRect().height;</script>
    <script>${source}</script><script>${source}</script>
    <script>
    const late=document.createElement('div');late.className='ui-dialog';late.id='late';
    late.innerHTML='<div class="ui-dialog-content">Privacy Cookie Terms</div><div class="ui-dialog-buttonpane"><button>OK</button></div>';
    document.body.appendChild(late);
    setTimeout(()=>{
      const d=document.getElementById('privacy'), r=d.getBoundingClientRect();
      const b=document.getElementById('confirm').getBoundingClientRect();
      const title=document.getElementById('dialog-consent-title').getBoundingClientRect();
      const c=d.querySelector('.consent-message');
      const result={viewport:[innerWidth,innerHeight],before:beforeHeight,
        fits:r.top>=0&&r.left>=0&&r.bottom<=innerHeight+1&&r.right<=innerWidth+1,
        centered:Math.abs(r.x+r.width/2-innerWidth/2)<2&&Math.abs(r.y+r.height/2-innerHeight/2)<2,
        titleFits:title.top>=r.top&&title.bottom<=r.bottom,
        buttonFits:b.top>=r.top&&b.bottom<=r.bottom+1,
        scrolls:c.scrollHeight>c.clientHeight&&getComputedStyle(c).overflowY==='auto',
        untouched:!document.getElementById('other').classList.contains('l2t-privacy-dialog'),
        hiddenUntouched:!document.getElementById('hidden').classList.contains('l2t-privacy-dialog'),
        shellUntouched:!document.getElementById('nativeShell').classList.contains('l2t-privacy-dialog'),
        late:late.classList.contains('l2t-privacy-dialog'),
        managed:document.querySelectorAll('#nativeShell.l2t-privacy-dialog, #privacy.l2t-privacy-dialog').length,
        styles:document.querySelectorAll('#l2t-privacy-dialog-style').length,accepted:window.accepted};
      const out=document.createElement('pre');out.id='result';out.textContent=JSON.stringify(result);document.body.appendChild(out);
    },100);
    </script></body></html>`;
    const file=path.join(tmp,`${width}.html`);fs.writeFileSync(file,html);
    const r=spawnSync(edge,['--headless=new','--disable-gpu','--no-first-run',
      `--user-data-dir=${path.join(tmp, 'profile-'+width)}`,`--window-size=${width},${height}`,
      '--virtual-time-budget=1000','--dump-dom',pathToFileURL(file).href],{encoding:'utf8',timeout:45000,windowsHide:true});
    assert.equal(r.status,0,r.stderr);
    const match=r.stdout.match(/<pre id="result">([^<]+)<\/pre>/);assert.ok(match,'No browser result: '+r.stderr);
    const data=JSON.parse(match[1]);
    assert.ok(data.before>data.viewport[1],'Fixture must reproduce overflowing dialog');
    for(const name of ['fits','centered','titleFits','buttonFits','scrolls','untouched','hiddenUntouched','shellUntouched','late']) assert.equal(data[name],true,JSON.stringify(data));
    assert.equal(data.managed,1,'Nested native dialog must be laid out only once');
    assert.equal(data.styles,1,'Repeated injection must be idempotent');
    assert.equal(data.accepted,false,'Must never auto-accept terms');
    console.log('PASS',width,height,JSON.stringify(data));
  }
} finally {
  assert.equal(path.dirname(path.resolve(tmp)), path.resolve(os.tmpdir()));
  assert.ok(path.basename(tmp).startsWith('l2t-dialog-'));
  fs.rmSync(tmp,{recursive:true,force:true});
}
