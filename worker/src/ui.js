// 画面（ログイン・初回の登録・持ち主の準備・予備コードでの復旧・管理ページ）。色は案R「明るい水色」、黒い面は使わない
import { esc } from "./util.js";

const CSS = `
:root{color-scheme:only light;--bg:#fff;--page:#eef8fd;--ink:#132a44;--sub:#56708a;--rule:#dbe7f1;--panel:#f3f9fe;--blue:#0b72c4;--sky:#27aae2;--yellow:#ffd966;--red:#e0483a;--ok:#0a8a4a}
*{box-sizing:border-box;min-width:0}
html,body{margin:0}
body{background:var(--page);color:var(--ink);font:16px/1.7 "Noto Sans JP",system-ui,-apple-system,sans-serif;min-height:100vh}
h1,h2,h3,.brand{font-family:"Zen Kaku Gothic New","Noto Sans JP",sans-serif}
.bar{background:linear-gradient(120deg,#0b72c4,#27aae2 70%,#62d6ef);color:#fff;padding:14px 0 28px;
 -webkit-mask:linear-gradient(#000,#000) top/100% calc(100% - 14px) no-repeat,url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 400 24' preserveAspectRatio='none'><path d='M0 10 C 50 22 100 0 150 10 S 250 22 300 10 S 380 2 400 10 V24 H0Z' fill='%23000' transform='translate(0 24) scale(1 -1)'/></svg>") bottom/100% 15px no-repeat;
 mask:linear-gradient(#000,#000) top/100% calc(100% - 14px) no-repeat,url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 400 24' preserveAspectRatio='none'><path d='M0 10 C 50 22 100 0 150 10 S 250 22 300 10 S 380 2 400 10 V24 H0Z' fill='%23000' transform='translate(0 24) scale(1 -1)'/></svg>") bottom/100% 15px no-repeat}
.wrap{max-width:560px;margin:0 auto;padding:0 18px}
.wide .wrap{max-width:880px}
.brand{font-weight:900;font-size:21px;line-height:1.2}
.bar small{display:block;opacity:.9;font-size:13px;margin-top:2px}
main{padding:18px 0 48px}
.card{background:var(--bg);border-radius:16px;box-shadow:0 2px 10px #0b72c41f;padding:22px 20px;margin:0 0 16px}
.card h1{font-size:22px;margin:0 0 6px;font-weight:900}
.card h2{font-size:18px;margin:0 0 8px;font-weight:900}
.lead{color:var(--sub);margin:0 0 16px;font-size:15px}
.btn{display:flex;align-items:center;justify-content:center;gap:10px;width:100%;min-height:54px;border:0;border-radius:12px;font:700 17px/1.3 "Noto Sans JP",sans-serif;cursor:pointer;text-decoration:none;padding:10px 16px}
.btn.primary{background:linear-gradient(120deg,#0b72c4,#1f97d8);color:#fff;box-shadow:0 3px 0 #08589a}
.btn.primary:active{transform:translateY(2px);box-shadow:0 1px 0 #08589a}
.btn.ghost{background:var(--panel);color:var(--blue);border:2px solid #bcd9ee}
.btn.danger{background:#fff0ee;color:#b3261e;border:2px solid #f3c3bd}
.btn.small{width:auto;min-height:40px;font-size:14px;padding:6px 14px;border-radius:10px;display:inline-flex;white-space:nowrap}
.btn[disabled]{opacity:.55;cursor:default}
.btn+.btn{margin-top:12px}
.face{width:30px;height:30px;flex:none}
label{display:block;font-weight:700;font-size:14px;margin:14px 0 6px}
input[type=password],input[type=text]{width:100%;min-height:50px;border:2px solid #c6dced;border-radius:10px;padding:10px 12px;font:17px "Noto Sans JP",sans-serif;color:var(--ink);background:#fff}
input:focus{outline:3px solid var(--yellow);outline-offset:1px;border-color:var(--blue)}
.btn:focus-visible,a:focus-visible{outline:3px solid var(--yellow);outline-offset:2px}
.msg{border-radius:10px;padding:10px 12px;margin:12px 0 0;font-size:14.5px;display:none}
.msg.show{display:block}
.msg.err{background:#fff0ee;color:#a3271d}
.msg.ok{background:#e8f7ef;color:#0a6b3a}
.msg.info{background:var(--panel);color:var(--ink)}
.sep{display:flex;align-items:center;gap:10px;color:var(--sub);font-size:13px;margin:18px 0}
.sep::before,.sep::after{content:"";flex:1;height:1px;background:var(--rule)}
.note{background:var(--panel);border-left:4px solid var(--blue);padding:10px 12px;border-radius:0 10px 10px 0;font-size:14px;color:var(--ink);margin:14px 0 0}
.steps{display:flex;gap:6px;margin:0 0 14px}
.steps i{flex:1;height:6px;border-radius:3px;background:#d6e8f4}
.steps i.on{background:var(--sky)}
.codes{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:12px 0;font:700 17px/1.4 ui-monospace,Menlo,monospace;letter-spacing:.04em}
.codes span{background:var(--panel);border:1px dashed #9cc7e4;border-radius:8px;padding:8px;text-align:center}
.qr{display:block;width:200px;height:200px;margin:10px auto;background:#fff;border-radius:8px}
.secret{font:700 15px ui-monospace,Menlo,monospace;word-break:break-all;background:var(--panel);padding:8px 10px;border-radius:8px}
footer{color:var(--sub);font-size:12.5px;text-align:center;padding:8px 0 30px}
footer a{color:var(--blue)}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{text-align:left;padding:8px 6px;border-bottom:1px solid var(--rule);vertical-align:top}
th{color:var(--sub);font-weight:700;font-size:12.5px}
.tag{display:inline-block;font-size:12px;font-weight:700;border-radius:6px;padding:1px 7px}
.tag.o{background:#fff4cc;color:#7a5a00}.tag.u{background:#e3f2fc;color:#0b5f9e}.tag.x{background:#f1f3f5;color:#6b7a89}
.tag.ng{background:#fff0ee;color:#b3261e}.tag.ok{background:#e8f7ef;color:#0a6b3a}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.kpi{background:var(--panel);border-radius:12px;padding:10px 12px}
.kpi b{display:block;font-size:22px;font-family:"Zen Kaku Gothic New",sans-serif}
.kpi span{font-size:12.5px;color:var(--sub)}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.state-on{color:#b3261e;font-weight:900}.state-off{color:var(--ok);font-weight:900}
[hidden]{display:none!important}
@media(max-width:520px){.kpis{grid-template-columns:1fr 1fr 1fr}.hide-s{display:none}}
`;

export const FACE_SVG = `<svg class="face" viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" aria-hidden="true"><path d="M3 10V6a3 3 0 0 1 3-3h4M22 3h4a3 3 0 0 1 3 3v4M29 22v4a3 3 0 0 1-3 3h-4M10 29H6a3 3 0 0 1-3-3v-4"/><path d="M11 12v2M21 12v2M16 12v6h-2M12 22c2.4 2 5.6 2 8 0"/></svg>`;

// ブラウザ側の共通部品：WebAuthn の受け渡し（JSON ⇔ ブラウザの形）と、サーバーとのやりとり
const CLIENT = `
const $=s=>document.querySelector(s);
const b2u=b=>{const a=new Uint8Array(b);let s="";for(const x of a)s+=String.fromCharCode(x);return btoa(s).replace(/\\+/g,"-").replace(/\\//g,"_").replace(/=+$/,"")};
const u2b=s=>{s=s.replace(/-/g,"+").replace(/_/g,"/");const t=atob(s+"===".slice((s.length+3)%4));const a=new Uint8Array(t.length);for(let i=0;i<t.length;i++)a[i]=t.charCodeAt(i);return a.buffer};
function toCreate(o){return{...o,challenge:u2b(o.challenge),user:{...o.user,id:u2b(o.user.id)},excludeCredentials:(o.excludeCredentials||[]).map(c=>({...c,id:u2b(c.id)}))}}
function toGet(o){return{...o,challenge:u2b(o.challenge),allowCredentials:(o.allowCredentials||[]).map(c=>({...c,id:u2b(c.id)}))}}
function credJSON(c){const r=c.response;const o={id:c.id,rawId:b2u(c.rawId),type:c.type,clientExtensionResults:c.getClientExtensionResults?c.getClientExtensionResults():{},authenticatorAttachment:c.authenticatorAttachment||undefined,response:{clientDataJSON:b2u(r.clientDataJSON)}};
 if(r.attestationObject){o.response.attestationObject=b2u(r.attestationObject);o.response.transports=r.getTransports?r.getTransports():[]}
 else{o.response.authenticatorData=b2u(r.authenticatorData);o.response.signature=b2u(r.signature);o.response.userHandle=r.userHandle?b2u(r.userHandle):undefined}
 return o}
async function post(path,body){const r=await fetch(path,{method:"POST",headers:{"content-type":"application/json"},credentials:"same-origin",body:JSON.stringify(body||{})});let j={};try{j=await r.json()}catch(e){}if(!r.ok&&!j.error)j.error="通信がうまくいきませんでした。電波の良いところでもう一度お試しください。";j._status=r.status;return j}
function say(el,text,kind){el.textContent=text;el.className="msg show "+(kind||"err")}
function hush(el){el.className="msg"}
function wnErr(e){const n=e&&e.name;if(n==="NotAllowedError")return "Face ID が取り消されたか、時間切れになりました。もう一度押してください。";if(n==="InvalidStateError")return "この端末はもう登録されています。「Face IDで開く」をお使いください。";if(n==="SecurityError")return "このアドレスでは Face ID を使えません。";return "Face ID を使えませんでした（"+(n||"不明")+"）。";}
const canWebAuthn=!!(window.PublicKeyCredential&&navigator.credentials);
`;

function shell({ title, sub = "", body, nonce, script = "", wide = false }) {
  return `<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="robots" content="noindex,nofollow">
<meta name="theme-color" content="#0b72c4">
<link rel="icon" type="image/png" href="/favicon.png">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<link rel="manifest" href="/manifest.webmanifest">
<meta name="apple-mobile-web-app-title" content="競艇予想">
<title>${esc(title)}｜競艇3連単予想</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Zen+Kaku+Gothic+New:wght@700;900&family=Noto+Sans+JP:wght@400;700&display=swap" rel="stylesheet">
<style>${CSS}</style></head>
<body class="${wide ? "wide" : ""}">
<header class="bar"><div class="wrap"><div class="brand">競艇3連単予想</div>${sub ? `<small>${esc(sub)}</small>` : ""}</div></header>
<main><div class="wrap">${body}</div></main>
<footer><a href="/terms.html">利用規約・プライバシー</a></footer>
<script nonce="${nonce}">${CLIENT}${script}</script>
</body></html>`;
}

export function pageCSP(nonce) {
  return `default-src 'none'; script-src 'nonce-${nonce}'; style-src 'unsafe-inline' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'`;
}

// ---------- 鍵のかかったページを開いたとき ----------
export function loginPage(nonce, { ready, lockdown }) {
  const body = `
<section class="card" id="v-face">
  <h1>Face IDで開く</h1>
  <p class="lead">この端末を登録済みなら、ボタンを押して Face ID（PCは指紋や Windows Hello）で開きます。</p>
  <button class="btn primary" id="go">${FACE_SVG}Face IDで開く</button>
  <div class="msg" id="m1" role="status"></div>
  <div class="sep">はじめての端末</div>
  <button class="btn ghost" id="to-first">この端末で初めて開く</button>
</section>
<section class="card" id="v-first" hidden>
  <div class="steps"><i class="on"></i><i></i></div>
  <h1>この端末を登録する</h1>
  <p class="lead">教えてもらったパスワードを入れてください。次の画面でこの端末の Face ID を登録します。登録は1年間有効です。</p>
  <label for="pw">パスワード</label>
  <input type="password" id="pw" autocomplete="current-password" enterkeyhint="next">
  <label for="nm">この端末の名前（なくても大丈夫）</label>
  <input type="text" id="nm" maxlength="30" placeholder="例：ひなっちのiPhone" autocomplete="off">
  <button class="btn primary" id="pw-go" style="margin-top:18px">次へ</button>
  <div class="msg" id="m2" role="status"></div>
  <button class="btn ghost" id="back1" style="margin-top:12px">もどる</button>
</section>
<section class="card" id="v-reg" hidden>
  <div class="steps"><i class="on"></i><i class="on"></i></div>
  <h1>Face IDを登録</h1>
  <p class="lead">ボタンを押すと Face ID の確認が出ます。顔のデータは端末から外に出ません。</p>
  <button class="btn primary" id="reg-go">${FACE_SVG}Face IDを登録して開く</button>
  <div class="msg" id="m3" role="status"></div>
</section>
${!ready ? `<div class="note">ただいま準備中です。持ち主の準備が終わると開けるようになります。</div>` : ""}
${lockdown ? `<div class="note">ただいま一時的に止めています。しばらくしてからお試しください。</div>` : ""}
<div class="note" id="nowa" hidden>このブラウザは Face ID（パスキー）に対応していません。iPhone は Safari、PC は Chrome か Edge の新しい版でお試しください。</div>`;
  const script = `
if(!canWebAuthn){$("#nowa").hidden=false;$("#go").disabled=true;$("#to-first").disabled=true}
const show=id=>{for(const v of ["#v-face","#v-first","#v-reg"])$(v).hidden=(v!==id)};
let loginOpt=null,regOpt=null;
async function prep(){const j=await post("/_auth/login/options");if(j.options)loginOpt=j}
prep();
$("#to-first").onclick=()=>{show("#v-first");$("#pw").focus()};
$("#back1").onclick=()=>show("#v-face");
$("#go").onclick=async()=>{const m=$("#m1");hush(m);
 if(!loginOpt)await prep();if(!loginOpt){say(m,"準備ができていません。少し待ってからもう一度押してください。");return}
 const o=loginOpt;loginOpt=null;
 try{const c=await navigator.credentials.get({publicKey:toGet(o.options)});
  say(m,"確かめています…","info");const j=await post("/_auth/login",{cid:o.cid,response:credJSON(c)});
  if(j.ok){say(m,"開きます","ok");location.reload();return}
  say(m,j.error||"開けませんでした。");}
 catch(e){say(m,wnErr(e))}
 prep();};
$("#pw-go").onclick=async()=>{const m=$("#m2");hush(m);const pw=$("#pw").value;if(!pw){say(m,"パスワードを入れてください。");return}
 $("#pw-go").disabled=true;const j=await post("/_auth/password",{pw,name:$("#nm").value});$("#pw-go").disabled=false;
 if(j.options){regOpt=j;$("#pw").value="";show("#v-reg");return}
 say(m,j.error||"うまくいきませんでした。")};
$("#pw").addEventListener("keydown",e=>{if(e.key==="Enter")$("#pw-go").click()});
$("#reg-go").onclick=async()=>{const m=$("#m3");hush(m);if(!regOpt){show("#v-first");return}
 const o=regOpt;
 try{const c=await navigator.credentials.create({publicKey:toCreate(o.options)});
  say(m,"登録しています…","info");const j=await post("/_auth/register",{cid:o.cid,response:credJSON(c)});
  if(j.ok){regOpt=null;say(m,"登録できました。開きます","ok");setTimeout(()=>location.reload(),600);return}
  say(m,j.error||"登録できませんでした。最初からやり直してください。");regOpt=null;setTimeout(()=>show("#v-first"),1500)}
 catch(e){say(m,wnErr(e))}};
`;
  return shell({ title: "鍵", sub: "Face IDで開くサイトです", body, nonce, script });
}

// ---------- 持ち主の準備（最初の1回だけ） ----------
export function setupPage(nonce, mode) {
  const rec = mode === "recover";
  const body = `
<section class="card" id="s1">
  <div class="steps"><i class="on"></i><i></i><i></i><i></i>${rec ? "" : "<i></i>"}</div>
  <h1>${rec ? "予備コードで持ち主の鍵を作り直す" : "持ち主の準備"}</h1>
  <p class="lead">${rec
    ? "スマホをなくしたときに使います。紙に控えた予備コードを1つ入れてください。前の持ち主の鍵と認証アプリの設定は使えなくなります。"
    : "最初の1回だけの準備です。GitHub に入れた「準備用コード」を入れてください。"}</p>
  <label for="code">${rec ? "予備コード" : "準備用コード"}</label>
  <input type="${rec ? "text" : "password"}" id="code" autocomplete="off" autocapitalize="characters">
  <button class="btn primary" id="c-go" style="margin-top:18px">次へ</button>
  <div class="msg" id="m1" role="status"></div>
</section>
<section class="card" id="s2" hidden>
  <div class="steps"><i class="on"></i><i class="on"></i><i></i><i></i>${rec ? "" : "<i></i>"}</div>
  <h1>持ち主の Face ID を登録</h1>
  <p class="lead">管理ページに入るための、ひなっち専用の鍵です。この端末の Face ID で登録します。</p>
  <button class="btn primary" id="p-go">${FACE_SVG}Face IDを登録</button>
  <div class="msg" id="m2" role="status"></div>
</section>
<section class="card" id="s3" hidden>
  <div class="steps"><i class="on"></i><i class="on"></i><i class="on"></i><i></i>${rec ? "" : "<i></i>"}</div>
  <h1>認証アプリを登録</h1>
  <p class="lead">管理ページは Face ID に加えて、認証アプリの6桁コードも使います。iPhone ならリンクを押すと「パスワード」アプリに入ります。Google Authenticator などでは QR を読みます。</p>
  <a class="btn ghost" id="t-link" href="#">認証アプリに登録する</a>
  <img class="qr" id="t-qr" alt="認証アプリ用のQRコード">
  <p style="font-size:13px;color:var(--sub);margin:4px 0">手で入れるときの文字：</p>
  <div class="secret" id="t-sec"></div>
  <label for="t-code">アプリに出た6桁のコード</label>
  <input type="text" id="t-code" inputmode="numeric" autocomplete="one-time-code" maxlength="6">
  <button class="btn primary" id="t-go" style="margin-top:18px">確かめる</button>
  <div class="msg" id="m3" role="status"></div>
</section>
<section class="card" id="s4" hidden>
  <div class="steps"><i class="on"></i><i class="on"></i><i class="on"></i><i class="on"></i>${rec ? "" : "<i></i>"}</div>
  <h1>予備コード（いちばん大事）</h1>
  <p class="lead">スマホをなくしたときに、持ち主の鍵を作り直すためのコードです。<b>紙に書いて、家の安全な場所に</b>しまってください。スクショやメモアプリには残さないでください。1つにつき1回だけ使えます。この画面を閉じると二度と表示されません。</p>
  <div class="codes" id="codes"></div>
  <label style="display:flex;gap:10px;align-items:center;font-weight:700"><input type="checkbox" id="wrote" style="width:22px;height:22px"> 紙に書き写した</label>
  <button class="btn primary" id="r-go" style="margin-top:14px" disabled>次へ</button>
</section>
<section class="card" id="s5" hidden>
  <div class="steps"><i class="on"></i><i class="on"></i><i class="on"></i><i class="on"></i><i class="on"></i></div>
  <h1>サイトのパスワードを決める</h1>
  <p class="lead">ほかの人が初めて端末を登録するときに入れるパスワードです。10文字以上で、ほかで使っていないものにしてください。あとで管理ページから変えられます。</p>
  <label for="spw">サイトのパスワード</label>
  <input type="password" id="spw" autocomplete="new-password">
  <label for="spw2">もう一度</label>
  <input type="password" id="spw2" autocomplete="new-password">
  <button class="btn primary" id="w-go" style="margin-top:18px">決める</button>
  <div class="msg" id="m5" role="status"></div>
</section>
<section class="card" id="s6" hidden>
  <h1>準備できました</h1>
  <p class="lead">管理ページの場所はここです。ブックマークしておいてください。サイトを Face ID で開いたときも、ひなっちにだけ右上の3本線メニューの一番上に「管理ページ」が出ます。</p>
  <a class="btn primary" id="admin-link" href="#">管理ページを開く</a>
</section>`;
  const base = rec ? "/_auth/recover" : "/_auth/setup";
  const script = `
const show=id=>{for(const v of ["#s1","#s2","#s3","#s4","#s5","#s6"])$(v).hidden=(v!==id)};
let regOpt=null,sid=null,rec=${rec ? "true" : "false"};
$("#c-go").onclick=async()=>{const m=$("#m1");hush(m);$("#c-go").disabled=true;
 const j=await post("${base}/code",{code:$("#code").value});$("#c-go").disabled=false;
 if(j.options){regOpt=j;$("#code").value="";show("#s2");return}say(m,j.error||"違います。")};
$("#p-go").onclick=async()=>{const m=$("#m2");hush(m);
 try{const c=await navigator.credentials.create({publicKey:toCreate(regOpt.options)});
  const j=await post("${base}/passkey",{cid:regOpt.cid,response:credJSON(c)});
  if(!j.sid){say(m,j.error||"登録できませんでした。最初からやり直してください。");return}
  sid=j.sid;$("#t-link").href=j.uri;$("#t-qr").src=j.qr;$("#t-sec").textContent=j.secret.replace(/(.{4})/g,"$1 ").trim();show("#s3")}
 catch(e){say(m,wnErr(e))}};
$("#t-go").onclick=async()=>{const m=$("#m3");hush(m);
 const j=await post("/_auth/owner/totp",{sid,code:$("#t-code").value});
 if(!j.codes){say(m,j.error||"コードが違います。");return}
 $("#codes").innerHTML="";for(const c of j.codes){const s=document.createElement("span");s.textContent=c;$("#codes").appendChild(s)}
 show("#s4")};
$("#wrote").onchange=()=>{$("#r-go").disabled=!$("#wrote").checked};
$("#r-go").onclick=async()=>{if(rec){const j=await post("/_auth/owner/finish",{sid});if(j.admin){$("#admin-link").href=j.admin;show("#s6")}return}show("#s5")};
$("#w-go").onclick=async()=>{const m=$("#m5");hush(m);const a=$("#spw").value,b=$("#spw2").value;
 if(a!==b){say(m,"2つが同じではありません。");return}
 const j=await post("/_auth/owner/finish",{sid,pw:a});
 if(j.admin){$("#admin-link").href=j.admin;show("#s6");return}say(m,j.error||"うまくいきませんでした。")};
`;
  return shell({ title: rec ? "持ち主の鍵の作り直し" : "持ち主の準備", sub: "持ち主だけが使う画面です", body, nonce, script });
}

// ---------- 管理ページ ----------
export function adminPage(nonce, base) {
  const body = `
<section class="card" id="v-login">
  <h1>管理ページ</h1>
  <p class="lead">持ち主の Face ID と、認証アプリの6桁コードの両方で入ります。</p>
  <label for="totp">認証アプリの6桁コード</label>
  <input type="text" id="totp" inputmode="numeric" autocomplete="one-time-code" maxlength="6">
  <button class="btn primary" id="l-go" style="margin-top:18px">${FACE_SVG}Face IDで入る</button>
  <div class="msg" id="m0" role="status"></div>
  <p style="font-size:13px;color:var(--sub);margin:16px 0 0">スマホをなくしたときは <a href="/_auth/recover">予備コードで作り直す</a></p>
</section>
<div id="v-main" hidden>
<section class="card">
  <div class="row" style="justify-content:space-between"><h1 style="margin:0">管理ページ</h1><button class="btn ghost small" id="out">管理を終える</button></div>
  <p class="lead" style="margin:4px 0 12px">変更するときは毎回 Face ID で確かめます。10分たつと入り直しです。</p>
  <div class="kpis">
    <div class="kpi"><b id="k-dev">-</b><span>登録中の端末</span></div>
    <div class="kpi"><b id="k-ok">-</b><span>24時間の入室</span></div>
    <div class="kpi"><b id="k-ng">-</b><span>24時間の失敗</span></div>
  </div>
</section>
<section class="card">
  <h2>すぐ止める</h2>
  <p class="lead" id="ld-text"></p>
  <button class="btn danger" id="ld-btn"></button>
  <button class="btn ghost" id="kick">全員をいったんログアウト（登録はそのまま）</button>
  <div class="msg" id="m-ld" role="status"></div>
</section>
<section class="card">
  <h2>登録している端末</h2>
  <p class="lead">知らない端末があれば「外す」を押してください。その端末はすぐ入れなくなります。</p>
  <div style="overflow-x:auto"><table><thead><tr><th>名前</th><th>登録日</th><th class="hide-s">最後に開いた</th><th>期限</th><th></th></tr></thead><tbody id="devs"></tbody></table></div>
  <button class="btn ghost" id="add-owner" style="margin-top:14px">この端末を持ち主の鍵として追加</button>
  <div class="msg" id="m-dev" role="status"></div>
</section>
<section class="card">
  <h2>サイトのパスワード</h2>
  <p class="lead">変えても、もう登録済みの端末はそのまま使えます。新しく登録する人だけ新しいパスワードが要ります。</p>
  <label for="np">新しいパスワード（10文字以上）</label>
  <input type="password" id="np" autocomplete="new-password">
  <button class="btn primary" id="np-go" style="margin-top:14px">変える</button>
  <div class="msg" id="m-pw" role="status"></div>
</section>
<section class="card">
  <h2>予備コード</h2>
  <p class="lead">残り <b id="rc-left">-</b> 個。作り直すと、前のコードはすべて使えなくなります。</p>
  <button class="btn ghost" id="rc-go">予備コードを作り直す</button>
  <div class="codes" id="rc-codes" hidden></div>
  <div class="msg" id="m-rc" role="status"></div>
</section>
<section class="card">
  <h2>もしものとき</h2>
  <p class="lead">サイトが書き換えられた、おかしいと思ったら、まず上の「すぐ止める」。そのあと GitHub の画面で、バックアップの日付を選んで元に戻せます（GitHub の2段階認証で入ります）。</p>
  <a class="btn ghost" href="https://github.com/Hinata0721/-/actions/workflows/restore.yml" rel="noopener" target="_blank">バックアップから戻す（GitHub）</a>
  <a class="btn ghost" href="https://github.com/Hinata0721/-/releases" rel="noopener" target="_blank">バックアップの一覧（GitHub）</a>
</section>
<section class="card">
  <h2>記録（新しい順・90日分）</h2>
  <div style="overflow-x:auto"><table><thead><tr><th>日時</th><th>できごと</th><th class="hide-s">端末・場所</th></tr></thead><tbody id="logs"></tbody></table></div>
</section>
</div>`;
  const script = `
const B=${JSON.stringify(base)};
const fmt=t=>{if(!t)return "—";const d=new Date(t);return d.toLocaleString("ja-JP",{timeZone:"Asia/Tokyo",month:"numeric",day:"numeric",hour:"2-digit",minute:"2-digit"})};
const fmtD=t=>t?new Date(t).toLocaleDateString("ja-JP",{timeZone:"Asia/Tokyo",year:"numeric",month:"numeric",day:"numeric"}):"—";
const show=main=>{$("#v-login").hidden=main;$("#v-main").hidden=!main};
const td=(t,cls)=>{const e=document.createElement("td");if(cls)e.className=cls;if(t instanceof Node)e.appendChild(t);else e.textContent=t;return e};
const tag=(t,c)=>{const s=document.createElement("span");s.className="tag "+c;s.textContent=t;return s};
async function load(){const j=await post(B+"/data");if(j._status===401){show(false);return}show(true);
 $("#k-dev").textContent=j.devices.filter(d=>!d.revoked).length;$("#k-ok").textContent=j.stats.ok24;$("#k-ng").textContent=j.stats.ng24;
 $("#ld-text").innerHTML=j.state.lockdown?'<span class="state-on">止めています。</span>持ち主以外はだれも開けません。':'<span class="state-off">ふだん通り</span>開いています。押すと、持ち主以外の全員がすぐ開けなくなります。';
 $("#ld-btn").textContent=j.state.lockdown?"止めるのをやめて、ふだん通りに戻す":"すぐ止める（持ち主以外を締め出す）";
 $("#ld-btn").dataset.on=j.state.lockdown?"0":"1";
 $("#rc-left").textContent=j.state.codesLeft;
 const tb=$("#devs");tb.innerHTML="";
 for(const d of j.devices){const tr=document.createElement("tr");
  const nm=document.createElement("div");nm.textContent=d.name+(d.me?"（今の端末）":"");
  nm.prepend(tag(d.role==="o"?"持ち主":"利用者",d.revoked?"x":d.role)," ");
  tr.append(td(nm),td(fmtD(d.created)),td(fmt(d.lastSeen),"hide-s"),td(d.revoked?"外した":d.role==="o"?"なし":fmtD(d.expires)));
  const c=document.createElement("td");
  if(!d.revoked&&!(d.role==="o"&&j.devices.filter(x=>x.role==="o"&&!x.revoked).length<2)){const b=document.createElement("button");b.className="btn danger small";b.textContent="外す";b.onclick=()=>act("revoke",{id:d.id},$("#m-dev"),"外しました。");c.append(b)}
  tr.append(c);tb.append(tr)}
 const lb=$("#logs");lb.innerHTML="";
 for(const l of j.logs){const tr=document.createElement("tr");const w=document.createElement("div");w.append(tag(l.ok?"成功":"失敗",l.ok?"ok":"ng")," ",l.text);
  tr.append(td(fmt(l.ts)),td(w),td((l.dev||"")+(l.where?" / "+l.where:""),"hide-s"));lb.append(tr)}}
async function act(action,params,m,okText){hush(m);
 const o=await post(B+"/act/options",{action,params});if(!o.options){if(o._status===401)show(false);say(m,o.error||"できませんでした。");return null}
 try{const c=await navigator.credentials.get({publicKey:toGet(o.options)});
  let extra={};
  if(action==="addowner"){const ro=o.reg;const rc=await navigator.credentials.create({publicKey:toCreate(ro.options)});extra={reg:{cid:ro.cid,response:credJSON(rc)}}}
  const j=await post(B+"/act",{cid:o.cid,response:credJSON(c),action,params,...extra});
  if(j.ok){say(m,okText,"ok");load();return j}say(m,j.error||"できませんでした。")}
 catch(e){say(m,wnErr(e))}return null}
$("#l-go").onclick=async()=>{const m=$("#m0");hush(m);const code=$("#totp").value.trim();if(code.length!==6){say(m,"認証アプリの6桁を先に入れてください。");return}
 const o=await post(B+"/login/options");if(!o.options){say(m,o.error||"入れません。");return}
 try{const c=await navigator.credentials.get({publicKey:toGet(o.options)});
  const j=await post(B+"/login",{cid:o.cid,response:credJSON(c),totp:code});
  if(j.ok){$("#totp").value="";load();return}say(m,j.error||"入れませんでした。")}
 catch(e){say(m,wnErr(e))}};
$("#out").onclick=async()=>{await post(B+"/logout");show(false)};
$("#ld-btn").onclick=()=>act("lockdown",{on:$("#ld-btn").dataset.on==="1"},$("#m-ld"),"切り替えました。");
$("#kick").onclick=()=>act("kick",{},$("#m-ld"),"全員をログアウトしました。");
$("#np-go").onclick=async()=>{const pw=$("#np").value;const r=await act("sitepw",{pw},$("#m-pw"),"パスワードを変えました。");if(r)$("#np").value=""};
$("#rc-go").onclick=async()=>{const r=await act("codes",{},$("#m-rc"),"作り直しました。紙に書き写してください（この画面を閉じると二度と出ません）。");
 if(r&&r.codes){const b=$("#rc-codes");b.innerHTML="";for(const c of r.codes){const s=document.createElement("span");s.textContent=c;b.append(s)}b.hidden=false}};
$("#add-owner").onclick=()=>act("addowner",{},$("#m-dev"),"この端末を持ち主の鍵に追加しました。");
load();setInterval(()=>{if(!$("#v-main").hidden)load()},60000);
`;
  return shell({ title: "管理", sub: "持ち主だけの管理ページ", body, nonce, script, wide: true });
}

export function notFoundPage() {
  return `<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex"><title>見つかりません</title><style>body{margin:0;background:#eef8fd;color:#132a44;font:16px/1.7 system-ui,sans-serif;display:grid;place-items:center;min-height:100vh}div{background:#fff;border-radius:16px;padding:24px 28px;box-shadow:0 2px 10px #0b72c41f}a{color:#0b72c4}</style></head><body><div>ページが見つかりません。<br><a href="/">トップへ</a></div></body></html>`;
}
