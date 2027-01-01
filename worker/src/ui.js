// 画面（ログイン・初回の申請・持ち主の準備・予備コードでの復旧・管理ページ・通知の設定）。色は案R「明るい水色」、黒い面は使わない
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
.ck{display:flex;gap:12px;align-items:flex-start;background:var(--panel);border-radius:12px;padding:12px;margin:10px 0 0;font-weight:400;cursor:pointer}
.ck input{width:24px;height:24px;flex:none;margin-top:2px;accent-color:var(--blue)}
.ck b{display:block;font-size:15.5px}.ck small{display:block;color:var(--sub);font-size:13px;line-height:1.5}
@media(max-width:520px){.kpis{grid-template-columns:1fr 1fr 1fr}.hide-s{display:none}}

/* ===== 2027-01 デザイン刷新：色と字をトップとそろえる（上の決まりを上書き） ===== */
:root{color-scheme:only light;--page:#f0effa;--bg:#fff;--card:#fff;--ink:#1d1650;--ink2:#403a70;--sub:#4c4678;--rule:#dcd9f0;--line:#e8e6f6;--line2:#d8d4f0;--line3:#b6afe0;--tint:#eeecfc;--panel:#f5f4fd;--blue:#3b22d8;--band:#3b22d8;--blue2:#6a52ff;--blue3:#a99bff;--h:#3b22d8;--o:#6a52ff;--a:#e5337f;--a2:#ff9cc4;--otx:#5a41ee;--atx:#c51f68;--ht:#3b22d8;--ot:#e3deff;--at:#ffe0ed;--red:#c8234f;--ok:#0a8455;--grey:#635d8c;--yellow:#d8ff3e;--plus:#0a8455;--minus:#d22a62;--cd:#d8ff3e;--cdink:#1d1650;--bar:#3b22d8;--barink:#fff;--tab:#ffffff24;--tabink:#fff;--tabon:#d8ff3e;--tabonink:#1d1650;--pay:#d8ff3e;--payink:#1d1650;--payhi:#1d1650;--paylo:#8f1744;--pill:#ffffff26;--bb:#3b22d8;--bbi:#fff;--pbi:#26223f;--pillink:#fff;--pillpl:#d8ff3e;--pillmi:#ffc4da;--tsep:2px solid #fff;--nav:#3b22d8;--navline:#3b22d8;--navink:#e0dbff;--navon:#d8ff3e;--r:4px;--rs:3px;--sh:0 1px 0 #d2cdef;--bd:0;--fh:"Zen Kaku Gothic New","Noto Sans JP",sans-serif;--fn:"Barlow Condensed","Zen Kaku Gothic New","Noto Sans JP",sans-serif}
body{background:var(--page)}h1,h2,h3,.brand{font-family:var(--fh)}
.bar{background:var(--bar);color:var(--barink);-webkit-mask:none;mask:none;padding:14px 0}
.bar .wrap{display:grid;grid-template-columns:auto 1fr;column-gap:11px;align-items:center}.bar .mk{grid-row:1/3;width:42px;height:42px;border-radius:10px;display:block}.bar small{margin-top:0;opacity:1}.bar .brand:nth-last-child(1){grid-row:1/3}
.card{background:var(--card);border-radius:var(--r);box-shadow:var(--sh);border:var(--bd)}
.btn{border-radius:var(--rs)}.btn.primary{background:var(--blue);box-shadow:none}.btn.primary:active{box-shadow:none;transform:none;opacity:.85}.btn.ghost{background:var(--card);border:1.5px solid var(--blue)}
input[type=password],input[type=text]{border-color:var(--line3);border-radius:var(--rs)}input:focus{outline-color:var(--blue3)}
.btn:focus-visible,a:focus-visible{outline-color:var(--blue3)}
.steps i{background:var(--line3)}.steps i.on{background:var(--blue)}.note,.ck,.kpi,.codes span,.secret{border-radius:var(--rs)}.codes span{border-color:var(--line3)}
.kpi b{font-family:var(--fn)}.tag.u{background:var(--tint);color:var(--blue)}
.bar{background:repeating-linear-gradient(163deg,#0b86c2 0 15px,#1b97d2 15px 17px,#0b86c2 17px 39px,#0a7cb6 39px 42px);position:relative;padding-bottom:21px}.bar:after{content:"";position:absolute;left:0;right:0;bottom:0;height:7px;background:linear-gradient(90deg,#fff 0 16.6%,#26223f 0 33.3%,#e60012 0 50%,#0068b7 0 66.6%,#ffe100 0 83.3%,#00a040 0)}.brand,.card h1{font-style:italic}.bar .brand{background:#3b22d8;color:#fff;padding:7px 26px 7px 12px;clip-path:polygon(0 0,100% 0,calc(100% - 11px) 100%,0 100%);justify-self:start}.bar small{background:#fff;color:#1d1650!important;padding:2px 18px 2px 12px;clip-path:polygon(0 0,100% 0,calc(100% - 7px) 100%,0 100%);justify-self:start}
/* メニューと同じ形（2027-01-02）：見出しは斜めの帯、押す所は大きく */
.card{border-radius:4px;padding:0 16px 18px;overflow:hidden;box-shadow:none;border:0}
.card>h1:first-child,.card>h2:first-child,.card>.steps:first-child+h1{display:flex;align-items:center;min-height:50px;margin:0 -16px 14px;padding:6px 16px;background:#1d1650;color:#fff;font-size:21px;line-height:1.35}.card>h2:first-child{font-size:18px;min-height:46px}
.card>.steps:first-child{margin:0 -16px;gap:0}.card>.steps:first-child i{height:8px;border-radius:0}.card>:first-child:not(h1,h2,.steps){margin-top:16px}
.lead{color:#403a70;line-height:1.7}.btn{min-height:56px;font-size:17px;font-weight:900}.btn.small{min-height:44px;font-weight:700}.btn.ghost{color:#3b22d8}
.ck{align-items:center;min-height:60px;background:#f0effa;border-radius:4px;padding:12px 14px}.ck:has(input:checked){background:#d8ff3e}.ck input{width:26px;height:26px;margin:0;accent-color:#3b22d8}.ck b{font-size:16px;line-height:1.5}.ck small{color:#403a70;font-size:13.5px}
.note{border-left:0;background:#f0effa;padding:12px 14px;font-size:14.5px}.kpi{background:#1d1650;color:#fff}.kpi b{font:800 34px/1.1 "Barlow Condensed",sans-serif;color:#d8ff3e}.kpi span{color:#fff;font-size:13px}
.btn,.lead,.bar small,.ck b{text-wrap:balance}.btn{text-align:center}.bar small{font-size:12.5px}p>a[href="/"]{display:inline-flex;align-items:center;justify-content:center;min-height:50px;padding:0 24px;border-radius:4px;background:#1d1650;color:#fff!important;font-weight:900;text-decoration:none}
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
// 通知：ホーム画面のアプリとして開いているか（iPhone はこのときだけ通知を受け取れる）
const isApp=(window.matchMedia&&matchMedia("(display-mode: standalone)").matches)||navigator.standalone===true;
const isiOS=/iPhone|iPad|iPod/.test(navigator.userAgent)||(navigator.platform==="MacIntel"&&navigator.maxTouchPoints>1);
const canPush=("serviceWorker" in navigator)&&("PushManager" in window)&&("Notification" in window);
let swReg=null,pushKey=null;
// ボタンを押す前に準備しておく（iPhone は、ボタンを押したその流れで通知の許可を聞かないと断られるため）
async function pushPrep(){if(!canPush)return null;try{swReg=await navigator.serviceWorker.register("/sw.js",{scope:"/"});await navigator.serviceWorker.ready}catch(e){swReg=null}
 const st=await post("/_auth/push/state",{endpoint:await curEndpoint()});if(st.key)pushKey=st.key;return st}
async function curEndpoint(){try{const r=swReg||await navigator.serviceWorker.getRegistration("/");const s=r&&await r.pushManager.getSubscription();return s?s.endpoint:""}catch(e){return ""}}
async function pushOn(kinds){if(!swReg||!pushKey)return {error:"準備ができていません。ページを開き直してください。"};
 let sub;const opt={userVisibleOnly:true,applicationServerKey:new Uint8Array(u2b(pushKey))};
 try{sub=await swReg.pushManager.subscribe(opt)}
 catch(e0){try{const old=await swReg.pushManager.getSubscription();if(old&&Notification.permission==="granted"){await old.unsubscribe();sub=await swReg.pushManager.subscribe(opt)}else throw e0}
 catch(e){return {error:Notification.permission==="denied"?"通知が「許可しない」になっています。iPhone の「設定」→「通知」→「競艇予想」で許可してください。":"通知をオンにできませんでした（"+(e&&e.name||"不明")+"）。"}}}
 return post("/_auth/push/sub",{sub:sub.toJSON(),kinds})}
const NOAPP_HTML="通知は、ホーム画面に追加したアイコンから開いたときだけ使えます。Safari の共有ボタン（四角から矢印）→「ホーム画面に追加」を押し、「Webアプリとして開く」をオンのまま追加して、ホーム画面の「競艇予想」から開いてください。Safari で開くだけのときは届きません。";
`;

function shell({ title, sub = "", body, nonce, script = "", wide = false }) {
  return `<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="robots" content="noindex,nofollow">
<meta name="theme-color" content="#3b22d8">
<link rel="icon" type="image/png" href="/favicon.png">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<link rel="manifest" href="/manifest.webmanifest">
<meta name="apple-mobile-web-app-title" content="競艇予想">
<title>${esc(title)}｜競艇3連単予想</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:ital,wght@0,600;0,700;1,700;1,800&family=Zen+Kaku+Gothic+New:wght@500;700;900&family=Noto+Sans+JP:wght@400;500;700;900&display=swap" rel="stylesheet">
<style>${CSS}</style></head>
<body class="${wide ? "wide" : ""}">
<header class="bar"><div class="wrap"><img class="mk" src="/icon-192.png" alt="" width="42" height="42"><div class="brand">競艇3連単予想</div>${sub ? `<small>${esc(sub)}</small>` : ""}</div></header>
<main><div class="wrap">${body}</div></main>
<footer><a href="/terms.html">利用規約・プライバシー</a></footer>
<script nonce="${nonce}">${CLIENT}${script}</script>
</body></html>`;
}

export function pageCSP(nonce) {
  return `default-src 'none'; script-src 'nonce-${nonce}'; style-src 'unsafe-inline' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; worker-src 'self'; manifest-src 'self'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'`;
}

// ---------- 鍵のかかったページを開いたとき ----------
export function loginPage(nonce, { ready, lockdown }) {
  const body = `
<section class="card" id="v-face">
  <h1>Face IDで開く</h1>
  <p class="lead">使えるようになった端末なら、ボタンを押して Face ID（PCは指紋や Windows Hello）で開きます。</p>
  <div class="msg ok" id="m-ok" role="status"></div>
  <button class="btn primary" id="go">${FACE_SVG}Face IDで開く</button>
  <div class="msg" id="m1" role="status"></div>
  <div class="sep">はじめての端末</div>
  <button class="btn ghost" id="to-first">この端末で初めて開く（利用の申請）</button>
</section>
<section class="card" id="v-first" hidden>
  <div class="steps"><i class="on"></i><i></i></div>
  <h1>利用の申請</h1>
  <p class="note" id="invite-note" hidden>使い切りの招待リンクから開いています。Face IDで申請を完了し、持ち主の許可をお待ちください。</p>
  <p class="lead">このサイトは招待制です。名前かニックネームを入れて申請してください。ひなっちが許可すると使えるようになります。</p>
  <label for="nm">名前かニックネーム（20文字まで）</label>
  <input type="text" id="nm" maxlength="20" placeholder="例：たろう" autocomplete="nickname" enterkeyhint="next">
  <button class="btn primary" id="nm-go" style="margin-top:18px">次へ</button>
  <p style="font-size:13px;color:var(--sub);margin:12px 0 0">入れた名前は、許可するかどうかを決めるために持ち主（ひなっち）だけが見ます。くわしくは <a href="/terms.html#privacy" target="_blank" rel="noopener">プライバシーポリシー</a>。</p>
  <div class="msg" id="m2" role="status"></div>
  <div class="note" id="tip-app" hidden>許可のお知らせを通知で受け取りたいときは、先に Safari の共有ボタン →「ホーム画面に追加」で追加し、ホーム画面のアイコンから開いて申請すると簡単です。</div>
  <button class="btn ghost" id="back1" style="margin-top:12px">もどる</button>
</section>
<section class="card" id="v-reg" hidden>
  <div class="steps"><i class="on"></i><i class="on"></i></div>
  <h1>Face IDを登録して申請</h1>
  <p class="lead">ボタンを押すと Face ID の確認が出ます。許可されたら、この Face ID で開けるようになります。顔のデータは端末から外に出ません。</p>
  <button class="btn primary" id="reg-go">${FACE_SVG}Face IDを登録して申請する</button>
  <div class="msg" id="m3" role="status"></div>
</section>
<section class="card" id="v-sent" hidden>
  <h1>申請しました</h1>
  <p class="lead"><b id="who"></b> さんの申請を送りました。ひなっちが許可するまでお待ちください。許可されたら、このページを開き直して「Face IDで開く」を押すと使えます。</p>
  <div id="ps">
    <button class="btn primary" id="ps-go" hidden>許可されたら通知で受け取る</button>
    <div class="note" id="ps-noapp" hidden></div>
    <div class="note" id="ps-no" hidden>このブラウザは通知に対応していません。開き直して確かめてください。</div>
    <div class="msg" id="m4" role="status"></div>
  </div>
  <button class="btn ghost" id="sent-back" style="margin-top:12px">「Face IDで開く」にもどる</button>
</section>
${!ready ? `<div class="note">ただいま準備中です。持ち主の準備が終わると開けるようになります。</div>` : ""}
${lockdown ? `<div class="note">ただいま一時的に止めています。しばらくしてからお試しください。</div>` : ""}
<div class="note" id="nowa" hidden>このブラウザは Face ID（パスキー）に対応していません。iPhone は Safari、PC は Chrome か Edge の新しい版でお試しください。</div>`;
  const script = `
if(!canWebAuthn){$("#nowa").hidden=false;$("#go").disabled=true;$("#to-first").disabled=true}
const show=id=>{for(const v of ["#v-face","#v-first","#v-reg","#v-sent"])$(v).hidden=(v!==id)};
let loginOpt=null,regOpt=null;
const invitation=new URLSearchParams(location.hash.slice(1)).get("invite");
if(invitation!==null&&canWebAuthn){$("#invite-note").hidden=false;show("#v-first")}
async function prep(){const j=await post("/_auth/login/options");if(j.options)loginOpt=j}
prep();
async function sent(name){$("#who").textContent=name||"";show("#v-sent");
 for(const x of ["#ps-go","#ps-noapp","#ps-no"])$(x).hidden=true;
 if(!canPush&&!isiOS){$("#ps-no").hidden=false;return}
 if(!isApp||!canPush){$("#ps-noapp").textContent=NOAPP_HTML+" 追加したアイコンから開いたら「Face IDで開く」を押すと、この画面にもどって通知をオンにできます。";$("#ps-noapp").hidden=false;return}
 const st=await pushPrep();
 if(st&&st.on){say($("#m4"),"許可されたら、この端末に通知が届きます。","ok");return}
 $("#ps-go").hidden=false}
$("#ps-go").onclick=async()=>{const m=$("#m4");hush(m);$("#ps-go").disabled=true;const j=await pushOn(["approval"]);$("#ps-go").disabled=false;
 if(j.ok){$("#ps-go").hidden=true;say(m,"オンにしました。許可されたら、この端末に通知が届きます。","ok");return}say(m,j.error||"オンにできませんでした。")};
$("#sent-back").onclick=()=>show("#v-face");
(async()=>{const j=await post("/_auth/apply/status");
 if(j.state==="pending")sent(j.name);
 else if(j.state==="approved")say($("#m-ok"),"許可されました。「Face IDで開く」を押してください。","ok");
 else if(j.state==="denied")say($("#m1"),"この端末の申請は通りませんでした。");})();
if(isiOS&&!isApp)$("#tip-app").hidden=false;
$("#to-first").onclick=()=>{show("#v-first");$("#nm").focus()};
$("#back1").onclick=()=>show("#v-face");
$("#go").onclick=async()=>{const m=$("#m1");hush(m);
 if(!loginOpt)await prep();if(!loginOpt){say(m,"準備ができていません。少し待ってからもう一度押してください。");return}
 const o=loginOpt;loginOpt=null;
 try{const c=await navigator.credentials.get({publicKey:toGet(o.options)});
  say(m,"確かめています…","info");const j=await post("/_auth/login",{cid:o.cid,response:credJSON(c)});
  if(j.ok){say(m,"開きます","ok");location.reload();return}
  if(j.pending){hush(m);sent(j.name);prep();return}
  say(m,j.error||"開けませんでした。");}
 catch(e){say(m,wnErr(e))}
 prep();};
$("#nm-go").onclick=async()=>{const m=$("#m2");hush(m);const name=$("#nm").value.trim();if(!name){say(m,"名前かニックネームを入れてください。");return}
 $("#nm-go").disabled=true;const j=await post("/_auth/apply/options",invitation===null?{name}:{name,invite:invitation});$("#nm-go").disabled=false;
 if(j.options){regOpt=j;show("#v-reg");return}
 say(m,j.error||"うまくいきませんでした。")};
$("#nm").addEventListener("keydown",e=>{if(e.key==="Enter")$("#nm-go").click()});
$("#reg-go").onclick=async()=>{const m=$("#m3");hush(m);if(!regOpt){show("#v-first");return}
 const o=regOpt;
 try{const c=await navigator.credentials.create({publicKey:toCreate(o.options)});
  say(m,"申請しています…","info");const j=await post("/_auth/apply",{cid:o.cid,response:credJSON(c)});
  if(j.ok){regOpt=null;hush(m);if(invitation!==null)history.replaceState(null,"",location.pathname+location.search);sent(j.name);return}
  say(m,j.error||"申請できませんでした。最初からやり直してください。");regOpt=null;setTimeout(()=>show("#v-first"),1500)}
 catch(e){say(m,wnErr(e))}};
`;
  return shell({ title: "鍵", sub: "Face IDで開くサイトです", body, nonce, script });
}

// ---------- 持ち主の準備（最初の1回だけ） ----------
export function setupPage(nonce, mode) {
  const rec = mode === "recover";
  const body = `
<section class="card" id="s1">
  <div class="steps"><i class="on"></i><i></i><i></i><i></i></div>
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
  <div class="steps"><i class="on"></i><i class="on"></i><i></i><i></i></div>
  <h1>持ち主の Face ID を登録</h1>
  <p class="lead">管理ページに入るための、ひなっち専用の鍵です。この端末の Face ID で登録します。</p>
  <button class="btn primary" id="p-go">${FACE_SVG}Face IDを登録</button>
  <div class="msg" id="m2" role="status"></div>
</section>
<section class="card" id="s3" hidden>
  <div class="steps"><i class="on"></i><i class="on"></i><i class="on"></i><i></i></div>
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
  <div class="steps"><i class="on"></i><i class="on"></i><i class="on"></i><i class="on"></i></div>
  <h1>予備コード（いちばん大事）</h1>
  <p class="lead">スマホをなくしたときに、持ち主の鍵を作り直すためのコードです。<b>紙に書いて、家の安全な場所に</b>しまってください。スクショやメモアプリには残さないでください。1つにつき1回だけ使えます。この画面を閉じると二度と表示されません。</p>
  <div class="codes" id="codes"></div>
  <label style="display:flex;gap:10px;align-items:center;font-weight:700"><input type="checkbox" id="wrote" style="width:22px;height:22px"> 紙に書き写した</label>
  <button class="btn primary" id="r-go" style="margin-top:14px" disabled>次へ</button>
  <div class="msg" id="m4" role="status"></div>
</section>
<section class="card" id="s6" hidden>
  <h1>準備できました</h1>
  <p class="lead">管理ページの場所はここです。ブックマークしておいてください。サイトを Face ID で開いたときも、ひなっちにだけ右上の3本線メニューの一番上に「管理ページ」が出ます。ほかの人は「この端末で初めて開く」から申請し、管理ページで許可すると使えるようになります。</p>
  <a class="btn primary" id="admin-link" href="#">管理ページを開く</a>
</section>`;
  const base = rec ? "/_auth/recover" : "/_auth/setup";
  const script = `
const show=id=>{for(const v of ["#s1","#s2","#s3","#s4","#s6"])$(v).hidden=(v!==id)};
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
$("#r-go").onclick=async()=>{const j=await post("/_auth/owner/finish",{sid});if(j.admin){$("#admin-link").href=j.admin;show("#s6");return}say($("#m4"),j.error||"うまくいきませんでした。")};
`;
  return shell({ title: rec ? "持ち主の鍵の作り直し" : "持ち主の準備", sub: "持ち主だけが使う画面です", body, nonce, script });
}

// ---------- 管理ページ ----------
export function adminPage(nonce, base) {
  const body = `
<section class="card" id="v-login">
  <h1>管理ページ</h1>
  <p class="lead">持ち主の Face ID と、認証アプリの6桁コードの両方で入ります。利用の申請の許可・断るもここでします。</p>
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
<section class="card" id="reqs-card">
  <h2>利用の申請 <span class="tag ng" id="rq-n" hidden></span></h2>
  <p class="lead">「この端末で初めて開く」から申請した人です。知っている人なら「許可」、心当たりがなければ「断る」。許可した日から1年使えます。14日決めないと申請は取り消されます。</p>
  <div style="overflow-x:auto"><table><thead><tr><th>名前・ニックネーム</th><th>申請した日時</th><th class="hide-s">端末・場所</th><th></th></tr></thead><tbody id="rqs"></tbody></table></div>
  <p id="rq-none" style="color:var(--sub);font-size:14px;margin:8px 0 0" hidden>いま待っている申請はありません。</p>
  <div class="msg" id="m-rq" role="status"></div>
  <div class="sep">使い切りの招待</div>
  <p class="lead">有効期限は30分。相手が申請を完了すると無効になります。申請の許可は通常どおり必要です。</p>
  <button class="btn ghost" id="invite-go">招待リンクを発行</button>
  <div id="invite-result" hidden>
    <label for="invite-url">招待リンク（送る相手にだけ共有）</label>
    <input type="text" id="invite-url" readonly autocomplete="off" inputmode="none">
    <button class="btn ghost small" id="invite-copy" type="button">コピー</button>
  </div>
  <div class="msg" id="m-invite" role="status"></div>
  <p style="font-size:13.5px;color:var(--sub);margin:12px 0 0">申請が来たときにこのスマホへ通知するには <a href="/_auth/notify">通知の設定</a> で「新しい申請」をオンにしてください（ホーム画面のアイコンから開いたときだけ使えます）。</p>
</section>
<section class="card">
  <h2>すぐ止める</h2>
  <p class="lead" id="ld-text"></p>
  <button class="btn danger" id="ld-btn"></button>
  <button class="btn ghost" id="kick">全員をいったんログアウト（登録はそのまま）</button>
  <div class="msg" id="m-ld" role="status"></div>
</section>
<section class="card">
  <h2>使っている人・端末</h2>
  <p class="lead">使わせたくない人や知らない端末があれば「外す」を押してください。その端末はすぐ入れなくなり、通知も止まります。もう一度使うには申請し直しです。</p>
  <div style="overflow-x:auto"><table><thead><tr><th>名前</th><th>登録日</th><th class="hide-s">最後に開いた</th><th>期限</th><th></th></tr></thead><tbody id="devs"></tbody></table></div>
  <button class="btn ghost" id="add-owner" style="margin-top:14px">この端末を持ち主の鍵として追加</button>
  <div class="msg" id="m-dev" role="status"></div>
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
async function load(){const j=await post(B+"/data");if(j._status===401){hideInvite();show(false);return}show(true);
 $("#k-dev").textContent=j.devices.filter(d=>!d.revoked).length;$("#k-ok").textContent=j.stats.ok24;$("#k-ng").textContent=j.stats.ng24;
 $("#ld-text").innerHTML=j.state.lockdown?'<span class="state-on">止めています。</span>持ち主以外はだれも開けません。':'<span class="state-off">ふだん通り</span>開いています。押すと、持ち主以外の全員がすぐ開けなくなります。';
 $("#ld-btn").textContent=j.state.lockdown?"止めるのをやめて、ふだん通りに戻す":"すぐ止める（持ち主以外を締め出す）";
 $("#ld-btn").dataset.on=j.state.lockdown?"0":"1";
 $("#rc-left").textContent=j.state.codesLeft;
 const tb=$("#devs");tb.innerHTML="";
 for(const d of j.devices){const tr=document.createElement("tr");
  const nm=document.createElement("div");nm.textContent=d.name+(d.me?"（今の端末）":"");
  nm.prepend(tag(d.role==="o"?"持ち主":"利用者",d.revoked?"x":d.role)," ");if(d.push&&!d.revoked)nm.append(" ",tag("通知あり","ok"));
  tr.append(td(nm),td(fmtD(d.created)),td(fmt(d.lastSeen),"hide-s"),td(d.revoked?"外した":d.role==="o"?"なし":fmtD(d.expires)));
  const c=document.createElement("td");
  if(!d.revoked&&!(d.role==="o"&&j.devices.filter(x=>x.role==="o"&&!x.revoked).length<2)){const b=document.createElement("button");b.className="btn danger small";b.textContent="外す";b.onclick=()=>act("revoke",{id:d.id},$("#m-dev"),"外しました。");c.append(b)}
  tr.append(c);tb.append(tr)}
 const rb=$("#rqs");rb.innerHTML="";const pend=j.requests.filter(q=>q.status==="pending");
 $("#rq-n").hidden=!pend.length;$("#rq-n").textContent=pend.length+"件";$("#rq-none").hidden=!!pend.length;
 const ST={approved:["許可した","ok"],denied:["断った","x"],expired:["取り消し（14日）","x"]};
 for(const q of j.requests){const tr=document.createElement("tr");const nm=document.createElement("div");nm.textContent=q.name;
  if(q.status!=="pending")nm.prepend(tag(ST[q.status]?.[0]||q.status,ST[q.status]?.[1]||"x")," ");
  tr.append(td(nm),td(fmt(q.created)),td((q.dev||"")+(q.where?" / "+q.where:""),"hide-s"));
  const c=document.createElement("td");
  if(q.status==="pending"){const a=document.createElement("button");a.className="btn primary small";a.textContent="許可";a.onclick=()=>act("approve",{id:q.id},$("#m-rq"),q.name+" さんを許可しました。"+(q.push?"通知でお知らせしました。":"相手がページを開き直すと使えます。"));
   const d=document.createElement("button");d.className="btn danger small";d.textContent="断る";d.style.marginLeft="6px";d.onclick=()=>{if(confirm(q.name+" さんの申請を断りますか？"))act("deny",{id:q.id},$("#m-rq"),"断りました。")};
   c.append(a,d)}
  tr.append(c);rb.append(tr)}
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
function hideInvite(){
  $("#invite-url").value="";$("#invite-result").hidden=true;hush($("#m-invite"));
}
$("#invite-go").onclick=async()=>{
  const b=$("#invite-go");b.disabled=true;hideInvite();
  try{
    const r=await act("invite",{},$("#m-invite"),"発行しました。30分以内に申請してもらってください。");
    if(r&&r.inviteUrl){$("#invite-url").value=r.inviteUrl;$("#invite-result").hidden=false}
  }finally{b.disabled=false}
};
$("#invite-copy").onclick=async()=>{
  const f=$("#invite-url");if(!f.value)return;
  try{await navigator.clipboard.writeText(f.value);say($("#m-invite"),"コピーしました。","ok")}
  catch(e){f.focus();f.select();say($("#m-invite"),"選択したリンクをコピーしてください。","info")}
};
$("#out").onclick=async()=>{await post(B+"/logout");hideInvite();show(false)};
$("#ld-btn").onclick=()=>act("lockdown",{on:$("#ld-btn").dataset.on==="1"},$("#m-ld"),"切り替えました。");
$("#kick").onclick=()=>act("kick",{},$("#m-ld"),"全員をログアウトしました。");
$("#rc-go").onclick=async()=>{const r=await act("codes",{},$("#m-rc"),"作り直しました。紙に書き写してください（この画面を閉じると二度と出ません）。");
 if(r&&r.codes){const b=$("#rc-codes");b.innerHTML="";for(const c of r.codes){const s=document.createElement("span");s.textContent=c;b.append(s)}b.hidden=false}};
$("#add-owner").onclick=()=>act("addowner",{},$("#m-dev"),"この端末を持ち主の鍵に追加しました。");
load();setInterval(()=>{if(!$("#v-main").hidden)load()},60000);
`;
  return shell({ title: "管理", sub: "持ち主だけの管理ページ", body, nonce, script, wide: true });
}

// ---------- 利用規約への同意（許可されたあと最初に開いたとき・規約を改定したあと） ----------
export function agreePage(nonce) {
  const body = `
<section class="card">
  <h1>ようこそ</h1>
  <p class="lead">使い始める前に、利用規約とプライバシーポリシーを読んで、同意してください。</p>
  <a class="btn ghost" href="/terms.html" target="_blank" rel="noopener">利用規約・プライバシーポリシーを読む</a>
  <div class="note">このサイトの予想は過去のデータから計算したもので、的中や利益を保証しません。舟券を買うかどうか、いくら買うかはご自身で決めてください。20歳未満の方は舟券を購入できません。</div>
  <label class="ck"><input type="checkbox" id="c1"> <span><b>利用規約とプライバシーポリシーを読み、同意します</b></span></label>
  <label class="ck"><input type="checkbox" id="c2"> <span><b>20歳以上です</b></span></label>
  <button class="btn primary" id="go" style="margin-top:16px" disabled>同意して使い始める</button>
  <div class="msg" id="m" role="status"></div>
</section>`;
  const script = `
const upd=()=>{$("#go").disabled=!($("#c1").checked&&$("#c2").checked)};$("#c1").onchange=upd;$("#c2").onchange=upd;
$("#go").onclick=async()=>{const m=$("#m");hush(m);$("#go").disabled=true;const j=await post("/_auth/agree",{terms:$("#c1").checked,adult:$("#c2").checked});
 if(j.ok){say(m,"ありがとうございます。開きます","ok");if(j.first)location.replace("/?welcome=1");else location.reload();return}$("#go").disabled=false;say(m,j.error||"うまくいきませんでした。")};
`;
  return shell({ title: "利用規約への同意", sub: "最初の1回だけの確認です", body, nonce, script });
}

// ---------- 通知の設定（ログイン中の人・申請中の人） ----------
export function notifyPage(nonce) {
  const body = `
<section class="card">
  <h1>通知の設定</h1>
  <p class="lead">この端末に、予想のお知らせを通知で届けます。端末ごとの設定です。</p>
  <div class="note" id="n-noapp" hidden></div>
  <div class="note" id="n-no" hidden>このブラウザは通知に対応していません。iPhone はホーム画面に追加したアイコンから、PC は Chrome か Edge でお試しください。</div>
  <div class="note" id="n-login" hidden>Face ID で開いてから、もう一度この画面を開いてください。<br><a href="/">サイトを開く</a></div>
  <div id="n-form" hidden>
    <label class="ck"><input type="checkbox" id="k-rec"> <span><b>おすすめが出たとき</b><small>おすすめのレースが出たとき・見送りに変わったとき（1日10〜20通くらい）</small></span></label>
    <label class="ck"><input type="checkbox" id="k-dl"> <span><b>締切10分前</b><small>おすすめのまま締切が近づいたとき。おすすめの通知のすぐあとなら送りません</small></span></label>
    <label class="ck" id="row-req" hidden><input type="checkbox" id="k-req"> <span><b>新しい申請</b><small>持ち主だけ。だれかが利用を申請したとき</small></span></label>
    <button class="btn primary" id="on" style="margin-top:16px">通知をオンにする</button>
    <button class="btn ghost" id="test" hidden>テストの通知を送る</button>
    <button class="btn ghost" id="off" hidden>この端末の通知をやめる</button>
    <div class="msg" id="m" role="status"></div>
    <p style="font-size:13px;color:var(--sub);margin:14px 0 0">通知の中身（レース名・締切）は暗号化して送り、この端末だけが読めます。届かないときは、iPhone の「設定」→「通知」→「競艇予想」が許可になっているか、集中モードを確かめてください。</p>
  </div>
</section>
<p style="text-align:center"><a href="/" style="color:var(--blue)">サイトにもどる</a></p>`;
  const script = `
const K=["rec","dl","req"];
function kinds(){return K.filter(k=>$("#k-"+k).checked&&!$("#k-"+k).closest("label").hidden)}
async function init(){
 if(!canPush&&!isiOS){$("#n-no").hidden=false;return}
 if(!isApp||!canPush){$("#n-noapp").textContent=NOAPP_HTML;$("#n-noapp").hidden=false;return}
 const st=await pushPrep();
 if(!st||st._status===401){$("#n-login").hidden=false;return}
 if(st.role==="p"){location.href="/";return}
 $("#row-req").hidden=!(st.kinds||[]).includes("req");
 const on=st.on||[];
 $("#k-rec").checked=st.on?on.includes("rec"):true;$("#k-dl").checked=on.includes("dl");$("#k-req").checked=st.on?on.includes("req"):st.role==="o";
 $("#n-form").hidden=false;$("#on").textContent=st.on?"設定を保存":"通知をオンにする";$("#test").hidden=!st.on;$("#off").hidden=!st.on}
$("#on").onclick=async()=>{const m=$("#m");hush(m);const k=kinds();if(!k.length){say(m,"知らせる内容を1つ以上選んでください。");return}
 $("#on").disabled=true;const j=await pushOn(k);$("#on").disabled=false;
 if(j.ok){say(m,"オンにしました。「テストの通知を送る」で届くか確かめられます。","ok");$("#on").textContent="設定を保存";$("#test").hidden=false;$("#off").hidden=false;return}
 say(m,j.error||"オンにできませんでした。")};
$("#test").onclick=async()=>{const m=$("#m");hush(m);const j=await post("/_auth/push/test",{endpoint:await curEndpoint()});
 if(j.ok){say(m,"送りました。数秒で届きます。","ok");return}say(m,j.error||"送れませんでした。")};
$("#off").onclick=async()=>{const m=$("#m");hush(m);const ep=await curEndpoint();
 try{const r=swReg||await navigator.serviceWorker.getRegistration("/");const sb=r&&await r.pushManager.getSubscription();if(sb)await sb.unsubscribe()}catch(e){}
 if(ep)await post("/_auth/push/unsub",{endpoint:ep});
 say(m,"この端末の通知をやめました。","ok");$("#on").textContent="通知をオンにする";$("#test").hidden=true;$("#off").hidden=true};
init();
`;
  return shell({ title: "通知の設定", sub: "ホーム画面のアイコンから開いたときに使えます", body, nonce, script });
}

export function notFoundPage() {
  return `<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex"><meta name="theme-color" content="#3b22d8"><title>見つかりません</title><style>${CSS}</style></head><body>
<header class="bar"><div class="wrap"><img class="mk" src="/icon-192.png" alt="" width="42" height="42"><div class="brand">競艇3連単予想</div></div></header>
<main><div class="wrap"><section class="card"><h1>ページが見つかりません</h1><p class="lead">アドレスが変わったか、もう無いページです。</p><a class="btn primary" href="/">買い目へもどる</a></section></div></main></body></html>`;
}
