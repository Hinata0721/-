// メンテナンス中の画面（2027-01-01 ユーザーの希望「夜中から朝の5時までメンテナンス」「楽しみにしててくださいみたいな秘密感」）。
// ・新しい画面の色・形・絵・書体、変わる中身は、この画面のどこにも出さない（ページの中の文字やリンクにも）
// ・時計だけで始まり、時計だけで終わる（MAINT_TO を過ぎたら、何もしなくても開く）。早く開けるときは MAINT_TO を早めて公開する。やめるときは 0 にする
// ・鍵の確かめ方は変えない：ここで返すのは、だれに見せてもよい決まった画面だけ。持ち主の確認は今までどおり署名付き Cookie とサーバーの照合
export const MAINT_FROM = Date.parse("2027-01-01T23:15:00+09:00");
export const MAINT_TO = Date.parse("2027-01-02T05:00:00+09:00");
export const inMaint = (now = Date.now()) => now >= MAINT_FROM && now < MAINT_TO;
// 持ち主がログインする画面を、メンテナンスの間だけ今までの見た目で出す（押した人に新しい見た目が見えないように）
export const plainLook = html => html.replace(/\/\* ===== 2027-01 [\s\S]*?(?=<\/style>)/, "").replace(/<meta name="theme-color"[^>]*>/, "").replace(/<img class="mk"[^>]*>/, "").replace("family=Barlow+Condensed:ital,wght@0,600;0,700;1,700;1,800&", "");

const CSS = `
:root{color-scheme:dark}*{box-sizing:border-box;margin:0}html,body{height:100%;background:#060d1f}
body{position:relative;min-height:100vh;min-height:100dvh;overflow:hidden;color:#e9eefb;font-family:"Hiragino Sans","Hiragino Kaku Gothic ProN","Noto Sans JP","Yu Gothic",sans-serif;font-weight:300;text-align:center;-webkit-font-smoothing:antialiased}
.sky{position:absolute;inset:0 0 44%;background:radial-gradient(75% 62% at 50% 104%,#4a6a98 0,#26406a 34%,#122343 66%,#0a1530 100%)}
.sea{position:absolute;inset:56% 0 0;background:linear-gradient(#22395f 0,#101f3e 22%,#081228 62%,#050b1a 100%)}
svg{position:absolute;left:50%;top:56%;width:780px;height:640px;margin:-170px 0 0 -390px}
.rp path{stroke:#9db8e2;fill:none;stroke-linecap:round;opacity:.13}
.fog{position:absolute;left:-60%;width:220%;pointer-events:none}
.f1{top:44%;height:24%;background:radial-gradient(28% 46% at 24% 52%,#a9bddd66,transparent 72%),radial-gradient(34% 40% at 60% 44%,#a9bddd55,transparent 72%),radial-gradient(22% 48% at 86% 58%,#a9bddd4d,transparent 72%)}
.f2{top:53%;height:30%;background:radial-gradient(30% 42% at 38% 40%,#c3d2ea40,transparent 74%),radial-gradient(26% 36% at 74% 52%,#c3d2ea38,transparent 74%),radial-gradient(24% 40% at 8% 56%,#c3d2ea33,transparent 74%)}
.top{position:absolute;left:0;right:0;top:max(7.5vh,34px)}.st{display:inline-block;font-size:15px;font-weight:600;letter-spacing:.14em;border:1px solid #b9c9e855;padding:9px 18px 9px 21px;color:#dbe5f8}
h1{font-size:clamp(31px,9.4vw,46px);font-weight:200;letter-spacing:.17em;line-height:1.5;margin-top:6.2vh;text-indent:.17em;text-shadow:0 0 34px #7fa6e099}.tease{margin-top:12px;font-size:16px;letter-spacing:.3em;text-indent:.3em;color:#c2d0ea}
.bt{position:absolute;left:0;right:0;bottom:max(5.5vh,calc(20px + env(safe-area-inset-bottom)))}.cap{font-size:14px;letter-spacing:.18em;color:#b9c8e5}
.t{font:200 clamp(54px,17.5vw,86px)/1.16 "SF Pro Display","Helvetica Neue",Helvetica,Roboto,"Noto Sans JP",sans-serif;font-variant-numeric:tabular-nums;letter-spacing:.01em;color:#fff6df;text-shadow:0 0 12px #ffe3a299,0 0 46px #ffc96b66}
.op{margin-top:10px;font-size:16.5px;font-weight:500;line-height:1.7;letter-spacing:.05em}.k{position:absolute;right:4px;bottom:4px;width:44px;height:44px;color:#31466d;text-decoration:none;font-size:18px;line-height:44px}
@media(prefers-reduced-motion:no-preference){.f1{animation:d 34s ease-in-out infinite alternate}.f2{animation:d 23s ease-in-out infinite alternate-reverse}@keyframes d{from{transform:translateX(-11%)}to{transform:translateX(13%)}}
.w0{animation:r 5.3s ease-in-out infinite}.w1{animation:r 6.7s ease-in-out -2s infinite}.w2{animation:r 4.6s ease-in-out -1s infinite}.w3{animation:r 7.9s ease-in-out -4s infinite}@keyframes r{50%{opacity:.34;transform:translateX(7px)}}
.bo{animation:h 7s ease-in-out infinite}@keyframes h{50%{transform:translateY(5px)}}.rim{animation:g 9s ease-in-out infinite}@keyframes g{0%,58%,100%{opacity:.12}74%{opacity:.95}}}
@media(max-height:620px){h1{margin-top:3vh;font-size:30px}.top{top:18px}.t{font-size:54px}.tease{margin-top:4px}}
@media(min-width:800px){svg{transform:scale(1.35);transform-origin:50% 27%}}
`;
const ART = `<defs><path id="s" d="M-128 -6L-126 -20L-118 -22L-118 -40Q-117 -46 -110 -46L-101 -45Q-96 -44 -96 -38L-96 -23L-70 -25Q-72 -38 -61 -50Q-48 -63 -27 -65Q-25 -80 -10 -82Q6 -83 11 -70Q14 -59 6 -52Q0 -47 -8 -48L4 -36L24 -31L30 -40L37 -38L34 -27Q80 -25 142 -37Q146 -37 144 -33Q128 -10 96 0Q60 9 -20 9L-116 9Q-127 8 -128 -6Z"/><linearGradient id="rf" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="#050b1a" stop-opacity=".75"/><stop offset="1" stop-color="#050b1a" stop-opacity="0"/></linearGradient><linearGradient id="rl" x1="0" y1="0" x2="1" y2="0"><stop offset=".3" stop-color="#ffe9bd" stop-opacity="0"/><stop offset=".66" stop-color="#ffe9bd"/><stop offset="1" stop-color="#ffe9bd" stop-opacity="0"/></linearGradient></defs><g class="rp"><path class="w0" d="M-7 6h45" stroke-width="0.70"/><path class="w1" d="M-48 8h77" stroke-width="0.74"/><path class="w2" d="M-2 11h55" stroke-width="0.79"/><path class="w3" d="M-16 14h39" stroke-width="0.83"/><path class="w0" d="M60 18h69" stroke-width="0.88"/><path class="w1" d="M-87 22h41" stroke-width="0.92"/><path class="w2" d="M88 26h44" stroke-width="0.97"/><path class="w3" d="M-212 31h83" stroke-width="1.01"/><path class="w0" d="M128 36h104" stroke-width="1.06"/><path class="w1" d="M3 41h88" stroke-width="1.10"/><path class="w2" d="M-234 47h61" stroke-width="1.15"/><path class="w3" d="M-236 53h87" stroke-width="1.19"/><path class="w0" d="M-152 60h70" stroke-width="1.24"/><path class="w1" d="M-49 67h64" stroke-width="1.28"/><path class="w2" d="M120 74h92" stroke-width="1.33"/><path class="w3" d="M20 82h100" stroke-width="1.38"/><path class="w0" d="M33 90h102" stroke-width="1.42"/><path class="w1" d="M-170 98h103" stroke-width="1.46"/><path class="w2" d="M202 107h139" stroke-width="1.51"/></g><g class="bo"><g transform="translate(-150 3) scale(0.24)" opacity="0.3"><use href="#s" fill="#050b1a"/><g transform="translate(0 12) scale(1 -.6)"><use href="#s" fill="url(#rf)"/></g></g><g transform="translate(70 2) scale(0.21)" opacity="0.26"><use href="#s" fill="#050b1a"/><g transform="translate(0 12) scale(1 -.6)"><use href="#s" fill="url(#rf)"/></g></g><g transform="translate(-88 13) scale(0.38)" opacity="0.5"><use href="#s" fill="#050b1a"/><g transform="translate(0 12) scale(1 -.6)"><use href="#s" fill="url(#rf)"/></g></g><g transform="translate(128 11) scale(0.34)" opacity="0.44"><use href="#s" fill="#050b1a"/><g transform="translate(0 12) scale(1 -.6)"><use href="#s" fill="url(#rf)"/></g></g><g transform="translate(262 3) scale(0.2)" opacity="0.22"><use href="#s" fill="#050b1a"/><g transform="translate(0 12) scale(1 -.6)"><use href="#s" fill="url(#rf)"/></g></g><g transform="translate(-6 46) scale(1.0)" opacity="1"><use href="#s" fill="#050b1a"/><g transform="translate(0 12) scale(1 -.6)"><use href="#s" fill="url(#rf)"/></g></g><g class="rim" transform="translate(-6 46)" fill="none" stroke="#ffe3ae" stroke-width="1.6" stroke-linecap="round" opacity=".35"><path d="M-61 -50Q-48 -63 -27 -65Q-25 -80 -10 -82Q6 -83 11 -70"/><path d="M34 -27Q80 -25 142 -37"/></g></g>`;
export function maintPage(nonce, now = Date.now()) {
  const left = Math.max(1, Math.round((MAINT_TO - now) / 1000));
  const script = `
const t1=Date.now()+${left}*1000,E=document.getElementById("t"),p=n=>String(n).padStart(2,"0");
const show=()=>{const s=Math.max(0,Math.ceil((t1-Date.now())/1000));E.textContent=p(Math.floor(s/3600))+":"+p(Math.floor(s%3600/60))+":"+p(s%60)};show();setInterval(show,1000);
// 終わったら自動で開く。早く終わったときのために、2分ごとと画面に戻ってきたときにも確かめる
let busy=0;const look=async()=>{if(busy||document.hidden)return;busy=1;try{const r=await fetch("/stamp.json?t="+Date.now(),{cache:"no-store"});const j=await r.json().catch(()=>({}));if(j.error!=="maint")location.replace("/")}catch(e){}busy=0};
setInterval(look,120000);document.addEventListener("visibilitychange",look);
const end=()=>{const w=t1-Date.now();if(w<=0){look();setTimeout(end,15000)}else setTimeout(end,w+Math.random()*8000)};end();`;
  return `<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><meta name="robots" content="noindex,nofollow"><meta name="theme-color" content="#0a1530">
<link rel="icon" type="image/png" href="/favicon.png"><link rel="apple-touch-icon" href="/apple-touch-icon.png"><link rel="manifest" href="/manifest.webmanifest"><title>メンテナンス中｜競艇3連単予想</title><style>${CSS}</style></head>
<body><div class="sky"></div><div class="sea"></div><svg viewBox="-390 -170 780 640" aria-hidden="true">${ART}</svg><div class="fog f1"></div><div class="fog f2"></div>
<div class="top"><p class="st">メンテナンス中</p><h1>何かが、来る。</h1><p class="tease">お楽しみに</p></div>
<div class="bt"><p class="cap">開くまで</p><p class="t" id="t" role="timer">--:--:--</p><p class="op">朝5時ごろに、自動で開きます</p></div><a class="k" href="/?kanri" rel="nofollow" aria-label="管理">·</a>
<script nonce="${nonce}">${script}</script></body></html>`;
}
