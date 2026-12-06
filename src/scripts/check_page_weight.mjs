// 公開前の重さチェック（2026-12-06。履歴ページが重くなりすぎて iPhone の Safari が落ちたため）
// site/ をスマホの幅（390px・3倍密度）で全ページ開き、部品の数・ページの高さ・いちばん大きい枠の高さ・JSのメモリ・エラーを測る。
// 上限を超えたら終了コード 3（refresh.sh が止まり、その回は公開しない＝今出ている版がそのまま残る）。
// Chrome が無い・起動できないなど、測れなかったときは警告だけ出して通す（測れないことで予想の公開まで止めないため）。
// 結果は ops/page_weight.json に残す。外部の部品（npm）は使わない：Chrome とはパイプ（--remote-debugging-pipe）で話す。
// 使い方: node src/scripts/check_page_weight.mjs [site ディレクトリ]   環境変数 CHROME_PATH で Chrome の場所を指定できる
import { spawn } from 'node:child_process';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';

const SITE = path.resolve(process.argv[2] || 'site');
const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '../..');
// 上限（超えたら公開を止める）と目安（超えたら警告だけ）。2026-12-06 16:3x の本番の実測：ページ 1.36MB、部品 約7,600（その日のレースのカード込み。
// 1日の開催が最大の日でも約13,000の見込み）、高さ 最大 約10,700px、いちばん大きい枠 約6,100px、メモリ 約3MB。
// 落ちたときの版は 部品 約17,500・いちばん大きい枠 約17,600〜27,000px。1年分たまった旧方式は ページ 166MB・メモリ 242MB
const LIMIT = { htmlMB: 4, dayFileMB: 3, elements: 15000, heightPx: 40000, boxPx: 9000, heapMB: 80 };
const WARN = { htmlMB: 2.5, dayFileMB: 1.5, elements: 11000, heightPx: 25000, boxPx: 7000, heapMB: 40 };
const VIEWS = ['today', 'races', 'races/skip', 'record', 'video', 'settings', 'history', 'guide'];
const PAGES = ['faq.html', 'terms.html'];

const fails = [], warns = [], rows = [];
const judge = (where, name, v, unit) => {
  if (v > LIMIT[name]) fails.push(`${where}: ${name} ${v}${unit} > 上限 ${LIMIT[name]}${unit}`);
  else if (v > WARN[name]) warns.push(`${where}: ${name} ${v}${unit} > 目安 ${WARN[name]}${unit}`);
};
const mb = n => Math.round(n / 1e4) / 100;

function writeResult(status, note) {
  const out = { checked: new Date().toISOString(), status, note: note || null, limit: LIMIT, warn: WARN, fails, warns, rows };
  try { fs.mkdirSync(path.join(ROOT, 'ops'), { recursive: true }); fs.writeFileSync(path.join(ROOT, 'ops/page_weight.json'), JSON.stringify(out, null, 1)); } catch (e) { console.log('WARN page_weight: 結果を書けませんでした', e.message); }
}
function skip(note) { console.log(`WARN page_weight: 測れなかったので通します（${note}）`); writeResult('skipped', note); process.exit(0); }

// 1) ファイルの大きさ
if (!fs.existsSync(path.join(SITE, 'index.html'))) skip('site/index.html がない');
judge('index.html', 'htmlMB', mb(fs.statSync(path.join(SITE, 'index.html')).size), 'MB');
for (const dir of ['hist', 'detail']) {
  const d = path.join(SITE, dir); if (!fs.existsSync(d)) continue;
  let big = 0, bigf = '';
  for (const f of fs.readdirSync(d)) { const s = fs.statSync(path.join(d, f)).size; if (s > big) { big = s; bigf = f; } }
  if (bigf) judge(`${dir}/${bigf}`, 'dayFileMB', mb(big), 'MB');
}

// 2) Chrome を探す
const cands = [process.env.CHROME_PATH, 'google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser', '/usr/bin/google-chrome', '/opt/google/chrome/chrome'].filter(Boolean);
const which = c => { if (c.includes('/')) return fs.existsSync(c) ? c : null;
  for (const p of (process.env.PATH || '').split(':')) { const f = path.join(p, c); if (fs.existsSync(f)) return f; } return null; };
const chrome = cands.map(which).find(Boolean);
if (!chrome) skip('Chrome が見つからない');

// 3) site/ を配る小さなサーバ（このマシンの中だけ）
const TYPES = { '.html': 'text/html; charset=utf-8', '.json': 'application/json', '.js': 'text/javascript', '.png': 'image/png', '.webmanifest': 'application/manifest+json', '.mp4': 'video/mp4', '.jpg': 'image/jpeg', '.svg': 'image/svg+xml', '.css': 'text/css' };
const server = http.createServer((req, res) => {
  let p = decodeURIComponent(new URL(req.url, 'http://x').pathname); if (p.endsWith('/')) p += 'index.html';
  const f = path.join(SITE, p);
  if (!f.startsWith(SITE + path.sep) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'content-type': TYPES[path.extname(f)] || 'application/octet-stream' }); fs.createReadStream(f).pipe(res);
});
await new Promise(r => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}/`;

// 4) Chrome をパイプでつないで起動
const prof = fs.mkdtempSync(path.join(os.tmpdir(), 'pw-'));
const proc = spawn(chrome, ['--headless=new', '--remote-debugging-pipe', '--no-first-run', '--no-default-browser-check', '--disable-gpu', '--no-sandbox', '--disable-dev-shm-usage', '--mute-audio', '--autoplay-policy=user-gesture-required', `--user-data-dir=${prof}`, 'about:blank'],
  { stdio: ['ignore', 'ignore', 'pipe', 'pipe', 'pipe'] });
let stderr = ''; proc.stderr.on('data', d => { stderr = (stderr + d).slice(-2000); });
let launched = true; proc.on('error', () => { launched = false; });
const toChrome = proc.stdio[3], fromChrome = proc.stdio[4];
let seq = 0, buf = '';
const waiters = new Map(), listeners = [];
fromChrome.on('data', d => { buf += d.toString('utf8'); let i;
  while ((i = buf.indexOf('\0')) >= 0) { const m = JSON.parse(buf.slice(0, i)); buf = buf.slice(i + 1);
    if (m.id && waiters.has(m.id)) { const w = waiters.get(m.id); waiters.delete(m.id); m.error ? w.rej(new Error(m.error.message)) : w.res(m.result); }
    else listeners.forEach(l => l(m)); } });
const send = (method, params = {}, sessionId) => new Promise((res, rej) => { const id = ++seq; waiters.set(id, { res, rej });
  toChrome.write(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }) + '\0');
  setTimeout(() => { if (waiters.has(id)) { waiters.delete(id); rej(new Error('timeout ' + method)); } }, 60000); });
const done = code => { try { proc.kill('SIGKILL'); } catch (e) {} server.close(); try { fs.rmSync(prof, { recursive: true, force: true }); } catch (e) {} process.exit(code); };

async function measure(url) {
  const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
  const errs = []; let loaded = false;
  const l = m => { if (m.sessionId !== sessionId) return;
    if (m.method === 'Runtime.exceptionThrown') errs.push((m.params.exceptionDetails.exception && m.params.exceptionDetails.exception.description || m.params.exceptionDetails.text || '').split('\n')[0]);
    if (m.method === 'Log.entryAdded' && m.params.entry.level === 'error' && ['security', 'javascript'].includes(m.params.entry.source)) errs.push(m.params.entry.text.split('\n')[0].slice(0, 200));
    if (m.method === 'Page.loadEventFired') loaded = true; };
  listeners.push(l);
  for (const m of ['Runtime.enable', 'Page.enable', 'Performance.enable', 'Log.enable']) await send(m, {}, sessionId);
  await send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 3, mobile: true }, sessionId);
  await send('Emulation.setUserAgentOverride', { userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1' }, sessionId);
  await send('Page.navigate', { url }, sessionId);
  for (let i = 0; i < 300 && !loaded; i++) await new Promise(r => setTimeout(r, 100));
  if (!loaded) throw new Error('読み込みが30秒で終わらない: ' + url);
  await new Promise(r => setTimeout(r, 1500));
  const r = await send('Runtime.evaluate', { returnByValue: true, expression: `(() => { let box = 0;
    document.querySelectorAll('details[open], table, .card, .race, .pv, .hmo, .hdy').forEach(e => { const h = e.getBoundingClientRect().height; if (h > box) box = h; });
    // トップのページは、上のタブが出ていれば表示の処理が最後まで動いている（スクリプトが止められると何も出ない）
    const drawn = !document.getElementById('tabs') || document.getElementById('tabs').children.length > 0;
    return { elements: document.getElementsByTagName('*').length, heightPx: Math.round(document.documentElement.scrollHeight), boxPx: Math.round(box), drawn }; })()` }, sessionId);
  const met = await send('Performance.getMetrics', {}, sessionId);
  const heap = (met.metrics.find(x => x.name === 'JSHeapUsedSize') || {}).value || 0;
  listeners.splice(listeners.indexOf(l), 1);
  await send('Target.closeTarget', { targetId });
  return { ...r.result.value, heapMB: mb(heap), errs };
}

try {
  await new Promise(r => setTimeout(r, 300));
  if (!launched) skip('Chrome を起動できない');
  await send('Browser.getVersion');
} catch (e) { proc.kill('SIGKILL'); server.close(); skip('Chrome とつながらない: ' + e.message + ' ' + stderr.slice(-300)); }

try {
  for (const u of [...VIEWS.map(v => 'index.html#' + v), ...PAGES]) {
    if (!fs.existsSync(path.join(SITE, u.split('#')[0]))) continue;
    const m = await measure(base + u);
    rows.push({ page: u, ...m });
    for (const [k, unit] of [['elements', ''], ['heightPx', 'px'], ['boxPx', 'px'], ['heapMB', 'MB']]) judge(u, k, m[k], unit);
    m.errs.forEach(e => fails.push(`${u}: JavaScript のエラー ${e}`));
    if (!m.drawn) fails.push(`${u}: ページが表示されていない（上のタブが空）`);
    console.log(`page_weight ${u.padEnd(22)} 部品 ${m.elements} 高さ ${m.heightPx}px 最大の枠 ${m.boxPx}px メモリ ${m.heapMB}MB${m.errs.length ? ' エラー ' + m.errs.length : ''}`);
  }
} catch (e) { proc.kill('SIGKILL'); server.close(); skip('測っている途中で止まった: ' + e.message); }

warns.forEach(w => console.log('WARN page_weight 目安超え: ' + w));
if (fails.length) {
  fails.forEach(f => console.log('ERROR page_weight 上限超え: ' + f));
  writeResult('blocked'); console.log('ERROR page_weight: 重すぎるので、この回は公開しません（今出ている版がそのまま残ります）'); done(3);
}
writeResult(warns.length ? 'warn' : 'ok'); console.log(`page_weight ok（${rows.length}ページ）`); done(0);
