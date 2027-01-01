// 「考えて答えるAI」の入口：持ち主だけが使える、量の上限で止まる、材料に無い数字を出さない、質問も答えも残さない
import assert from "node:assert/strict";
import { readFile, writeFile, mkdtemp, cp } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
const SRC = fileURLToPath(new URL("../src/", import.meta.url));
const dir = await mkdtemp(path.join(tmpdir(), "ai-")); await cp(SRC, dir, { recursive: true });
await writeFile(path.join(dir, "package.json"), '{"type":"module"}'); await writeFile(path.join(dir, "store.js"), "export class AuthStore{}");
let marks = []; globalThis.HTMLRewriter = class { on(s, h) { if (s === "head") h.element({ append: (x) => marks.push(x) }); return this; } onDocument() { return this; } transform(r) { return r; } };
const worker = (await import(pathToFileURL(path.join(dir, "index.js")))).default, S = await import(pathToFileURL(path.join(dir, "session.js")));
const { audit, think, LIMIT } = await import(pathToFileURL(path.join(dir, "ai.js")));
const raw = Buffer.alloc(32, 7).toString("base64url"), key = await S.keyFrom(raw), O = "https://x.test", DAY = Date.parse("2027-01-20T12:00:00+09:00"); Date.now = () => DAY;
const rep = (t, n = 30) => ({ choices: [{ message: { content: t } }], usage: { neurons: n } });
function mk(ai, { use = 0, off, no } = {}) {
  const u = { n: use, hits: 0 }, calls = [], st = { hmacRaw: async () => raw, check: async (c, r) => ({ ok: true, admin: r === "o" ? "adm" : null, agreed: true }), hit: async () => ++u.hits <= LIMIT.perMin, aiUse: async (d, a, m) => (a > 0 && u.n + a > m ? -1 : (u.n = Math.max(0, u.n + a))) };
  const env = { AUTH: { idFromName: () => 1, get: () => st }, ASSETS: { fetch: async () => new Response("SITE", { headers: { "content-type": "text/html" } }) }, AI: { run: async (...a) => { calls.push(a); const v = typeof ai === "function" ? ai(calls.length) : ai; if (v instanceof Error) throw v; return v; } } };
  if (off) env.AI_CHAT = "off"; if (no) delete env.AI; return { env, u, calls };
}
const B = { q: "芦屋12Rの自信度は？", hist: [], mat: [{ h: "芦屋12Rのくわしい中身", t: "芦屋12R 締切14:18 自信度は81.2%\n1-3-4 本命 18.7% 4.1倍 900円" }], pk: { 芦屋12R: ["1-3-4"] }, today: "2027-01-20", now: "14:05" };
async function go(M, body = B, { role = "o", origin = O, ct = "application/json", method = "POST", url = "/owner/ai/chat", doc } = {}) {
  const now = S.nowSec(), h = { accept: doc ? "text/html" : "application/json", origin, "content-type": ct }; if (role) h.cookie = `${S.SESSION_COOKIE}=${await S.sign(key, "s", { c: "x", r: role, i: now - 99, e: now + 9e6, l: now, g: S.TERMS_VER })}`;
  const r = await worker.fetch(new Request(O + url, { method, headers: h, body: method === "POST" ? JSON.stringify(body) : undefined }), M.env, { waitUntil() {} }); const t = await r.text(); let j; try { j = JSON.parse(t); } catch { j = t; } return { s: r.status, j };
}
test("持ち主だけ。会員・鍵なし・よそのページからは使えず、AIも動かない", async () => {
  let M = mk(rep("考え: x\n答え: 芦屋12Rの自信度は81.2%です。")); let r = await go(M); assert.equal(r.s, 200); assert.equal(r.j.a, "芦屋12Rの自信度は81.2%です。"); assert.equal(M.u.n, 30);
  for (const o of [{ role: "m" }, { role: null }, { origin: "https://evil.test" }, { ct: "text/plain" }, { method: "GET" }]) { M = mk(rep("答え: a")); r = await go(M, B, o); assert.ok(r.s >= 400, JSON.stringify(o)); assert.equal(M.calls.length, 0); }
  assert.equal((await go(mk(rep("")), B, { role: "m" })).s, 404);
});
test("ページの印は、持ち主で、AIが使える時だけ", async () => {
  for (const [o, role, n] of [[{}, "o", 1], [{}, "m", 0], [{ off: 1 }, "o", 0], [{ no: 1 }, "o", 0]]) { marks = []; await go(mk(rep(""), o), null, { role, method: "GET", url: "/", doc: true }); assert.equal(marks.filter((x) => x.includes("yai-brain")).length, n); }
});
test("量の上限・続けて送った時・無料の枠が切れた時は、はっきり断る", async () => {
  let M = mk(rep("答え: a"), { use: LIMIT.dayMax - 10 }), r = await go(M); assert.equal(r.s, 429); assert.equal(r.j.code, "quota"); assert.equal(M.calls.length, 0);
  M = mk(rep("答え: はい。")); let last; for (let i = 0; i <= LIMIT.perMin; i++) last = await go(M); assert.equal(last.j.code, "rate");
  const lg = console.log, out = []; console.log = (...a) => out.push(a.join(" ")); try { r = await go(mk(new Error("4006: you have used up your daily free allocation of 10,000 neurons"))); assert.equal(r.j.code, "quota"); r = await go(mk(new Error("3040: Capacity 芦屋12Rの自信度"))); assert.equal(r.j.code, "busy"); } finally { console.log = lg; }
  assert.ok(!out.join("").includes("芦屋")); assert.equal((await go(mk(rep("x"), { no: 1 }))).j.code, "off");
  assert.ok(LIMIT.dayMax + LIMIT.perMin * LIMIT.reserve <= 10000);
});
test("材料に無い数字・買い目・ほかのレースの数字は、そのまま出さない", async () => {
  const mat = "【芦屋12Rのくわしい中身】\n自信度は81.2%\n1-3-4 18.7% 4.1倍 900円\n【津9Rのくわしい中身】\n自信度は77.4%\n1-2-3 9.0%\n【昨日】\n39レースのうち、的中29レース", pk = { 芦屋12R: ["1-3-4"], 津9R: ["1-2-3"] }, A = (x) => audit(x, mat, pk, "");
  for (const x of ["芦屋12Rの自信度は81%です。", "1-3-4は4.1倍なので、900円なら3,690円です。", "39レース中29レースが的中です。", "2着は3号艇です。", "約8割です。"]) assert.deepEqual(A(x), [], x);
  for (const x of ["芦屋12Rの自信度は77.4%です。", "芦屋12Rは1-2-3です。", "5-6-1が来ます。", "29レース中29レースが的中です。", "3,600円です。", "15:20が締切です。"]) assert.ok(A(x).length, x);
  let M = mk((n) => rep(n === 1 ? "答え: 芦屋12Rの自信度は92.5%です。" : "答え: 芦屋12Rの自信度は81.2%です。")), r = await go(M); assert.equal(r.j.a, "芦屋12Rの自信度は81.2%です。"); assert.equal(M.calls.length, 2);
  r = await go(mk(rep("答え: 芦屋12Rは固いレースだとサイトは見ています。自信度は92.5%です。"))); assert.equal(r.j.a, "芦屋12Rは固いレースだとサイトは見ています。");
  r = await go(mk(rep("答え: 92.5%です。"))); assert.equal(r.j.ok, false); assert.equal(r.j.code, "number");
});
test("つらい話・調べ直し・考えの中身", async () => {
  let r = await go(mk(rep("考え: つらそう\n答え: 相談"))); assert.equal(r.j.care, true); assert.ok(!r.j.a);
  r = await go(mk(rep("答え: 調べる: 若松5R"))); assert.deepEqual(r.j.want, ["若松5R"]);
  r = await go(mk(rep("考え: ひみつの下書き\n答え: はい、そのとおりです。1着の話です。"))); assert.ok(!r.j.a.includes("下書き"));
  r = await go(mk(rep("答え: 次は1-3-4です。休みましょう。")), { ...B, calm: true }); assert.equal(r.j.ok, false);
  r = await go(mk(rep("答え: <img src=x onerror=alert(1)> です。よろしく")), B); assert.equal(typeof r.j.a, "string");
});
test("形の変な物・大きすぎる物", async () => { const M = mk(rep("答え: a")); assert.equal((await go(M, {})).s, 400); assert.equal((await go(M, { q: "a", mat: [{ h: "x", t: "あ".repeat(130000) }] })).s, 413); assert.equal(M.calls.length, 0); const N = mk(rep("答え: はい、分かりました。よろしくお願いします。")); await go(N, { q: "あ".repeat(5000), mat: Array(50).fill({ h: "h", t: "い".repeat(2000) }), hist: Array(20).fill({ u: "u", a: "a" }), pk: "x" }); assert.ok(JSON.stringify(N.calls[0][1]).length < 25000); });
