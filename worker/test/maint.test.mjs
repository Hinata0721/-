// メンテナンス中の画面：会員と未ログインは止まる、持ち主だけ入れる、時計だけで始まり終わる、鍵の確かめ方は変わらない
import assert from "node:assert/strict";
import { readFile, writeFile, mkdtemp, cp } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
const SRC = fileURLToPath(new URL("../src/", import.meta.url));
const dir = await mkdtemp(path.join(tmpdir(), "mt-")); await cp(SRC, dir, { recursive: true });
await writeFile(path.join(dir, "package.json"), '{"type":"module"}'); await writeFile(path.join(dir, "store.js"), "export class AuthStore{}");
globalThis.HTMLRewriter = class { on() { return this; } onDocument() { return this; } transform(r) { return r; } };
const worker = (await import(pathToFileURL(path.join(dir, "index.js")))).default;
const S = await import(pathToFileURL(path.join(dir, "session.js")));
const raw = Buffer.from(crypto.getRandomValues(new Uint8Array(32))).toString("base64url"), key = await S.keyFrom(raw), real = Date.now;
const T = s => Date.parse(s + "+09:00");
async function hit(at, url, { role, tamper, doc = true, revoked, old } = {}) {
  Date.now = () => T(at);
  try {
    const now = S.nowSec(), h = { accept: doc ? "text/html" : "application/json" }; let synced = 0;
    if (role) { let t = await S.sign(key, "s", { c: "x", r: role, i: now - 99, e: now + 9e6, l: old ? now - 9e5 : now, g: S.TERMS_VER }); if (tamper) { const [a, b] = t.split("."); t = Buffer.from(JSON.stringify({ k: "s", c: "x", r: "o", i: now - 99, e: now + 9e6, l: now, g: S.TERMS_VER })).toString("base64url") + "." + b; } h.cookie = `${S.SESSION_COOKIE}=${t}`; }
    const st = { hmacRaw: async () => raw, status: async () => ({ ready: true }), check: async (c, r) => ({ ok: !revoked, admin: r === "o" ? "adm" : null, agreed: true }), sync: async () => { synced++; }, fetch: async r => new URL(r.url).pathname === "/_auth/notify" ? new Response((await import(pathToFileURL(path.join(dir, "ui.js")))).loginPage("n", { ready: true }), { headers: { "content-type": "text/html; charset=utf-8" } }) : new Response("auth", { status: 200 }) };
    const env = { AUTH: { idFromName: () => 1, get: () => st }, ASSETS: { fetch: async r => new Response("SITE " + new URL(r.url).pathname, { headers: { "content-type": "text/html" } }) }, VERSION: { id: "v" } };
    const wait = []; const r = await worker.fetch(new Request("https://x.test" + url, { headers: h }), env, { waitUntil: p => wait.push(p) }); await Promise.all(wait);
    return { s: r.status, b: await r.text(), h: r.headers, synced };
  } finally { Date.now = real; }
}
const IN = "2027-01-02T02:00:00";
test("会員と未ログインは、メンテナンスの画面だけ", async () => {
  for (const o of [{ role: "m" }, {}]) for (const u of ["/", "/index.html", "/faq.html"]) { const r = await hit(IN, u, o); assert.equal(r.s, 503); assert.match(r.b, /メンテナンス中/); assert.ok(!r.b.includes("SITE")); assert.ok(!r.h.get("set-cookie")); }
  for (const u of ["/stamp.json", "/hist/2026-12-30.json", "/push.json", "/owner/trial.json"]) { const r = await hit(IN, u, { role: "m", doc: false }); assert.equal(r.s, 401); assert.equal(JSON.parse(r.b).error, "maint"); }
});
test("持ち主は中を見られる。にせの持ち主・外された持ち主・切れたしるしは入れない", async () => {
  assert.match((await hit(IN, "/", { role: "o" })).b, /SITE/); assert.match((await hit(IN, "/stamp.json", { role: "o", doc: false })).b, /SITE/);
  for (const o of [{ role: "m", tamper: true }, { role: "o", revoked: true }, { role: "o", old: true }]) assert.equal((await hit(IN, "/", o)).s, 503);
});
test("/?kanri は今までどおりのログイン画面。会員が使っても中には入れない", async () => {
  const r = await hit(IN, "/?kanri", {}); assert.equal(r.s, 401); assert.ok(!r.b.includes("SITE")); assert.match(r.b, /Face ID/);
  assert.equal((await hit(IN, "/?kanri", { role: "m" })).s, 503); assert.equal((await hit(IN, "/stamp.json?kanri", { doc: false })).s, 401);
});
test("鍵の手続き・見張り・規約は止めない", async () => {
  assert.equal((await hit(IN, "/_auth/login", {})).b, "auth"); const h = await hit(IN, "/_auth/health", { doc: false }); assert.equal(JSON.parse(h.b).version, "v"); assert.equal((await hit(IN, "/favicon.png", { doc: false })).s, 200);
});
test("新しい見た目を先に見せない：規約・ログイン・通知の画面にも、新しい色や書体が出ない", async () => {
  const NEW = /2027-01|3b22d8|Barlow|class="mk"|repeating-linear|新しいデザイン|画面と予想/i;
  for (const [u, o] of [["/", { role: "m" }], ["/terms.html", {}], ["/terms", {}], ["/?kanri", {}], ["/_auth/notify", { role: "m" }], ["/nope.html", {}]]) assert.doesNotMatch((await hit(IN, u, o)).b, NEW, u);
  assert.equal((await hit(IN, "/terms.html", {})).s, 503); assert.match((await hit("2027-01-02T05:00:00", "/terms.html", {})).b, /SITE/);
  assert.match((await hit(IN, "/?kanri", {})).b, /<\/style>/);
});
test("始まりと終わりは時計だけで決まる", async () => {
  for (const [t, s] of [["2027-01-01T23:14:59", 200], ["2027-01-01T23:15:00", 503], ["2027-01-02T00:00:00", 503], ["2027-01-02T04:59:59", 503], ["2027-01-02T05:00:00", 200], ["2027-02-01T02:00:00", 200]]) assert.equal((await hit(t, "/", { role: "m" })).s, s, t);
  assert.equal((await hit("2027-01-02T05:00:00", "/", {})).s, 401);
});
