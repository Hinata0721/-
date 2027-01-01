// 動画の範囲の読み出し：iPhone の Safari が頼む形に 206 で返す。鍵の無い人には出さない。だめな時は今までどおり
import assert from "node:assert/strict";
import { readFile, writeFile, mkdtemp, cp } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
const SRC = fileURLToPath(new URL("../src/", import.meta.url));
const dir = await mkdtemp(path.join(tmpdir(), "video-")); await cp(SRC, dir, { recursive: true });
await writeFile(path.join(dir, "package.json"), '{"type":"module"}'); await writeFile(path.join(dir, "store.js"), "export class AuthStore{}");
globalThis.HTMLRewriter = class { on() { return this; } onDocument() { return this; } transform(r) { return r; } };
const worker = (await import(pathToFileURL(path.join(dir, "index.js")))).default, S = await import(pathToFileURL(path.join(dir, "session.js")));
const raw = Buffer.alloc(32, 7).toString("base64url"), key = await S.keyFrom(raw), O = "https://x.test"; Date.now = () => Date.parse("2027-01-20T12:00:00+09:00");
const DATA = new Uint8Array(1000).map((_, i) => i % 251); let hits = 0, mode = "ok";
const env = { AUTH: { idFromName: () => 1, get: () => ({ hmacRaw: async () => raw, status: async () => ({ setup: true }), check: async () => ({ ok: true, admin: null, agreed: true }) }) },
  ASSETS: { fetch: async r => { hits++; if (mode === "throw" && !r.headers.get("range")) throw new Error("x"); const p = new URL(r.url).pathname; return p.includes("none") ? new Response("no", { status: 404 }) : new Response(DATA, { headers: { "content-type": p.endsWith(".mp4") ? "video/mp4" : "application/json" } }); } } };
async function go(url, range, role = "m", method = "GET") {
  const h = { accept: "*/*" }, now = S.nowSec(); if (range) h.range = range;
  if (role) h.cookie = `${S.SESSION_COOKIE}=${await S.sign(key, "s", { c: "x", r: role, i: now, l: now, e: 1, g: S.TERMS_VER }, 9e6)}`;
  return worker.fetch(new Request(O + url, { method, headers: h }), env, { waitUntil() {} });
}
test("頼まれた範囲だけを 206 で返す", async () => {
  for (const [q, a, z] of [["bytes=0-1", 0, 1], ["bytes=0-", 0, 999], ["bytes=500-", 500, 999], ["bytes=100-199", 100, 199], ["bytes=900-5000", 900, 999], ["bytes=-10", 990, 999]]) {
    const r = await go("/videos/a.mp4?v=1", q); assert.equal(r.status, 206, q); assert.equal(r.headers.get("content-range"), `bytes ${a}-${z}/1000`); assert.equal(r.headers.get("accept-ranges"), "bytes");
    assert.equal(r.headers.get("content-length"), String(z - a + 1)); assert.equal(r.headers.get("content-type"), "video/mp4"); assert.equal(r.headers.get("cache-control"), "private, no-store"); assert.deepEqual(new Uint8Array(await r.arrayBuffer()), DATA.slice(a, z + 1));
  }
  assert.equal(hits, 1); assert.equal((await go("/videos/a.mp4", "bytes=1000-")).status, 416);
});
test("それ以外は今までどおり", async () => {
  for (const [u, q] of [["/videos/a.mp4", null], ["/videos/a.mp4", "bytes=0-1,5-6"], ["/videos/a.mp4", "bytes=-"], ["/stamp.json", "bytes=0-1"]]) { const r = await go(u, q); assert.equal(r.status, 200, u + q); assert.equal((await r.arrayBuffer()).byteLength, 1000); }
  assert.equal((await go("/videos/none.mp4", "bytes=0-1")).status, 404); mode = "throw"; assert.equal((await go("/videos/b.mp4", "bytes=0-1")).status, 200); mode = "ok";
});
test("鍵の無い人には返さない", async () => { const r = await go("/videos/a.mp4", "bytes=0-1", null); assert.equal(r.status, 401); assert.ok((await r.arrayBuffer()).byteLength < 200); });
test("頭の少しだけなら、全部を読まずに返す", async () => {
  const big = new Uint8Array(3e6).map((_, i) => i % 249); let read = 0; const keepFetch = env.ASSETS.fetch;
  env.ASSETS.fetch = async () => { let o = 0; return new Response(new ReadableStream({ pull(c) { if (o >= big.length) return c.close(); c.enqueue(big.slice(o, o += 65536)); read += 65536; } }, { highWaterMark: 0 }), { headers: { "content-type": "video/mp4", "content-length": String(big.length) } }); };
  for (const [q, a, z] of [["bytes=0-1", 0, 1], ["bytes=10-4999", 10, 4999], ["bytes=0-65535", 0, 65535]]) { const r = await go("/videos/big.mp4", q); assert.equal(r.status, 206); assert.equal(r.headers.get("content-range"), `bytes ${a}-${z}/${big.length}`); assert.deepEqual(new Uint8Array(await r.arrayBuffer()), big.slice(a, z + 1)); }
  assert.ok(read <= 65536 * 6, String(read)); const r = await go("/videos/big.mp4", "bytes=100000-199999"); assert.deepEqual(new Uint8Array(await r.arrayBuffer()), big.slice(100000, 200000)); env.ASSETS.fetch = keepFetch;
});
