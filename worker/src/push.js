// 通知（Web Push）。ホーム画面に追加して「Webアプリ」として開いた iPhone（iOS 16.4 以降）や、PC の Chrome・Edge に届く。
// 追加のライブラリは使わず、Workers の WebCrypto だけで作る：
//  ・送り主の証明（VAPID、RFC 8292）：ES256 の署名つきの札。鍵はサーバー（Durable Object）の中で作って保管し、外に出さない
//  ・中身の暗号化（RFC 8291 / aes128gcm、RFC 8188）：受け取る端末の公開鍵でだけ読める形にする。届け先の会社（Apple など）には中身は見えない
import { b64u, unb64u, enc } from "./util.js";

// 届け先として受け付ける会社（ここ以外のアドレスには送らない）
const PUSH_HOSTS = [/^web\.push\.apple\.com$/, /^fcm\.googleapis\.com$/, /^updates\.push\.services\.mozilla\.com$/, /^[a-z0-9-]+\.notify\.windows\.com$/];

export function okEndpoint(u) {
  try {
    const x = new URL(String(u || ""));
    return x.protocol === "https:" && !x.port && !x.username && String(u).length <= 1000 && PUSH_HOSTS.some((r) => r.test(x.hostname));
  } catch { return false; }
}

// 端末から届いた「通知の宛先」（PushSubscription の JSON）を確かめて、必要なところだけにする
export function cleanSub(s) {
  if (!s || typeof s !== "object" || !okEndpoint(s.endpoint) || !s.keys) return null;
  try {
    const p = unb64u(String(s.keys.p256dh || "")), a = unb64u(String(s.keys.auth || ""));
    if (p.length !== 65 || p[0] !== 4 || a.length !== 16) return null;
    return { endpoint: String(s.endpoint), p256dh: b64u(p), auth: b64u(a) };
  } catch { return null; }
}

// ---------- 送り主の鍵（VAPID） ----------
export async function newVapid() {
  const kp = await crypto.subtle.generateKey({ name: "ECDSA", namedCurve: "P-256" }, true, ["sign", "verify"]);
  const jwk = await crypto.subtle.exportKey("jwk", kp.privateKey);
  const raw = new Uint8Array(await crypto.subtle.exportKey("raw", kp.publicKey));
  return { jwk, pub: b64u(raw) };
}

let signKeyCache = null;
async function signKey(v) {
  if (signKeyCache && signKeyCache.pub === v.pub) return signKeyCache.key;
  const key = await crypto.subtle.importKey("jwk", v.jwk, { name: "ECDSA", namedCurve: "P-256" }, false, ["sign"]);
  signKeyCache = { pub: v.pub, key };
  return key;
}

const jwtCache = new Map();
export async function vapidHeader(v, endpoint, sub) {
  const aud = new URL(endpoint).origin;
  const now = Math.floor(Date.now() / 1000);
  const c = jwtCache.get(aud);
  if (c && c.pub === v.pub && c.exp - now > 3600) return c.h;
  const exp = now + 12 * 3600; // 24時間より短く（Apple の決まり）
  const head = b64u(enc.encode(JSON.stringify({ typ: "JWT", alg: "ES256" })));
  const body = b64u(enc.encode(JSON.stringify({ aud, exp, sub })));
  const sig = new Uint8Array(await crypto.subtle.sign({ name: "ECDSA", hash: "SHA-256" }, await signKey(v), enc.encode(head + "." + body)));
  const h = `vapid t=${head}.${body}.${b64u(sig)}, k=${v.pub}`;
  jwtCache.set(aud, { pub: v.pub, exp, h });
  return h;
}

// ---------- 中身の暗号化（RFC 8291） ----------
async function hkdf(salt, ikm, info, len) {
  const k = await crypto.subtle.importKey("raw", ikm, "HKDF", false, ["deriveBits"]);
  return new Uint8Array(await crypto.subtle.deriveBits({ name: "HKDF", hash: "SHA-256", salt, info }, k, len * 8));
}
function cat(...parts) {
  const n = parts.reduce((s, p) => s + p.length, 0);
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

export async function encrypt(sub, plaintext) {
  const uaPub = unb64u(sub.p256dh), auth = unb64u(sub.auth);
  const kp = await crypto.subtle.generateKey({ name: "ECDH", namedCurve: "P-256" }, true, ["deriveBits"]);
  const asPub = new Uint8Array(await crypto.subtle.exportKey("raw", kp.publicKey));
  const uaKey = await crypto.subtle.importKey("raw", uaPub, { name: "ECDH", namedCurve: "P-256" }, false, []);
  const shared = new Uint8Array(await crypto.subtle.deriveBits({ name: "ECDH", public: uaKey }, kp.privateKey, 256));
  const ikm = await hkdf(auth, shared, cat(enc.encode("WebPush: info\0"), uaPub, asPub), 32);
  const salt = crypto.getRandomValues(new Uint8Array(16));
  const cek = await hkdf(salt, ikm, enc.encode("Content-Encoding: aes128gcm\0"), 16);
  const nonce = await hkdf(salt, ikm, enc.encode("Content-Encoding: nonce\0"), 12);
  const data = typeof plaintext === "string" ? enc.encode(plaintext) : plaintext;
  const rec = cat(data, new Uint8Array([2])); // 1つきりの記録の終わりのしるし
  const key = await crypto.subtle.importKey("raw", cek, "AES-GCM", false, ["encrypt"]);
  const ct = new Uint8Array(await crypto.subtle.encrypt({ name: "AES-GCM", iv: nonce }, key, rec));
  const head = new Uint8Array(21);
  head.set(salt, 0);
  new DataView(head.buffer).setUint32(16, 4096);
  head[20] = asPub.length;
  return cat(head, asPub, ct);
}

// 1通送る。戻り値：{ ok, gone（宛先が無くなった）, status }
export async function sendPush(v, contact, sub, msg, { ttl = 3600, urgency = "high", topic } = {}) {
  if (!okEndpoint(sub.endpoint)) return { ok: false, gone: true, status: 0 };
  const body = await encrypt(sub, JSON.stringify(msg));
  const h = {
    authorization: await vapidHeader(v, sub.endpoint, contact),
    "content-encoding": "aes128gcm",
    "content-type": "application/octet-stream",
    ttl: String(Math.max(0, Math.min(86400, Math.floor(ttl)))),
    urgency,
  };
  if (topic) h.topic = String(topic).replace(/[^A-Za-z0-9_-]/g, "").slice(0, 32);
  try {
    const r = await fetch(sub.endpoint, { method: "POST", headers: h, body });
    return { ok: r.status >= 200 && r.status < 300, gone: r.status === 404 || r.status === 410, status: r.status };
  } catch (e) {
    return { ok: false, gone: false, status: -1 };
  }
}

// 端末で動く小さなプログラム（Service Worker）。通知を受けて表示し、押されたらサイトを開くだけ。ページの読み込みには関わらない
export const SW_JS = `// 競艇予想：通知を表示するだけの Service Worker（ページの読み込みには関わらない）
self.addEventListener("install",()=>self.skipWaiting());
self.addEventListener("activate",e=>e.waitUntil(self.clients.claim()));
self.addEventListener("push",e=>{let d={};try{d=e.data?e.data.json():{}}catch(x){d={body:e.data?e.data.text():""}}
 const u=typeof d.url==="string"&&d.url.startsWith("/")&&!d.url.startsWith("//")?d.url:"/";
 e.waitUntil(self.registration.showNotification(d.title||"競艇予想",{body:d.body||"",tag:d.tag||undefined,renotify:!!d.tag,icon:"/icon-192.png",badge:"/icon-192.png",data:{url:u}}))});
self.addEventListener("notificationclick",e=>{e.notification.close();const u=(e.notification.data&&e.notification.data.url)||"/";
 e.waitUntil((async()=>{const all=await self.clients.matchAll({type:"window",includeUncontrolled:true});
  for(const c of all){if(new URL(c.url).origin===self.location.origin&&"focus" in c){try{await c.navigate(u)}catch(x){}return c.focus()}}
  return self.clients.openWindow(u)})())});
`;
