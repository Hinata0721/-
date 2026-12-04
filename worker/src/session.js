// ログイン中のしるし（Cookie）。中身は「どの端末の鍵で・いつ入ったか」だけで、HMAC の署名付き。
// 署名の鍵はサーバー（Durable Object）の中で作って保管し、外には出さない。
import { b64u, unb64u, enc, dec, hmacKey } from "./util.js";

export const SESSION_COOKIE = "__Host-s";
export const ADMIN_COOKIE = "__Host-a";
export const APPLY_COOKIE = "__Host-p";   // 利用の申請をした端末のしるし（どの申請か、だけ）。申請の状態を見る・許可の通知を受けるのに使う
export const IDLE_SEC = 30 * 60;          // 30分離れたら次は Face ID
export const MAX_SEC = 12 * 60 * 60;      // 開きっぱなしでも12時間で入り直し
export const REFRESH_SEC = 5 * 60;        // 5分ごとに「まだ有効な端末か」をサーバーで確かめ直す
export const ADMIN_SEC = 10 * 60;         // 管理ページは10分で入り直し
export const APPLY_SEC = 30 * 24 * 60 * 60; // 申請のしるしは30日
// 利用規約の版。規約を改定したらこの日付を変える → 利用者は次に開いたとき、もう一度「同意」を押す画面になる
export const TERMS_VER = "2026-12-04";

let cachedKey = null;
let cachedRaw = null;

export async function keyFrom(raw) {
  if (cachedRaw && cachedRaw === raw) return cachedKey;
  cachedKey = await hmacKey(unb64u(raw));
  cachedRaw = raw;
  return cachedKey;
}

export async function sign(key, kind, payload) {
  const body = b64u(enc.encode(JSON.stringify({ k: kind, ...payload })));
  const sig = new Uint8Array(await crypto.subtle.sign("HMAC", key, enc.encode(body)));
  return body + "." + b64u(sig);
}

export async function verify(key, kind, token) {
  if (!token || typeof token !== "string") return null;
  const i = token.indexOf(".");
  if (i < 1) return null;
  const body = token.slice(0, i);
  let sig;
  try { sig = unb64u(token.slice(i + 1)); } catch { return null; }
  const ok = await crypto.subtle.verify("HMAC", key, sig, enc.encode(body));
  if (!ok) return null;
  try {
    const p = JSON.parse(dec.decode(unb64u(body)));
    return p.k === kind ? p : null;
  } catch { return null; }
}

export function readCookie(req, name) {
  const h = req.headers.get("cookie") || "";
  for (const part of h.split(/;\s*/)) {
    const j = part.indexOf("=");
    if (j > 0 && part.slice(0, j) === name) return part.slice(j + 1);
  }
  return null;
}

export function setCookie(name, value, maxAge, path = "/", sameSite = "Lax") {
  return `${name}=${value}; Path=${path}; Max-Age=${maxAge}; HttpOnly; Secure; SameSite=${sameSite}`;
}
export function clearCookie(name, path = "/", sameSite = "Lax") {
  return `${name}=; Path=${path}; Max-Age=0; HttpOnly; Secure; SameSite=${sameSite}`;
}

export function nowSec() {
  return Math.floor(Date.now() / 1000);
}

// 期限内か（30分の空き・12時間の上限）
export function fresh(p, now = nowSec()) {
  return p && now - p.l < IDLE_SEC && now - p.i < MAX_SEC;
}
