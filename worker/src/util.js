// 小さな道具（どこからでも使う）

export const enc = new TextEncoder();
export const dec = new TextDecoder();

export function b64u(buf) {
  const b = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  let s = "";
  for (let i = 0; i < b.length; i++) s += String.fromCharCode(b[i]);
  return btoa(s).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export function unb64u(str) {
  const s = str.replace(/-/g, "+").replace(/_/g, "/");
  const bin = atob(s + "===".slice((s.length + 3) % 4));
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export function randBytes(n) {
  const b = new Uint8Array(n);
  crypto.getRandomValues(b);
  return b;
}

export function randId(n = 18) {
  return b64u(randBytes(n));
}

// 読み間違えにくい文字だけの予備コード（例：K7QF-2M9X-HD4R）
const SAFE = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ";
export function recoveryCode() {
  const b = randBytes(12);
  let s = "";
  for (let i = 0; i < 12; i++) {
    s += SAFE[b[i] % 32];
    if (i === 3 || i === 7) s += "-";
  }
  return s;
}
export function normCode(s) {
  return String(s || "").toUpperCase().replace(/[^0-9A-Z]/g, "");
}

export async function sha256(data) {
  const d = typeof data === "string" ? enc.encode(data) : data;
  return new Uint8Array(await crypto.subtle.digest("SHA-256", d));
}
export async function sha256hex(data) {
  return [...(await sha256(data))].map((x) => x.toString(16).padStart(2, "0")).join("");
}

// 長さが違っても時間が変わらない比べ方
export function sameBytes(a, b) {
  if (a.length !== b.length) return false;
  let r = 0;
  for (let i = 0; i < a.length; i++) r |= a[i] ^ b[i];
  return r === 0;
}
export async function sameText(a, b) {
  return sameBytes(await sha256(String(a)), await sha256(String(b)));
}

// パスワードの保存用（PBKDF2-SHA256。Workers の上限 100,000 回）
export async function hashPassword(pw, saltB64) {
  const salt = saltB64 ? unb64u(saltB64) : randBytes(16);
  const key = await crypto.subtle.importKey("raw", enc.encode(pw), "PBKDF2", false, ["deriveBits"]);
  const bits = await crypto.subtle.deriveBits({ name: "PBKDF2", hash: "SHA-256", salt, iterations: 100000 }, key, 256);
  return { salt: b64u(salt), hash: b64u(bits) };
}
export async function checkPassword(pw, rec) {
  if (!rec) return false;
  const h = await hashPassword(pw, rec.salt);
  return sameBytes(unb64u(h.hash), unb64u(rec.hash));
}

export async function hmacKey(raw) {
  return crypto.subtle.importKey("raw", raw, { name: "HMAC", hash: "SHA-256" }, false, ["sign", "verify"]);
}

export function json(obj, status = 200, headers = {}) {
  return new Response(JSON.stringify(obj), {
    status,
    headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store", ...headers },
  });
}

export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

// 端末の名前が無いときに、ブラウザの情報からざっくり名付ける
export function guessDevice(ua) {
  ua = ua || "";
  const os = /iPhone/.test(ua) ? "iPhone" : /iPad/.test(ua) ? "iPad" : /Android/.test(ua) ? "Android" : /Mac OS X/.test(ua) ? "Mac" : /Windows/.test(ua) ? "Windows" : "端末";
  const br = /Edg\//.test(ua) ? "Edge" : /CriOS|Chrome\//.test(ua) ? "Chrome" : /FxiOS|Firefox\//.test(ua) ? "Firefox" : /Safari\//.test(ua) ? "Safari" : "";
  return br ? `${os}・${br}` : os;
}
