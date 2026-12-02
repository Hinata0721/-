// 認証アプリの6桁コード（TOTP・RFC 6238。30秒ごと・SHA-1・6桁＝ほぼすべての認証アプリと同じ設定）
import { randBytes } from "./util.js";

const B32 = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

export function newTotpSecret() {
  const b = randBytes(20);
  let bits = "", out = "";
  for (const x of b) bits += x.toString(2).padStart(8, "0");
  for (let i = 0; i + 5 <= bits.length; i += 5) out += B32[parseInt(bits.slice(i, i + 5), 2)];
  return out; // 32文字
}

function b32decode(s) {
  let bits = "";
  for (const c of s.replace(/=+$/, "").toUpperCase()) {
    const v = B32.indexOf(c);
    if (v < 0) continue;
    bits += v.toString(2).padStart(5, "0");
  }
  const out = new Uint8Array(Math.floor(bits.length / 8));
  for (let i = 0; i < out.length; i++) out[i] = parseInt(bits.slice(i * 8, i * 8 + 8), 2);
  return out;
}

async function codeAt(secret, counter) {
  const key = await crypto.subtle.importKey("raw", b32decode(secret), { name: "HMAC", hash: "SHA-1" }, false, ["sign"]);
  const msg = new Uint8Array(8);
  let c = counter;
  for (let i = 7; i >= 0; i--) { msg[i] = c & 0xff; c = Math.floor(c / 256); }
  const h = new Uint8Array(await crypto.subtle.sign("HMAC", key, msg));
  const o = h[19] & 0xf;
  const n = ((h[o] & 0x7f) << 24) | (h[o + 1] << 16) | (h[o + 2] << 8) | h[o + 3];
  return String(n % 1000000).padStart(6, "0");
}

// 前後30秒のずれまで受け付ける。同じコードの使い回しを防ぐため、使えた番号（counter）を返す
export async function checkTotp(secret, code, lastUsed = -1, now = Date.now()) {
  code = String(code || "").replace(/\D/g, "");
  if (code.length !== 6) return null;
  const t = Math.floor(now / 1000 / 30);
  for (const d of [0, -1, 1]) {
    const ctr = t + d;
    if (ctr <= lastUsed) continue;
    if ((await codeAt(secret, ctr)) === code) return ctr;
  }
  return null;
}

export function totpUri(secret, label) {
  return `otpauth://totp/${encodeURIComponent(label)}?secret=${secret}&issuer=${encodeURIComponent("競艇3連単予想")}&algorithm=SHA1&digits=6&period=30`;
}

export { codeAt as _codeAt };
