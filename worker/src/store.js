// 鍵の中身を持つ場所（Cloudflare Durable Object・SQLite）。登録した端末の公開鍵、利用の申請（名前・ニックネーム）、
// 認証アプリの秘密、予備コードの照合用の値、通知の宛先、記録（90日）をここだけに置く。
// 2026-12-04：共通パスワードをやめて招待制に（申請 → 持ち主が管理ページで許可・断る）。通知（Web Push）を追加
import { DurableObject } from "cloudflare:workers";
import {
  generateRegistrationOptions, verifyRegistrationResponse,
  generateAuthenticationOptions, verifyAuthenticationResponse,
} from "@simplewebauthn/server";
import qrcode from "qrcode-generator";
import {
  b64u, unb64u, randBytes, randId, recoveryCode, normCode, sha256hex, sameText,
  json, guessDevice,
} from "./util.js";
import { newTotpSecret, checkTotp, totpUri } from "./totp.js";
import {
  SESSION_COOKIE, ADMIN_COOKIE, APPLY_COOKIE, APPLY_SEC, TERMS_VER, ADMIN_SEC, IDLE_SEC, keyFrom, sign, verify, readCookie, setCookie, clearCookie, nowSec, fresh,
} from "./session.js";
import { setupPage, adminPage, notFoundPage, notifyPage, pageCSP } from "./ui.js";
import { newVapid, sendPush, cleanSub } from "./push.js";

const RP_NAME = "競艇3連単予想";
const DEVICE_DAYS = 365;               // 利用者の端末の登録は1年
const LOG_DAYS = 90;                   // 記録は90日
const DAY = 86400000;
const MIN = 60000;
const REQ_DAYS = 14;                   // 申請は14日たっても決めなければ取り消し
const INVITE_MINUTES = 30;
const MAX_ACTIVE_INVITES = 5;
const INVITE_TOKEN = /^[A-Za-z0-9_-]{43}$/;
const INVITE_INVALID = "招待リンクの期限が切れたか、すでに使われています。持ち主に新しいリンクを頼んでください。";
const MAX_PENDING = 30;                // 同時に待てる申請の数
const SUBS_PER_DEVICE = 5;             // 1端末あたりの通知の宛先の数
const KINDS = { o: ["rec", "dl", "req"], u: ["rec", "dl"], p: ["approval"] };

export class AuthStore extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    this.storage = ctx.storage;
    this.sql = ctx.storage.sql;
    ctx.blockConcurrencyWhile(async () => this.migrate());
  }

  migrate() {
    this.sql.exec(`
      CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT);
      CREATE TABLE IF NOT EXISTS creds (
        id TEXT PRIMARY KEY, role TEXT NOT NULL, name TEXT, pubkey TEXT NOT NULL, counter INTEGER NOT NULL DEFAULT 0,
        transports TEXT, created INTEGER NOT NULL, expires INTEGER, last_seen INTEGER, revoked INTEGER, pending INTEGER NOT NULL DEFAULT 0);
      CREATE TABLE IF NOT EXISTS chal (id TEXT PRIMARY KEY, kind TEXT NOT NULL, challenge TEXT NOT NULL, data TEXT, exp INTEGER NOT NULL);
      CREATE TABLE IF NOT EXISTS rl (k TEXT PRIMARY KEY, n INTEGER NOT NULL, reset INTEGER NOT NULL);
      CREATE TABLE IF NOT EXISTS codes (h TEXT PRIMARY KEY, used INTEGER);
      CREATE TABLE IF NOT EXISTS invites (h TEXT PRIMARY KEY, exp INTEGER NOT NULL, epoch INTEGER NOT NULL);
      CREATE TABLE IF NOT EXISTS logs (ts INTEGER NOT NULL, kind TEXT NOT NULL, ok INTEGER NOT NULL, text TEXT, dev TEXT, where_ TEXT);
      CREATE INDEX IF NOT EXISTS logs_ts ON logs(ts);
      CREATE TABLE IF NOT EXISTS reqs (cred TEXT PRIMARY KEY, name TEXT NOT NULL, created INTEGER NOT NULL, status TEXT NOT NULL,
        decided INTEGER, dev TEXT, where_ TEXT);
      CREATE TABLE IF NOT EXISTS subs (endpoint TEXT PRIMARY KEY, cred TEXT NOT NULL, p256dh TEXT NOT NULL, auth TEXT NOT NULL,
        kinds TEXT NOT NULL, created INTEGER NOT NULL, dev TEXT, last_ok INTEGER, fails INTEGER NOT NULL DEFAULT 0);
      CREATE INDEX IF NOT EXISTS subs_cred ON subs(cred);
      CREATE TABLE IF NOT EXISTS agree (cred TEXT PRIMARY KEY, ver TEXT NOT NULL, ts INTEGER NOT NULL, adult INTEGER NOT NULL DEFAULT 0);
    `);
  }

  // ---------- 小さな道具 ----------
  get(k) { const r = this.sql.exec("SELECT v FROM kv WHERE k=?", k).toArray(); return r.length ? JSON.parse(r[0].v) : null; }
  set(k, v) { this.sql.exec("INSERT INTO kv(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", k, JSON.stringify(v)); }
  del(k) { this.sql.exec("DELETE FROM kv WHERE k=?", k); }

  sessionKeyRaw() {
    let k = this.get("hmac");
    if (!k) { k = b64u(randBytes(32)); this.set("hmac", k); }
    return k;
  }
  epoch() { return this.get("epoch") || 1; }
  lockdown() { return !!this.get("lockdown"); }
  ownerReady() { return !!this.get("owner_done"); }

  log(kind, ok, text, meta = {}) {
    this.sql.exec("INSERT INTO logs(ts,kind,ok,text,dev,where_) VALUES(?,?,?,?,?,?)", Date.now(), kind, ok ? 1 : 0, text, meta.dev || null, meta.where || null);
    if (Math.random() < 0.05) this.sql.exec("DELETE FROM logs WHERE ts<?", Date.now() - LOG_DAYS * DAY);
  }

  // 回数の上限（窓の中で limit 回まで）。超えたら false
  // 考えて答えるAIの、その日（世界標準時）に使った量。足すと上限を超える時は足さずに -1。質問や答えは残さない
  aiUse(day, add, max) {
    const a = this.get("ai_use"), n = a && a.d === day ? a.n : 0;
    if (add > 0 && n + add > max) return -1;
    const v = Math.max(0, n + add); this.set("ai_use", { d: day, n: v }); return v;
  }
  hit(key, limit, windowMs) {
    const now = Date.now();
    this.sql.exec("DELETE FROM rl WHERE reset<?", now); // 期限の過ぎた数え（IPアドレスを含む）は残さない
    const r = this.sql.exec("SELECT n,reset FROM rl WHERE k=?", key).toArray()[0];
    if (!r || r.reset < now) { this.sql.exec("INSERT INTO rl(k,n,reset) VALUES(?,1,?) ON CONFLICT(k) DO UPDATE SET n=1,reset=excluded.reset", key, now + windowMs); return true; }
    if (r.n >= limit) return false;
    this.sql.exec("UPDATE rl SET n=n+1 WHERE k=?", key);
    return true;
  }
  blocked(key, limit) {
    const r = this.sql.exec("SELECT n,reset FROM rl WHERE k=?", key).toArray()[0];
    return !!(r && r.reset >= Date.now() && r.n >= limit);
  }

  newChal(kind, challenge, data, ttlMs = 5 * 60000) {
    const now = Date.now();
    this.sql.exec("DELETE FROM chal WHERE exp<?", now);
    const n = this.sql.exec("SELECT COUNT(*) AS n FROM chal").one().n;
    if (n > 2000) throw new Error("busy");
    const id = randId();
    this.sql.exec("INSERT INTO chal(id,kind,challenge,data,exp) VALUES(?,?,?,?,?)", id, kind, challenge, JSON.stringify(data || {}), now + ttlMs);
    return id;
  }
  takeChal(id, kind) {
    if (typeof id !== "string") return null;
    const r = this.sql.exec("SELECT * FROM chal WHERE id=?", id).toArray()[0];
    if (!r) return null;
    this.sql.exec("DELETE FROM chal WHERE id=?", id);
    if (r.kind !== kind || r.exp < Date.now()) return null;
    return { challenge: r.challenge, data: JSON.parse(r.data || "{}") };
  }

  cred(id) { return this.sql.exec("SELECT * FROM creds WHERE id=?", id).toArray()[0] || null; }
  activeCreds(role) {
    return this.sql.exec("SELECT * FROM creds WHERE role=? AND revoked IS NULL AND pending=0", role).toArray();
  }
  usable(c, now = Date.now()) {
    return c && !c.revoked && !c.pending && (!c.expires || c.expires > now);
  }

  // ---------- Worker から呼ばれる（RPC） ----------
  async hmacRaw() { return this.sessionKeyRaw(); }

  // ログイン中のしるしが今も有効か（端末を外した・全員ログアウト・止めている、を反映）
  async check(credId, role, epoch) {
    if (epoch !== this.epoch()) return { ok: false };
    if (this.lockdown() && role !== "o") return { ok: false, lockdown: true };
    const c = this.cred(credId);
    if (!this.usable(c) || c.role !== role) return { ok: false };
    if (!c.last_seen || Date.now() - c.last_seen > 10 * 60000) this.sql.exec("UPDATE creds SET last_seen=? WHERE id=?", Date.now(), credId);
    return { ok: true, admin: role === "o" ? this.get("admin_path") : null, agreed: this.agreed(c) };
  }

  // 利用規約に同意ずみか（持ち主はいらない）。規約の版が変わったら、もう一度同意してもらう
  agreed(c) {
    if (!c || c.role === "o") return true;
    const r = this.sql.exec("SELECT ver FROM agree WHERE cred=?", c.id).toArray()[0];
    return !!r && r.ver === TERMS_VER;
  }

  async agree(ctx) {
    const key = await keyFrom(this.sessionKeyRaw());
    const p = await verify(key, "s", readCookie(ctx.req, SESSION_COOKIE));
    const r = fresh(p) ? await this.check(p.c, p.r, p.e) : { ok: false };
    if (!r.ok) return json({ error: "時間がたったので、ページを開き直して Face ID で開いてください。" }, 401);
    if (ctx.body.terms !== true || ctx.body.adult !== true) return json({ error: "2つとも確かめてから押してください。" }, 400);
    const c = this.cred(p.c);
    // 初めての同意か（規約の改定で同意し直す人は false）。初めての人には、開いたあと使い方の案内を出す（2026-12-06）
    const first = this.sql.exec("SELECT 1 FROM agree WHERE cred=?", c.id).toArray().length === 0;
    this.sql.exec("INSERT INTO agree(cred,ver,ts,adult) VALUES(?,?,?,1) ON CONFLICT(cred) DO UPDATE SET ver=excluded.ver, ts=excluded.ts, adult=1", c.id, TERMS_VER, Date.now());
    this.log("agree", true, `利用規約に同意（${c.name}・${TERMS_VER}版）`, ctx.meta);
    return json({ ok: true, first }, 200, { "set-cookie": await this.sessionCookie(c) });
  }

  async status() {
    return { ready: this.ownerReady(), lockdown: this.lockdown() };
  }

  // ---------- /_auth/* の受け口 ----------
  async fetch(req) {
    try {
      return await this.route(req);
    } catch (e) {
      console.log("auth error", e && e.stack || e);
      return json({ error: "うまくいきませんでした。もう一度お試しください。" }, 500);
    }
  }

  async route(req) {
    const url = new URL(req.url);
    const p = url.pathname;
    const meta = { dev: guessDevice(req.headers.get("user-agent")), where: req.headers.get("x-where") || "" };
    const ip = req.headers.get("x-ip") || "?";
    const ctx = { req, url, ip, meta, rpID: url.hostname, origin: url.origin };
    if (this.get("site_origin") !== url.origin && /\.workers\.dev$/.test(url.hostname)) this.set("site_origin", url.origin); // 通知の送り主として名乗るアドレス

    if (req.method === "POST") {
      // ほかのサイトから送られた要求は受け付けない
      const o = req.headers.get("origin"), sfs = req.headers.get("sec-fetch-site");
      if (o ? o !== url.origin : sfs && sfs !== "same-origin") return json({ error: "forbidden" }, 403);
      if (!(req.headers.get("content-type") || "").startsWith("application/json")) return json({ error: "bad" }, 400);
      let body = {};
      try { body = await req.json(); } catch { return json({ error: "bad" }, 400); }
      if (body === null || typeof body !== "object") return json({ error: "bad" }, 400);
      ctx.body = body;
    }

    if (req.method === "GET" && p === "/_auth/notify") return this.html(notifyPage);
    if (req.method === "GET" && (p === "/_auth/setup" || p === "/_auth/recover")) {
      if (p === "/_auth/setup" && this.ownerReady()) return this.notFound();
      if (p === "/_auth/recover" && !this.ownerReady()) return this.notFound();
      return this.html(setupPage, p === "/_auth/recover" ? "recover" : "setup");
    }
    if (req.method === "POST") {
      switch (p) {
        case "/_auth/login/options": return this.loginOptions(ctx);
        case "/_auth/login": return this.login(ctx);
        case "/_auth/password":
        case "/_auth/register":
          // 2026-12-04 から共通パスワードはやめて招待制（申請 → 持ち主が許可）
          return json({ error: "パスワードでの登録は終わりました。ページを開き直して「この端末で初めて開く」から申請してください。" }, 410);
        case "/_auth/apply/options": return this.applyOptions(ctx);
        case "/_auth/apply": return this.apply(ctx);
        case "/_auth/apply/status": return this.applyStatus(ctx);
        case "/_auth/agree": return this.agree(ctx);
        case "/_auth/push/state": return this.pushState(ctx);
        case "/_auth/push/sub": return this.pushSub(ctx);
        case "/_auth/push/unsub": return this.pushUnsub(ctx);
        case "/_auth/push/test": return this.pushTest(ctx);
        case "/_auth/logout": return json({ ok: true }, 200, { "set-cookie": clearCookie(SESSION_COOKIE) });
        case "/_auth/setup/code": return this.setupCode(ctx, "setup");
        case "/_auth/recover/code": return this.setupCode(ctx, "recover");
        case "/_auth/setup/passkey": return this.setupPasskey(ctx, "setup");
        case "/_auth/recover/passkey": return this.setupPasskey(ctx, "recover");
        case "/_auth/owner/totp": return this.ownerTotp(ctx);
        case "/_auth/owner/finish": return this.ownerFinish(ctx);
      }
    }
    // 管理ページ：/_auth/a/<持ち主しか知らない文字列>
    const m = p.match(/^\/_auth\/a\/([A-Za-z0-9_-]{20,64})(\/.*)?$/);
    if (m) {
      const ap = this.get("admin_path");
      if (!ap || !(await sameText(m[1], ap))) return this.notFound();
      ctx.base = `/_auth/a/${ap}`;
      const sub = m[2] || "";
      if (req.method === "GET" && sub === "") return this.html(adminPage, ctx.base);
      if (req.method === "POST") {
        switch (sub) {
          case "/login/options": return this.adminLoginOptions(ctx);
          case "/login": return this.adminLogin(ctx);
          case "/logout": return json({ ok: true }, 200, { "set-cookie": clearCookie(ADMIN_COOKIE, "/", "Strict") });
          case "/data": return this.adminData(ctx);
          case "/act/options": return this.actOptions(ctx);
          case "/act": return this.act(ctx);
        }
      }
    }
    return this.notFound();
  }

  html(fn, arg) {
    const nonce = b64u(randBytes(16));
    return new Response(fn(nonce, arg), {
      headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-store", "content-security-policy": pageCSP(nonce) },
    });
  }
  notFound() {
    return new Response(notFoundPage(), { status: 404, headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-store" } });
  }

  async sessionCookie(c) {
    const key = await keyFrom(this.sessionKeyRaw());
    const now = nowSec();
    const tok = await sign(key, "s", { c: c.id, r: c.role, e: this.epoch(), i: now, l: now, g: this.agreed(c) ? TERMS_VER : 0 });
    return setCookie(SESSION_COOKIE, tok, IDLE_SEC);
  }

  // ---------- ふだんのログイン（Face ID） ----------
  async loginOptions({ rpID, ip }) {
    if (!this.hit("lo:" + ip, 60, 10 * 60000)) return json({ error: "回数が多すぎます。少し待ってください。" }, 429);
    const options = await generateAuthenticationOptions({ rpID, userVerification: "required", timeout: 120000 });
    const cid = this.newChal("login", options.challenge);
    return json({ cid, options });
  }

  async verifyAssertion(ctx, chal, allowRoles, allowPending = false) {
    const resp = ctx.body.response;
    if (!resp || typeof resp.id !== "string") return { err: "bad" };
    const c = this.cred(resp.id);
    const waiting = allowPending && c && c.role === "u" && c.pending === 1 && !c.revoked;
    if (!waiting && (!this.usable(c) || !allowRoles.includes(c.role))) return { err: "unknown", c };
    let v;
    try {
      v = await verifyAuthenticationResponse({
        response: resp, expectedChallenge: chal.challenge, expectedOrigin: ctx.origin, expectedRPID: ctx.rpID,
        credential: { id: c.id, publicKey: unb64u(c.pubkey), counter: c.counter, transports: c.transports ? JSON.parse(c.transports) : undefined },
        requireUserVerification: true,
      });
    } catch (e) { return { err: "verify", c }; }
    if (!v.verified) return { err: "verify", c };
    this.sql.exec("UPDATE creds SET counter=?, last_seen=? WHERE id=?", v.authenticationInfo.newCounter, Date.now(), c.id);
    return { c };
  }

  async login(ctx) {
    const { ip, meta } = ctx;
    if (this.blocked("lf:" + ip, 10)) return json({ error: "失敗が続いたので、15分ほど待ってからお試しください。" }, 429);
    const chal = this.takeChal(ctx.body.cid, "login");
    if (!chal) return json({ error: "時間切れです。もう一度押してください。" }, 400);
    const r = await this.verifyAssertion(ctx, chal, ["u", "o"], true);
    if (!r.err && r.c.pending === 1) {
      // 申請中の端末：Face ID は本人だったので、申請のしるしを渡して「申請中」の画面を出す（ホーム画面のアプリから通知を受け取れるように）
      const q = this.reqOf(r.c.id);
      this.log("login", false, `申請中の端末で開こうとした（${r.c.name}）`, meta);
      return json({ error: "申請中です。ひなっちが許可すると開けるようになります。", pending: true, name: q ? q.name : r.c.name }, 403,
        { "set-cookie": await this.applyCookie(r.c.id) });
    }
    if (r.err) {
      if (r.c && r.c.role === "u" && r.c.pending === 1 && r.c.revoked) {
        this.log("login", false, `通らなかった申請の端末で開こうとした（${r.c.name}）`, meta);
        return json({ error: "この端末の申請は通りませんでした。" }, 403);
      }
      this.hit("lf:" + ip, 10, 15 * 60000);
      this.log("login", false, r.err === "unknown" ? "知らない鍵・外した端末・期限切れの端末で開こうとした" : "Face ID の確認に失敗", meta);
      return json({ error: r.err === "unknown" ? "この端末の登録が見つかりません（外されたか、1年の期限が切れました）。「この端末で初めて開く」から申請し直してください。" : "確認できませんでした。もう一度お試しください。" }, 403);
    }
    if (this.lockdown() && r.c.role !== "o") { this.log("login", false, `止めている間に開こうとした（${r.c.name}）`, meta); return json({ error: "ただいま一時的に止めています。" }, 403); }
    this.log("login", true, `開いた（${r.c.name}）`, meta);
    return json({ ok: true }, 200, { "set-cookie": await this.sessionCookie(r.c) });
  }

  // ---------- 初めての端末：名前で申請 → Face ID 登録（申請中）→ 持ち主が許可 ----------
  expireReqs() {
    const old = Date.now() - REQ_DAYS * DAY;
    const rows = this.sql.exec("SELECT cred FROM reqs WHERE status='pending' AND created<?", old).toArray();
    for (const r of rows) {
      this.sql.exec("UPDATE reqs SET status='expired', decided=? WHERE cred=?", Date.now(), r.cred);
      this.sql.exec("UPDATE creds SET revoked=? WHERE id=? AND pending=1", Date.now(), r.cred);
      this.sql.exec("DELETE FROM subs WHERE cred=?", r.cred);
    }
    // 決まってから90日たった申請の記録は消す（端末の行は残す）
    this.sql.exec("DELETE FROM reqs WHERE status<>'pending' AND decided<?", Date.now() - LOG_DAYS * DAY);
  }
  reqOf(credId) { return this.sql.exec("SELECT * FROM reqs WHERE cred=?", credId).toArray()[0] || null; }

  async applyCookie(credId) {
    const key = await keyFrom(this.sessionKeyRaw());
    return setCookie(APPLY_COOKIE, await sign(key, "p", { c: credId, x: nowSec() + APPLY_SEC }), APPLY_SEC);
  }
  async applicant(req) {
    const key = await keyFrom(this.sessionKeyRaw());
    const p = await verify(key, "p", readCookie(req, APPLY_COOKIE));
    if (!p || p.x < nowSec() || typeof p.c !== "string") return null;
    const q = this.reqOf(p.c);
    return q ? { cred: p.c, req: q } : null;
  }

  async applyOptions(ctx) {
    const { ip, meta, rpID } = ctx;
    if (!this.ownerReady()) return json({ error: "ただいま準備中です。" }, 503);
    if (this.lockdown()) return json({ error: "ただいま一時的に止めています。" }, 403);
    const name = cleanName(ctx.body.name);
    if (!name) return json({ error: "名前かニックネームを入れてください（20文字まで）。" }, 400);
    this.expireReqs();
    const waiting = this.sql.exec("SELECT COUNT(*) AS n FROM reqs WHERE status='pending'").one().n;
    if (waiting >= MAX_PENDING) return json({ error: "申請が混み合っています。しばらくしてからお試しください。" }, 429);
    let invite = null;
    if (Object.hasOwn(ctx.body, "invite")) {
      const token = ctx.body.invite;
      if (typeof token !== "string" || !INVITE_TOKEN.test(token)) return json({ error: INVITE_INVALID }, 410);
      invite = await sha256hex("invite|" + token);
      if (!this.sql.exec("SELECT 1 FROM invites WHERE h=? AND exp>? AND epoch=?", invite, Date.now(), this.epoch()).toArray().length)
        return json({ error: INVITE_INVALID }, 410);
      // 招待リンクを持つ人だけの別枠。通常の申請制限は変えない。
      if (!this.hit("invite:" + invite, 10, INVITE_MINUTES * MIN))
        return json({ error: "この招待リンクの試行回数が上限に達しました。新しいリンクを頼んでください。" }, 429);
    } else if (!this.hit("ap:" + ip, 3, 60 * MIN) || !this.hit("apall", 20, 60 * MIN)) {
      this.log("apply", false, "申請の回数が多いため止めた", meta);
      return json({ error: "申請が続いたので、しばらく待ってからお試しください。" }, 429);
    }
    const options = await generateRegistrationOptions({
      rpName: RP_NAME, rpID, userName: name, userDisplayName: name, userID: randBytes(16), attestationType: "none", timeout: 180000,
      authenticatorSelection: { residentKey: "required", userVerification: "required" },
      supportedAlgorithmIDs: [-7, -257],
    });
    const cid = this.newChal("apply", options.challenge, { name, invite }, 10 * MIN);
    return json({ cid, options });
  }

  async apply(ctx) {
    const { meta } = ctx;
    const chal = this.takeChal(ctx.body.cid, "apply");
    if (!chal) return json({ error: "時間切れです。名前の入力からやり直してください。" }, 400);
    if (this.lockdown()) return json({ error: "ただいま一時的に止めています。" }, 403);
    const cr = await this.verifyRegistration(ctx, chal);
    if (!cr) { this.log("apply", false, "申請：Face ID の登録に失敗", meta); return json({ error: "登録できませんでした。" }, 400); }
    const { name, invite } = chal.data;
    // 検証後に再確認。リンクの消費と承認待ちの作成は同じトランザクション。
    const result = this.storage.transactionSync(() => {
      if (this.lockdown()) return { status: 403, error: "ただいま一時的に止めています。" };
      if (this.sql.exec("SELECT COUNT(*) AS n FROM reqs WHERE status='pending'").one().n >= MAX_PENDING)
        return { status: 429, error: "申請が混み合っています。しばらくしてからお試しください。" };
      if (this.cred(cr.id)) return { status: 400, error: "この端末はすでに登録されています。" };
      if (invite && this.sql.exec("DELETE FROM invites WHERE h=? AND exp>? AND epoch=?", invite, Date.now(), this.epoch()).rowsWritten !== 1)
        return { status: 410, error: INVITE_INVALID };
      const c = this.saveCred(cr, "u", name, 1);
      this.sql.exec("INSERT INTO reqs(cred,name,created,status,dev,where_) VALUES(?,?,?,?,?,?)", c.id, name, Date.now(), "pending", meta.dev, meta.where || null);
      this.log("apply", true, invite ? `招待リンクからの利用申請（${name}）` : `利用の申請（${name}）`, meta);
      return { id: c.id };
    });
    if (result.error) return json({ error: result.error }, result.status);
    // 持ち主へ「新しい申請」の通知
    await this.notifyOwnerOfRequest(name).catch((e) => console.log("push req", e && e.message));
    return json({ ok: true, name }, 200, { "set-cookie": await this.applyCookie(result.id) });
  }

  async applyStatus(ctx) {
    const a = await this.applicant(ctx.req);
    if (!a) return json({ state: null });
    const c = this.cred(a.cred);
    let state = a.req.status;
    if (state === "approved" && !this.usable(c)) state = "removed";
    return json({ state, name: a.req.name });
  }

  async verifyRegistration(ctx, chal) {
    const resp = ctx.body.response;
    if (!resp || typeof resp.id !== "string") return null;
    let v;
    try {
      v = await verifyRegistrationResponse({ response: resp, expectedChallenge: chal.challenge, expectedOrigin: ctx.origin, expectedRPID: ctx.rpID, requireUserVerification: true });
    } catch (e) { return null; }
    if (!v.verified) return null;
    const cr = v.registrationInfo.credential;
    if (this.cred(cr.id)) return null;
    return cr;
  }

  saveCred(cr, role, name, pending = 0) {
    const now = Date.now();
    this.sql.exec(
      "INSERT INTO creds(id,role,name,pubkey,counter,transports,created,expires,last_seen,pending) VALUES(?,?,?,?,?,?,?,?,?,?)",
      cr.id, role, name, b64u(cr.publicKey), cr.counter || 0, JSON.stringify(cr.transports || []), now,
      role === "u" ? now + DEVICE_DAYS * DAY : null, now, pending,
    );
    return this.cred(cr.id);
  }

  // ---------- 持ち主の準備・予備コードでの作り直し ----------
  async setupCode(ctx, mode) {
    const { meta, rpID } = ctx;
    if (mode === "setup" && this.ownerReady()) return this.notFound();
    if (mode === "recover" && !this.ownerReady()) return this.notFound();
    // 全体で1時間に5回まで（どこから試しても合計で数える）
    const rk = mode === "setup" ? "setupall" : "recall";
    if (this.blocked(rk, 5)) { this.log(mode, false, "コードの失敗が多いため止めた", meta); return json({ error: "失敗が多いので、1時間ほど待ってからお試しください。" }, 429); }
    const code = String(ctx.body.code || "");
    let ok = false, codeHash = null;
    if (mode === "setup") {
      const want = this.env.OWNER_SETUP_CODE;
      ok = !!want && want.length >= 16 && code.length > 0 && (await sameText(code, want));
    } else {
      codeHash = await sha256hex("rc|" + normCode(code));
      const r = this.sql.exec("SELECT used FROM codes WHERE h=?", codeHash).toArray()[0];
      ok = !!r && !r.used;
    }
    if (!ok) {
      this.hit(rk, 5, 60 * 60000);
      this.log(mode, false, mode === "setup" ? "準備用コードが違った" : "予備コードが違った", meta);
      return json({ error: mode === "setup" && !this.env.OWNER_SETUP_CODE ? "準備用コードがまだ設定されていません。" : "コードが違います。" }, 403);
    }
    this.log(mode, true, mode === "setup" ? "準備用コードが合った" : "予備コードが合った", meta);
    const options = await generateRegistrationOptions({
      rpName: RP_NAME, rpID, userName: "持ち主", userDisplayName: "持ち主（管理）", userID: randBytes(16), attestationType: "none", timeout: 180000,
      authenticatorSelection: { residentKey: "required", userVerification: "required" }, supportedAlgorithmIDs: [-7, -257],
    });
    const cid = this.newChal("own-" + mode, options.challenge, { codeHash }, 15 * 60000);
    return json({ cid, options });
  }

  async setupPasskey(ctx, mode) {
    const chal = this.takeChal(ctx.body.cid, "own-" + mode);
    if (!chal) return json({ error: "時間切れです。最初からやり直してください。" }, 400);
    if (mode === "setup" && this.ownerReady()) return this.notFound();
    const cr = await this.verifyRegistration(ctx, chal);
    if (!cr) { this.log(mode, false, "持ち主の Face ID 登録に失敗", ctx.meta); return json({ error: "登録できませんでした。" }, 400); }
    if (mode === "recover") {
      // 予備コードは1回きり。使った時点で消す
      const used = this.sql.exec("UPDATE codes SET used=? WHERE h=? AND used IS NULL", Date.now(), chal.data.codeHash).rowsWritten;
      if (!used) return json({ error: "この予備コードはもう使われています。" }, 400);
    } else {
      this.sql.exec("DELETE FROM creds WHERE role='o' AND pending=1"); // 途中でやめた準備のやり直し
    }
    const name = (mode === "recover" ? "持ち主（作り直し）・" : "持ち主・") + ctx.meta.dev;
    this.saveCred(cr, "o", name, 1);
    const secret = newTotpSecret();
    const sid = randId();
    this.set("owner_flow", { sid, mode, cred: cr.id, secret, step: "totp", exp: Date.now() + 30 * 60000 });
    const uri = totpUri(secret, "管理ページ");
    return json({ sid, secret, uri, qr: qrDataUrl(uri) });
  }

  flow(sid) {
    const f = this.get("owner_flow");
    if (!f || typeof sid !== "string" || f.sid !== sid || f.exp < Date.now()) return null;
    return f;
  }

  async ownerTotp(ctx) {
    const f = this.flow(ctx.body.sid);
    if (!f || f.step !== "totp") return json({ error: "時間切れです。最初からやり直してください。" }, 400);
    if (!this.hit("ftotp", 10, 15 * 60000)) return json({ error: "失敗が多いので、少し待ってください。" }, 429);
    const ctr = await checkTotp(f.secret, ctx.body.code);
    if (ctr === null) return json({ error: "コードが違います。アプリの最新の6桁を入れてください。" }, 403);
    f.step = "codes"; f.ctr = ctr;
    const codes = await this.newCodesFor(f);
    this.set("owner_flow", f);
    return json({ codes });
  }

  async newCodesFor(f) {
    const codes = Array.from({ length: 10 }, recoveryCode);
    f.codeHashes = [];
    for (const c of codes) f.codeHashes.push(await sha256hex("rc|" + normCode(c)));
    return codes;
  }

  async ownerFinish(ctx) {
    const f = this.flow(ctx.body.sid);
    if (!f || f.step !== "codes") return json({ error: "時間切れです。最初からやり直してください。" }, 400);
    if (f.mode === "setup") {
      this.set("admin_path", randId(24));
    } else {
      // なくしたスマホの持ち主の鍵は全部使えなくし、全員をログアウトさせる
      this.sql.exec("UPDATE creds SET revoked=? WHERE role='o' AND revoked IS NULL AND id<>?", Date.now(), f.cred);
      this.set("epoch", this.epoch() + 1);
      this.set("admin_path", randId(24)); // 管理ページの場所も変える
    }
    this.sql.exec("DELETE FROM codes");
    for (const h of f.codeHashes) this.sql.exec("INSERT INTO codes(h,used) VALUES(?,NULL)", h);
    this.set("totp", { secret: f.secret, last: f.ctr });
    this.sql.exec("UPDATE creds SET pending=0 WHERE id=?", f.cred);
    this.set("owner_done", true);
    this.del("owner_flow");
    this.log(f.mode, true, f.mode === "setup" ? "持ち主の準備が終わった" : "予備コードで持ち主の鍵を作り直した（前の持ち主の鍵は無効）", ctx.meta);
    const c = this.cred(f.cred);
    return json({ ok: true, admin: `/_auth/a/${this.get("admin_path")}` }, 200, { "set-cookie": await this.sessionCookie(c) });
  }

  // ---------- 管理ページ ----------
  async ownerOptions(rpID) {
    const owners = this.activeCreds("o");
    return generateAuthenticationOptions({
      rpID, userVerification: "required", timeout: 120000,
      allowCredentials: owners.map((c) => ({ id: c.id, transports: c.transports ? JSON.parse(c.transports) : undefined })),
    });
  }

  async adminLoginOptions(ctx) {
    if (!this.hit("alo:" + ctx.ip, 30, 10 * 60000)) return json({ error: "回数が多すぎます。" }, 429);
    const options = await this.ownerOptions(ctx.rpID);
    return json({ cid: this.newChal("admin", options.challenge), options });
  }

  async adminLogin(ctx) {
    const { meta } = ctx;
    if (this.blocked("adm", 5)) { this.log("admin", false, "管理ページの失敗が多いため止めた", meta); return json({ error: "失敗が続いたので、15分ほど待ってください。" }, 429); }
    const chal = this.takeChal(ctx.body.cid, "admin");
    if (!chal) return json({ error: "時間切れです。もう一度押してください。" }, 400);
    const r = await this.verifyAssertion(ctx, chal, ["o"]);
    const t = this.get("totp");
    const ctr = r.err || !t ? null : await checkTotp(t.secret, ctx.body.totp, t.last);
    if (r.err || ctr === null) {
      this.hit("adm", 5, 15 * 60000);
      this.log("admin", false, r.err ? "管理ページ：持ち主の Face ID で確認できなかった" : "管理ページ：認証アプリのコードが違った", meta);
      return json({ error: r.err ? "持ち主の Face ID で確認できませんでした。" : "認証アプリのコードが違うか、もう使われたコードです。次の6桁でお試しください。" }, 403);
    }
    this.set("totp", { secret: t.secret, last: ctr });
    const key = await keyFrom(this.sessionKeyRaw());
    const tok = await sign(key, "a", { c: r.c.id, e: this.epoch(), x: nowSec() + ADMIN_SEC });
    this.log("admin", true, "管理ページに入った", meta);
    return json({ ok: true }, 200, { "set-cookie": setCookie(ADMIN_COOKIE, tok, ADMIN_SEC, "/", "Strict") });
  }

  async adminSession(ctx) {
    const key = await keyFrom(this.sessionKeyRaw());
    const p = await verify(key, "a", readCookie(ctx.req, ADMIN_COOKIE));
    if (!p || p.x < nowSec() || p.e !== this.epoch()) return null;
    const c = this.cred(p.c);
    if (!this.usable(c) || c.role !== "o") return null;
    return p;
  }

  async adminData(ctx) {
    const s = await this.adminSession(ctx);
    if (!s) return json({ error: "入り直してください。" }, 401);
    this.expireReqs();
    const pushN = {};
    for (const r of this.sql.exec("SELECT cred, COUNT(*) AS n FROM subs GROUP BY cred").toArray()) pushN[r.cred] = r.n;
    const devices = this.sql.exec("SELECT id,role,name,created,expires,last_seen,revoked FROM creds WHERE pending=0 ORDER BY revoked IS NOT NULL, role DESC, created DESC LIMIT 300").toArray()
      .map((d) => ({ id: d.id, role: d.role, name: d.name, created: d.created, expires: d.expires, lastSeen: d.last_seen, revoked: !!d.revoked, me: d.id === s.c, push: pushN[d.id] || 0 }));
    const requests = this.sql.exec("SELECT cred,name,created,status,decided,dev,where_ FROM reqs WHERE status='pending' OR decided>? ORDER BY status<>'pending', created DESC LIMIT 100", Date.now() - 7 * DAY).toArray()
      .map((q) => ({ id: q.cred, name: q.name, created: q.created, status: q.status, decided: q.decided, dev: q.dev, where: q.where_, push: pushN[q.cred] || 0 }));
    const logs = this.sql.exec("SELECT ts,kind,ok,text,dev,where_ FROM logs ORDER BY ts DESC LIMIT 300").toArray()
      .map((l) => ({ ts: l.ts, kind: l.kind, ok: !!l.ok, text: l.text, dev: l.dev, where: l.where_ }));
    const since = Date.now() - DAY;
    const ok24 = this.sql.exec("SELECT COUNT(*) AS n FROM logs WHERE ts>? AND ok=1 AND kind IN ('login','register')", since).one().n;
    const ng24 = this.sql.exec("SELECT COUNT(*) AS n FROM logs WHERE ts>? AND ok=0", since).one().n;
    const codesLeft = this.sql.exec("SELECT COUNT(*) AS n FROM codes WHERE used IS NULL").one().n;
    return json({ devices, requests, logs, stats: { ok24, ng24 }, state: { lockdown: this.lockdown(), codesLeft } });
  }

  // 変更のたびに Face ID で確かめる。確かめた内容（どの操作か）を問いかけに結びつけ、別の操作には使えないようにする
  async actOptions(ctx) {
    const s = await this.adminSession(ctx);
    if (!s) return json({ error: "入り直してください。" }, 401);
    const action = String(ctx.body.action || "");
    if (!["revoke", "approve", "deny", "lockdown", "kick", "codes", "addowner", "invite"].includes(action)) return json({ error: "bad" }, 400);
    const bind = await sha256hex(action + "|" + JSON.stringify(ctx.body.params || {}));
    const options = await this.ownerOptions(ctx.rpID);
    const out = { cid: this.newChal("act", options.challenge, { bind, action }), options };
    if (action === "addowner") {
      const others = this.activeCreds("o").concat(this.activeCreds("u"));
      const ro = await generateRegistrationOptions({
        rpName: RP_NAME, rpID: ctx.rpID, userName: "持ち主", userDisplayName: "持ち主（管理）", userID: randBytes(16), attestationType: "none", timeout: 180000,
        authenticatorSelection: { residentKey: "required", userVerification: "required" }, supportedAlgorithmIDs: [-7, -257],
        excludeCredentials: others.map((c) => ({ id: c.id })),
      });
      out.reg = { cid: this.newChal("own-add", ro.challenge, {}), options: ro };
    }
    return json(out);
  }

  async act(ctx) {
    const { meta } = ctx;
    const s = await this.adminSession(ctx);
    if (!s) return json({ error: "入り直してください。" }, 401);
    const chal = this.takeChal(ctx.body.cid, "act");
    if (!chal) return json({ error: "時間切れです。もう一度押してください。" }, 400);
    const action = String(ctx.body.action || "");
    const params = ctx.body.params || {};
    const bind = await sha256hex(action + "|" + JSON.stringify(params));
    if (bind !== chal.data.bind) return json({ error: "bad" }, 400);
    const r = await this.verifyAssertion(ctx, chal, ["o"]);
    if (r.err) { this.log("act", false, "管理の操作：Face ID で確認できなかった", meta); return json({ error: "持ち主の Face ID で確認できませんでした。" }, 403); }

    if (action === "revoke") {
      const d = this.cred(String(params.id || ""));
      if (!d || d.revoked) return json({ error: "見つかりません。" }, 404);
      if (d.role === "o" && this.activeCreds("o").length < 2) return json({ error: "最後の持ち主の鍵は外せません。" }, 400);
      this.sql.exec("UPDATE creds SET revoked=? WHERE id=?", Date.now(), d.id);
      this.sql.exec("DELETE FROM subs WHERE cred=?", d.id); // 止めた人には通知も送らない
      this.log("act", true, `端末を外した（${d.name}）`, meta);
      return json({ ok: true });
    }
    if (action === "approve" || action === "deny") {
      const id = String(params.id || "");
      const q = this.reqOf(id), d = this.cred(id);
      if (!q || !d || q.status !== "pending" || d.pending !== 1 || d.revoked) return json({ error: "この申請はもう決まっているか、取り消されました。" }, 404);
      const now = Date.now();
      this.sql.exec("UPDATE reqs SET status=?, decided=? WHERE cred=?", action === "approve" ? "approved" : "denied", now, id);
      if (action === "approve") {
        this.sql.exec("UPDATE creds SET pending=0, expires=? WHERE id=?", now + DEVICE_DAYS * DAY, id); // 1年は許可した日から
        this.log("act", true, `申請を許可（${q.name}・1年）`, meta);
        await this.pushToCred(id, "approval", {
          title: "競艇予想：許可されました",
          body: "サイトを開いて「Face IDで開く」を押してください。予想のお知らせは、メニューの「通知の設定」でオンにできます。",
          tag: "approval", url: "/",
        }, { ttl: 7 * 86400, urgency: "normal" }).catch((e) => console.log("push approval", e && e.message));
      } else {
        this.sql.exec("UPDATE creds SET revoked=? WHERE id=?", now, id);
        this.sql.exec("DELETE FROM subs WHERE cred=?", id);
        this.log("act", true, `申請を断った（${q.name}）`, meta);
      }
      return json({ ok: true });
    }
    if (action === "lockdown") {
      const on = params.on === true;
      this.set("lockdown", on);
      if (on) this.set("epoch", this.epoch() + 1);
      this.log("act", true, on ? "すぐ止めた（持ち主以外を締め出し）" : "止めるのをやめた", meta);
      const extra = on ? { "set-cookie": clearCookie(ADMIN_COOKIE, "/", "Strict") } : {};
      return json({ ok: true, relogin: on }, 200, extra);
    }
    if (action === "kick") {
      this.set("epoch", this.epoch() + 1);
      this.log("act", true, "全員をログアウトさせた", meta);
      return json({ ok: true, relogin: true }, 200, { "set-cookie": clearCookie(ADMIN_COOKIE, "/", "Strict") });
    }
    if (action === "invite") {
      const token = b64u(randBytes(32));
      const hash = await sha256hex("invite|" + token);
      const result = this.storage.transactionSync(() => {
        if (this.lockdown()) return { status: 403, error: "サイトを停止中は招待リンクを発行できません。" };
        const now = Date.now(), epoch = this.epoch();
        this.sql.exec("DELETE FROM invites WHERE exp<=? OR epoch<>?", now, epoch);
        if (this.sql.exec("SELECT COUNT(*) AS n FROM invites").one().n >= MAX_ACTIVE_INVITES)
          return { status: 429, error: "未使用の招待リンクが5件あります。使用または期限切れを待ってください。" };
        this.sql.exec("INSERT INTO invites(h,exp,epoch) VALUES(?,?,?)", hash, now + INVITE_MINUTES * MIN, epoch);
        this.log("act", true, "使い切りの招待リンクを発行（30分）", meta);
        return { ok: true, inviteUrl: ctx.origin + "/#invite=" + token };
      });
      return json(result, result.status || 200);
    }
    if (action === "codes") {
      const f = {};
      const codes = await this.newCodesFor(f);
      this.sql.exec("DELETE FROM codes");
      for (const h of f.codeHashes) this.sql.exec("INSERT INTO codes(h,used) VALUES(?,NULL)", h);
      this.log("act", true, "予備コードを作り直した", meta);
      return json({ ok: true, codes });
    }
    if (action === "addowner") {
      const reg = ctx.body.reg || {};
      const rc = this.takeChal(reg.cid, "own-add");
      if (!rc) return json({ error: "時間切れです。もう一度押してください。" }, 400);
      const cr = await this.verifyRegistration({ ...ctx, body: reg }, rc);
      if (!cr) return json({ error: "登録できませんでした。" }, 400);
      this.saveCred(cr, "o", "持ち主・" + meta.dev);
      this.log("act", true, `持ち主の鍵を追加（${meta.dev}）`, meta);
      return json({ ok: true });
    }
    return json({ error: "bad" }, 400);
  }

  // ---------- 通知（Web Push） ----------
  async vapid() {
    let v = this.get("vapid");
    if (!v) { v = await newVapid(); this.set("vapid", v); }
    return v;
  }
  contact() { return this.get("site_origin") || "https://boatrace-yoso.hinachi.workers.dev"; }

  // 今の人：ログイン中の端末（Face ID で開いている）か、申請中の端末か
  async who(req) {
    const key = await keyFrom(this.sessionKeyRaw());
    const p = await verify(key, "s", readCookie(req, SESSION_COOKIE));
    if (fresh(p)) {
      const r = await this.check(p.c, p.r, p.e);
      if (r.ok) return { cred: p.c, role: p.r };
    }
    const a = await this.applicant(req);
    if (a && a.req.status === "pending") return { cred: a.cred, role: "p" };
    return null;
  }

  async pushState(ctx) {
    const w = await this.who(ctx.req);
    if (!w) return json({ error: "サイトを Face ID で開いてから、もう一度お試しください。" }, 401);
    const v = await this.vapid();
    const ep = String(ctx.body.endpoint || "");
    const r = ep ? this.sql.exec("SELECT kinds FROM subs WHERE endpoint=? AND cred=?", ep, w.cred).toArray()[0] : null;
    let on = r ? JSON.parse(r.kinds).filter((k) => KINDS[w.role].includes(k)) : null;
    if (on && !on.length) on = null; // 申請中に「許可のお知らせ」だけオンにしていた端末は、まだ予想の通知を選んでいない
    return json({ key: v.pub, role: w.role, kinds: KINDS[w.role], on });
  }

  async pushSub(ctx) {
    const w = await this.who(ctx.req);
    if (!w) return json({ error: "サイトを Face ID で開いてから、もう一度お試しください。" }, 401);
    const sub = cleanSub(ctx.body.sub);
    if (!sub) return json({ error: "この端末の通知の宛先を受け付けられませんでした。" }, 400);
    const allowed = KINDS[w.role];
    let kinds = Array.isArray(ctx.body.kinds) ? ctx.body.kinds.filter((k) => allowed.includes(k)) : [];
    if (w.role === "p") kinds = ["approval"];
    if (w.role === "u" && !this.agreed(this.cred(w.cred))) return json({ error: "先にサイトを開いて、利用規約に同意してください。" }, 403);
    if (!kinds.length) return json({ error: "知らせる内容を1つ以上選んでください。" }, 400);
    if (!this.hit("ps:" + w.cred, 30, 60 * MIN)) return json({ error: "回数が多すぎます。少し待ってください。" }, 429);
    const old = this.sql.exec("SELECT cred FROM subs WHERE endpoint=?", sub.endpoint).toArray()[0];
    if (!old) {
      const n = this.sql.exec("SELECT COUNT(*) AS n FROM subs WHERE cred=?", w.cred).one().n;
      if (n >= SUBS_PER_DEVICE) this.sql.exec("DELETE FROM subs WHERE endpoint IN (SELECT endpoint FROM subs WHERE cred=? ORDER BY created LIMIT ?)", w.cred, n - SUBS_PER_DEVICE + 1);
    }
    // 同じ宛先は1行だけ（申請中→許可のあとに同じ端末で設定し直したときは、新しい持ち主に付け替える）
    this.sql.exec(
      "INSERT INTO subs(endpoint,cred,p256dh,auth,kinds,created,dev,fails) VALUES(?,?,?,?,?,?,?,0) ON CONFLICT(endpoint) DO UPDATE SET cred=excluded.cred,p256dh=excluded.p256dh,auth=excluded.auth,kinds=excluded.kinds,dev=excluded.dev,fails=0",
      sub.endpoint, w.cred, sub.p256dh, sub.auth, JSON.stringify(kinds), Date.now(), ctx.meta.dev,
    );
    this.log("push", true, `通知をオン（${kinds.map((k) => KIND_NAME[k]).join("・")}）`, ctx.meta);
    if (w.role !== "p") await this.ensureAlarm();
    return json({ ok: true, kinds });
  }

  async pushUnsub(ctx) {
    const w = await this.who(ctx.req);
    const ep = String(ctx.body.endpoint || "");
    if (!ep) return json({ error: "bad" }, 400);
    // ログインが切れていても、端末が持っている宛先そのものを知っていれば止められる（宛先は本人の端末しか知らない）
    const n = w ? this.sql.exec("DELETE FROM subs WHERE endpoint=? AND cred=?", ep, w.cred).rowsWritten
      : this.sql.exec("DELETE FROM subs WHERE endpoint=?", ep).rowsWritten;
    if (n) this.log("push", true, "通知をオフ", ctx.meta);
    return json({ ok: true });
  }

  async pushTest(ctx) {
    const w = await this.who(ctx.req);
    if (!w) return json({ error: "サイトを Face ID で開いてから、もう一度お試しください。" }, 401);
    if (!this.hit("pt:" + w.cred, 5, 10 * MIN)) return json({ error: "テストは10分に5回までです。" }, 429);
    const r = this.sql.exec("SELECT * FROM subs WHERE endpoint=? AND cred=?", String(ctx.body.endpoint || ""), w.cred).toArray()[0];
    if (!r) return json({ error: "この端末の通知はまだオンになっていません。" }, 404);
    const res = await this.sendOne(r, { title: "競艇予想：テスト", body: "この端末に通知が届きます。", tag: "test", url: "/" }, { ttl: 600 });
    if (!res.ok) return json({ error: res.gone ? "宛先が無効になっていました。もう一度「通知をオンにする」を押してください。" : `送れませんでした（${res.status}）。少しあとでお試しください。` }, 502);
    return json({ ok: true });
  }

  async sendOne(row, msg, opts) {
    const v = await this.vapid();
    const res = await sendPush(v, this.contact(), row, msg, opts);
    if (res.ok) this.sql.exec("UPDATE subs SET last_ok=?, fails=0 WHERE endpoint=?", Date.now(), row.endpoint);
    else if (res.gone) this.sql.exec("DELETE FROM subs WHERE endpoint=?", row.endpoint);
    else this.sql.exec("UPDATE subs SET fails=fails+1 WHERE endpoint=?", row.endpoint);
    this.sql.exec("DELETE FROM subs WHERE fails>=30");
    return res;
  }

  // 宛先の一覧に送る（同時に6通まで）
  async sendMany(rows, msg, opts) {
    let ok = 0;
    for (let i = 0; i < rows.length; i += 6) {
      const rs = await Promise.all(rows.slice(i, i + 6).map((r) => this.sendOne(r, msg, opts).catch(() => ({ ok: false }))));
      ok += rs.filter((r) => r.ok).length;
    }
    return ok;
  }

  async pushToCred(credId, kind, msg, opts) {
    const rows = this.sql.exec("SELECT * FROM subs WHERE cred=?", credId).toArray().filter((r) => JSON.parse(r.kinds).includes(kind));
    return this.sendMany(rows, msg, opts);
  }

  // kind を選んでいて、今も使える端末の宛先（止めている間は持ち主だけ）
  subsFor(kind) {
    const now = Date.now(), ld = this.lockdown();
    return this.sql.exec("SELECT s.*, c.role AS role FROM subs s JOIN creds c ON c.id=s.cred LEFT JOIN agree g ON g.cred=c.id WHERE c.revoked IS NULL AND c.pending=0 AND (c.expires IS NULL OR c.expires>?) AND (c.role='o' OR g.ver=?)", now, TERMS_VER)
      .toArray().filter((r) => JSON.parse(r.kinds).includes(kind) && (!ld || r.role === "o"));
  }

  async notifyOwnerOfRequest(name) {
    const rows = this.subsFor("req").filter((r) => r.role === "o");
    if (!rows.length) return 0;
    const ap = this.get("admin_path");
    return this.sendMany(rows, { title: "競艇予想：申請がきました", body: `${name} さんから申請がきました。管理ページで許可か断るを選んでください。`, tag: "req", url: ap ? `/_auth/a/${ap}` : "/" }, { ttl: 3 * 86400, urgency: "normal" });
  }

  // ---------- 予想のお知らせ（おすすめが出た・見送りに変わった・締切10分前） ----------
  // data は build_site.py が書く push.json（{ built, day, races:[{jcd,rno,venue,deadline,state,pick,n}] }）
  async syncRaces(data) {
    if (!data || typeof data !== "object" || !Array.isArray(data.races) || !data.day) return { ok: false };
    const now = Date.now();
    let st = this.get("pstate");
    const boot = !st;
    if (!st || st.day !== data.day) st = { day: data.day, seen: {}, dl: {} };
    st.built = data.built; st.synced = now;
    let recCache = null;
    const recRows = () => (recCache ??= this.subsFor("rec"));
    const sends = [];
    for (const r of data.races.slice(0, 400)) {
      const k = `${r.jcd}-${r.rno}`, dl = deadlineMs(data.day, r.deadline);
      const prev = st.seen[k] || { s: null, t: 0, n: 0 };
      const cur = typeof r.state === "string" ? r.state : null;
      const next = { s: cur, t: prev.t, n: prev.n, dl, v: String(r.venue || ""), r: Number(r.rno) || 0 };
      const open = dl && now < dl - 60000;
      if (!boot && open && prev.n < 4) {
        if (cur === "bet" && prev.s !== "bet") {
          next.t = now; next.n = prev.n + 1;
          sends.push({ k, msg: { title: `おすすめ：${next.v} ${next.r}R${r.pick ? "（★厳選）" : ""}`, body: `締切 ${hm(r.deadline)}・3連単${r.n || ""}点。開いて買い目を確かめてください。`, tag: "r-" + k, url: "/#today" }, ttl: (dl - now) / 1000 });
        } else if (prev.s === "bet" && cur === "skip") {
          next.t = now; next.n = prev.n + 1;
          sends.push({ k, msg: { title: `見送りに変更：${next.v} ${next.r}R`, body: `おすすめから見送りに変わりました（締切 ${hm(r.deadline)}）。`, tag: "r-" + k, url: "/#races" }, ttl: (dl - now) / 1000 });
        }
      }
      st.seen[k] = next;
    }
    this.set("pstate", st); // 送る前に記録（2回送らないように）
    let sent = 0;
    if (sends.length && recRows().length) for (const x of sends) sent += await this.sendMany(recRows(), x.msg, { ttl: x.ttl, urgency: "high", topic: x.msg.tag });
    sent += await this.sendDeadlines();
    await this.ensureAlarm();
    return { ok: true, sends: sends.length, sent, boot };
  }

  // 締切10分前（おすすめのまま残っているレースだけ。おすすめの通知から5分たっていないものは送らない）
  async sendDeadlines() {
    const st = this.get("pstate");
    if (!st) return 0;
    const now = Date.now(), due = [];
    for (const [k, x] of Object.entries(st.seen)) {
      if (x.s !== "bet" || !x.dl || st.dl[k]) continue;
      if (now >= x.dl - 10 * MIN && now < x.dl - MIN) {
        st.dl[k] = now;
        if (now - (x.t || 0) >= 5 * MIN) due.push([k, x]);
      }
    }
    if (!due.length) return 0;
    this.set("pstate", st);
    const rows = this.subsFor("dl");
    if (!rows.length) return 0;
    let sent = 0;
    for (const [k, x] of due) {
      const left = Math.max(1, Math.round((x.dl - now) / MIN));
      sent += await this.sendMany(rows, { title: `締切まで${left}分：${x.v} ${x.r}R`, body: "おすすめのレースです。買うならお早めに。", tag: "r-" + k, url: "/#today" }, { ttl: Math.max(60, (x.dl - now) / 1000), urgency: "high", topic: "r-" + k });
    }
    return sent;
  }

  // 次に起きる時刻：締切10分前の一番近いもの、まだ締切前のレースがあれば3分後（サイトの更新を見に行く）
  async ensureAlarm() {
    const st = this.get("pstate");
    const now = Date.now();
    let at = null;
    if (st) {
      for (const [k, x] of Object.entries(st.seen)) {
        if (!x.dl || now >= x.dl) continue;
        at = Math.min(at ?? Infinity, now + 3 * MIN);
        if (x.s === "bet" && !st.dl[k]) at = Math.min(at, Math.max(now + 1000, x.dl - 10 * MIN));
      }
    }
    if (at === null) {
      // 締切前のレースが無い：日中は15分ごとに新しい一覧を見に行き、夜は次の朝まで休む
      const h = new Date(now + 9 * 3600000).getUTCHours();
      at = h >= 7 && h < 22 ? now + 15 * MIN : nextMorning(now);
    }
    const cur = await this.ctx.storage.getAlarm();
    if (cur === null || cur > at || cur < now - MIN) await this.ctx.storage.setAlarm(at);
  }

  async alarm() {
    // サイトの通知用の一覧（push.json）を読み直す。読めなければ、締切10分前だけ送る
    let synced = false;
    try {
      if (this.env.ASSETS) {
        const r = await this.env.ASSETS.fetch(new Request("https://assets.local/push.json"));
        if (r.ok) { await this.syncRaces(await r.json()); synced = true; }
      }
    } catch (e) { console.log("alarm sync", e && e.message); }
    if (!synced) { await this.sendDeadlines(); await this.ensureAlarm(); }
    try { await this.checkStale(); } catch (e) { console.log("stale check", e && e.message); }
  }

  // ---------- サイトの更新が止まったら持ち主に知らせる（2026-12-13） ----------
  // 12/13 は 0時半から公開が止まり、昼まで前の予想が出たままだった。見張り（alarm）は日中15分ごと・締切前は3分ごとに動くので、
  // そのたびに「最後に公開された時刻（push.json の built）」を見て、レースのある時間に30分以上新しくなっていなければ、持ち主の端末に通知する。
  // レースのある時間：その日の一覧が読めていれば「最初の締切の45分前〜最後の締切」。読めていない（日付が古いまま）なら 9:30〜21:00。
  // 同じ止まり方では1回だけ（3時間たっても止まったままなら、もう一度）。直ったら「直りました」も1回送る。
  stalePlan(now = Date.now()) {
    const st = this.get("pstate");
    if (!st || !st.built) return null;
    const b = /^(\d{4})-(\d{2})-(\d{2}) (\d{1,2}):(\d{2})/.exec(String(st.built));
    if (!b) return null;
    const builtMs = Date.UTC(+b[1], +b[2] - 1, +b[3], +b[4] - 9, +b[5]);
    const j = new Date(now + 9 * 3600000), today = j.toISOString().slice(0, 10), mins = j.getUTCHours() * 60 + j.getUTCMinutes();
    const dls = Object.values(st.seen || {}).map((x) => x.dl).filter(Boolean);
    const active = st.day === today && dls.length
      ? now >= Math.min(...dls) - 45 * MIN && now <= Math.max(...dls)
      : mins >= 9 * 60 + 30 && mins <= 21 * 60;
    return { built: st.built, builtMs, active, stale: active && now - builtMs > 30 * MIN };
  }

  ownerSubs() {
    return this.sql.exec("SELECT s.* FROM subs s JOIN creds c ON c.id=s.cred WHERE c.role='o' AND c.revoked IS NULL").toArray();
  }

  async checkStale(now = Date.now()) {
    const pl = this.stalePlan(now);
    if (!pl) return { sent: 0 };
    const al = this.get("stale_alert");
    if (!pl.stale) {
      // 止まっていたのが直った（新しい版が公開された）
      if (al && al.built !== pl.built && !al.fixed && now - pl.builtMs < 30 * MIN) {
        this.set("stale_alert", { ...al, fixed: now });
        const rows = this.ownerSubs();
        const sent = rows.length ? await this.sendMany(rows, { title: "競艇予想：サイトの更新が戻りました", body: `${hm(String(pl.built).slice(11))} に新しい予想が公開されました。`, tag: "stale", url: "/#today" }, { ttl: 3600, urgency: "normal" }) : 0;
        return { sent, fixed: true };
      }
      return { sent: 0 };
    }
    if (al && al.built === pl.built && !al.fixed && now - al.at < 3 * 3600000) return { sent: 0, already: true };
    this.set("stale_alert", { built: pl.built, at: now });
    const rows = this.ownerSubs();
    if (!rows.length) return { sent: 0, noSubs: true };
    const ago = Math.round((now - pl.builtMs) / MIN);
    const sent = await this.sendMany(rows, { title: "競艇予想：サイトの更新が止まっています", body: `最後の公開は ${hm(String(pl.built).slice(11))}（${ago}分前）。今の予想が出ていない可能性があります。`, tag: "stale", url: "/#today" }, { ttl: 3 * 3600, urgency: "high" });
    return { sent };
  }

  // 公開のたびに（見張りが /_auth/health を開いたとき）Worker から呼ばれる
  async sync(data) {
    const st = this.get("pstate");
    if (st && st.built === data?.built && Date.now() - (st.synced || 0) < 30000) return { ok: true, skipped: true };
    return this.syncRaces(data);
  }
}

const KIND_NAME = { rec: "おすすめ", dl: "締切10分前", req: "申請", approval: "許可" };

// 名前・ニックネーム：前後の空白をとり、制御文字や見えない文字を除いて20文字まで
function cleanName(v) {
  const t = String(v ?? "").normalize("NFKC").replace(/[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u2028-\u202e\u2060-\u206f\ufeff]/g, "").trim();
  if (!t || [...t].length > 20) return null;
  return t;
}

function hm(s) { const m = /^(\d{1,2}):(\d{2})/.exec(String(s || "")); return m ? `${Number(m[1])}:${m[2]}` : String(s || ""); }

// その日の締切（日本時間の「15:42」）を時刻（ミリ秒）に
function deadlineMs(day, dl) {
  const d = /^(\d{4})-?(\d{2})-?(\d{2})/.exec(String(day || "")), t = /^(\d{1,2}):(\d{2})/.exec(String(dl || ""));
  if (!d || !t) return null;
  return Date.UTC(+d[1], +d[2] - 1, +d[3], +t[1] - 9, +t[2]);
}

// 次の朝 7:20（日本時間）
function nextMorning(now) {
  const j = new Date(now + 9 * 3600000);
  let at = Date.UTC(j.getUTCFullYear(), j.getUTCMonth(), j.getUTCDate(), 7 - 9, 20);
  if (at <= now) at += DAY;
  return at;
}

// 認証アプリ用の QR。黒は使わず、サイトの文字色（濃い紺）で描く
function qrDataUrl(text) {
  const qr = qrcode(0, "M");
  qr.addData(text);
  qr.make();
  const n = qr.getModuleCount(), m = 3;
  let d = "";
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if (qr.isDark(y, x)) d += `M${x + m},${y + m}h1v1h-1z`;
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${n + 2 * m} ${n + 2 * m}" shape-rendering="crispEdges"><rect width="100%" height="100%" fill="#ffffff"/><path d="${d}" fill="#132a44"/></svg>`;
  return "data:image/svg+xml;base64," + btoa(svg);
}
