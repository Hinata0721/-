// サイトの入口。すべての要求がまずここを通る。
// ・/_auth/… は鍵の手続き（中身は Durable Object の AuthStore）
// ・それ以外は、ログイン中のしるし（署名付き Cookie）を確かめてからサイトのファイルを返す
// ・しるしが無い・切れた・外された端末なら、ファイルの代わりに Face ID の画面を返す
import { AuthStore } from "./store.js";
import { loginPage, agreePage, pageCSP } from "./ui.js";
import { randBytes, b64u, json } from "./util.js";
import { SW_JS } from "./push.js";
import { handleAI } from "./ai.js";
import { inMaint, maintPage, plainLook } from "./maint.js";
import { videoPart } from "./video.js";
import { SESSION_COOKIE, REFRESH_SEC, IDLE_SEC, TERMS_VER, keyFrom, sign, verify, readCookie, setCookie, nowSec, fresh } from "./session.js";

export { AuthStore };

// 鍵なしで見られるのは利用規約（法律上の表示はだれでも読めるように）と、ホーム画面のアイコン・名前の設定
// （iPhone はアイコンや manifest をログインの Cookie なしで取りにくることがあるため。中身は絵と名前だけ）
const PUBLIC = new Set(["/terms.html", "/terms", "/robots.txt", "/_auth/health",
  "/apple-touch-icon.png", "/icon-192.png", "/icon-512.png", "/favicon.png", "/manifest.webmanifest"]);

function store(env) {
  return env.AUTH.get(env.AUTH.idFromName("main"));
}

function secure(res, extra = {}) {
  const h = new Headers(res.headers);
  h.set("strict-transport-security", "max-age=31536000");
  h.set("x-content-type-options", "nosniff");
  h.set("x-frame-options", "DENY");
  h.set("referrer-policy", "strict-origin-when-cross-origin");
  h.set("permissions-policy", "camera=(), microphone=(), geolocation=(), payment=()");
  h.set("x-robots-tag", "noindex, nofollow");
  for (const [k, v] of Object.entries(extra)) (k === "set-cookie" ? h.append(k, v) : h.set(k, v));
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
}

function where(req) {
  const cf = req.cf || {};
  return [cf.country, cf.city].filter(Boolean).join(" ");
}

function maintRes() {
  const nonce = b64u(randBytes(16));
  return secure(new Response(maintPage(nonce), {
    status: 503,
    headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-store", "retry-after": "3600", "content-security-policy": pageCSP(nonce) },
  }));
}

export default {
  async fetch(req, env, ctx) {
    const url = new URL(req.url);
    const path = url.pathname;
    const s = store(env);

    if (path === "/_auth/health") {
      // 書き換えの見張り用：今動いている版の番号だけを返す（中身は返さない）
      // 見張りは公開のたびに開くので、ついでに通知用の一覧（push.json）を鍵の中身に渡して「おすすめが出た」を知らせる
      ctx.waitUntil((async () => {
        try {
          const r = await env.ASSETS.fetch(new Request(new URL("/push.json", url)));
          if (r.ok) await s.sync(await r.json());
        } catch (e) { console.log("push sync", e && e.message); }
      })());
      const v = env.VERSION || {};
      return secure(json({ version: v.id || null, tag: v.tag || null }));
    }
    if (path === "/sw.js") {
      // 通知を表示するだけの小さなプログラム（中身はだれが見ても同じ）
      return secure(new Response(SW_JS, { headers: { "content-type": "text/javascript; charset=utf-8", "cache-control": "no-cache" } }));
    }
    if (path === "/robots.txt") return secure(new Response("User-agent: *\nDisallow: /\n", { headers: { "content-type": "text/plain" } }));

    if (path.startsWith("/_auth/")) {
      const h = new Headers(req.headers);
      h.set("x-ip", req.headers.get("cf-connecting-ip") || "?");
      h.set("x-where", where(req));
      let res = await s.fetch(new Request(req, { headers: h }));
      // メンテナンス中は、鍵まわりの画面も今までの見た目のまま出す（新しい見た目を先に見せない）。働きは変えない。管理ページは持ち主だけなのでそのまま
      if (inMaint() && !path.startsWith("/_auth/a/") && (res.headers.get("content-type") || "").includes("text/html")) res = new Response(plainLook(await res.text()), res);
      return secure(res);
    }

    // メンテナンス中は、だれでも開ける規約のページも決まった画面にする（新しい見た目と、変わる中身の説明が入っているため）
    if (inMaint() && path.startsWith("/terms")) return maintRes();
    if (PUBLIC.has(path)) return secure(await env.ASSETS.fetch(req), { "cache-control": "public, max-age=300" });

    // ---- ここから先は鍵が要る ----
    const key = await keyFrom(await s.hmacRaw());
    const now = nowSec();
    const p = await verify(key, "s", readCookie(req, SESSION_COOKIE));
    const isDoc = req.headers.get("sec-fetch-dest") === "document" || (req.headers.get("accept") || "").includes("text/html");
    let cookie = null, admin = null, agreed = true;

    let ok = fresh(p, now);
    // /owner/ の下（持ち主だけが見る記録。2026-12-06）は、毎回サーバーで持ち主かどうかを確かめる
    const ownerOnly = path.startsWith("/owner/");
    if (ok && (isDoc || ownerOnly || now - p.l >= REFRESH_SEC || (p.r !== "o" && p.g !== TERMS_VER))) {
      // ページを開くたび・5分ごとに、端末が外されていないか・止めていないかをサーバーで確かめる
      // 利用規約にまだ同意していない（または規約が新しくなった）人は、毎回確かめる
      const r = await s.check(p.c, p.r, p.e);
      ok = r.ok;
      admin = r.admin;
      agreed = r.agreed !== false;
      if (ok) cookie = setCookie(SESSION_COOKIE, await sign(key, "s", { ...p, l: now, g: agreed ? TERMS_VER : 0 }), IDLE_SEC);
    }

    // メンテナンス中は、持ち主（署名付き Cookie の役割が "o" で、上の照合も通った端末）だけが中を見られる。ほかの人には決まった画面だけを返す。
    // ログインしていない持ち主は /?kanri で今までどおりの Face ID の画面へ。会員がそこから入っても、この画面に戻るだけ
    if (inMaint() && !(ok && p.r === "o") && !(!ok && isDoc && url.searchParams.has("kanri"))) {
      if (!isDoc) return secure(json({ error: "maint" }, 401), { "cache-control": "no-store" });
      return maintRes();
    }

    if (ok && !agreed) {
      // 許可されたあと、最初に開いたとき（と規約を改定したあと）は、同意の画面だけを出す
      const extra = cookie ? { "set-cookie": cookie } : {};
      if (!isDoc) return secure(json({ error: "agree" }, 401), extra);
      const nonce = b64u(randBytes(16));
      return secure(new Response(agreePage(nonce), {
        status: 200,
        headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-store", "content-security-policy": pageCSP(nonce) },
      }), extra);
    }

    if (!ok) {
      if (!isDoc) return secure(json({ error: "login" }, 401));
      const st = await s.status();
      const nonce = b64u(randBytes(16));
      return secure(new Response(inMaint() ? plainLook(loginPage(nonce, st)) : loginPage(nonce, st), {
        status: 401,
        headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-store", "content-security-policy": pageCSP(nonce) },
      }));
    }

    const extra = { "cache-control": "private, no-store" };
    if (cookie) extra["set-cookie"] = cookie;
    // 持ち主だけの記録（回収重視の試し記録など）。持ち主でなければ、無いことにする
    if (ownerOnly && !admin) return secure(new Response("Not found", { status: 404, headers: { "content-type": "text/plain" } }), extra);
    // 「AIに話す」の、その場で考えて答えるAI（2027-01-02。まず持ち主だけ）。上の持ち主の確認を通った時だけここに来る
    if (path === "/owner/ai/chat") return secure(await handleAI(req, env, s, p.c), extra);
    let res = (await videoPart(req, env, path)) || await env.ASSETS.fetch(req);
    // 持ち主にだけ「管理」を出す。3本線メニューの一番上に入れる（右下に浮かせると画面下の合計欄の数字に重なるため。2026-12-04）
    // メニューのないページだけ、これまでどおり右下に小さく出す
    // 全員のメニューの一番下に「通知の設定」を足す（2026-12-04）
    if (isDoc && (res.headers.get("content-type") || "").includes("text/html")) {
      const href = admin ? `/_auth/a/${admin}` : null;
      let inMenu = false;
      res = new HTMLRewriter()
        // 考えて答えるAIが使える時だけ、持ち主のページに印を付ける。印が無いページ（会員・AIを外した時）は、前からある答え方のまま
        .on("head", { element(el) { if (admin && env.AI && env.AI_CHAT !== "off") el.append(`<meta name="yai-brain" content="1">`, { html: true }); } })
        .on("nav#drawer > header", {
          element(el) {
            inMenu = true;
            if (href) el.after(`<div class="dgrp">持ち主だけ</div><a href="${href}"><span>管理ページ<small>申請・使っている人・記録（Face ID で入る）</small></span></a>`, { html: true });
          },
        })
        .on("nav#drawer", {
          element(el) {
            el.append(`<div class="dgrp">通知</div><a href="/_auth/notify"><span>通知の設定<small>おすすめ・締切10分前をスマホに届ける</small></span></a>`, { html: true });
          },
        })
        .onDocument({
          end(end) {
            if (href && !inMenu) end.append(`<a href="${href}" style="position:fixed;right:14px;bottom:14px;z-index:99;background:#fff;color:#0b72c4;border:2px solid #9cc7e4;border-radius:999px;padding:8px 16px;font:700 14px 'Noto Sans JP',sans-serif;text-decoration:none;box-shadow:0 2px 8px #0b72c42e">管理</a>`, { html: true });
          },
        })
        .transform(res);
    }
    return secure(res, extra);
  },
};
