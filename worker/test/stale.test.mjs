// サイトの更新が止まったときの持ち主への通知（2026-12-13）
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { DatabaseSync } from "node:sqlite";
import { test } from "node:test";

const source = (await readFile(new URL("../src/store.js", import.meta.url), "utf8"))
  .replace(/^import [\s\S]*? from "[^"]+";\n/gm, "")
  .replace("export class AuthStore", "class AuthStore");
const AuthStore = new Function("DurableObject", "randBytes", "b64u", "sha256hex", "json",
  "generateRegistrationOptions", "cleanName", `${source}\nreturn AuthStore;`)(
  class {}, () => new Uint8Array(8), () => "x", () => "h", (b) => b, async () => ({}), (s) => s);

function setup() {
  const db = new DatabaseSync(":memory:");
  const sql = { exec(q, ...args) {
    if (q.includes("CREATE TABLE")) { db.exec(q); return; }
    const st = db.prepare(q);
    if (/^SELECT\b/i.test(q)) { const a = st.all(...args); return { toArray: () => a, one: () => a[0] }; }
    return { rowsWritten: Number(st.run(...args).changes) };
  } };
  const a = new AuthStore({ storage: { sql, transactionSync: (fn) => fn() }, blockConcurrencyWhile: (fn) => fn() }, {});
  const sent = [];
  a.sendOne = async (row, msg) => { sent.push({ to: row.endpoint, ...msg }); return { ok: true }; };
  sql.exec("INSERT INTO creds(id,role,pubkey,created) VALUES('o1','o','k',0)");
  sql.exec("INSERT INTO creds(id,role,pubkey,created) VALUES('m1','m','k',0)");
  sql.exec("INSERT INTO subs(endpoint,cred,p256dh,auth,kinds,created) VALUES('owner-phone','o1','p','a','[\"rec\"]',0)");
  sql.exec("INSERT INTO subs(endpoint,cred,p256dh,auth,kinds,created) VALUES('member-phone','m1','p','a','[\"rec\",\"dl\"]',0)");
  return { a, sent };
}
const J = (s) => Date.parse(s + "+09:00");
const seen = (day, times) => Object.fromEntries(times.map((t, i) => [`1-${i + 1}`, { s: "skip", dl: J(`${day}T${t}:00`) }]));

test("今日の一覧があり、レースの時間に30分以上公開が止まると持ち主だけに1回知らせる", async () => {
  const { a, sent } = setup();
  a.set("pstate", { day: "2026-12-13", built: "2026-12-13 00:30", seen: seen("2026-12-13", ["08:35", "20:45"]), dl: {} });
  assert.equal((await a.checkStale(J("2026-12-13T07:30:00"))).sent, 0); // 最初の締切の45分前より前
  const r = await a.checkStale(J("2026-12-13T08:00:00"));
  assert.equal(r.sent, 1);
  assert.deepEqual(sent.map((x) => x.to), ["owner-phone"]);
  assert.match(sent[0].title, /止まっています/);
  assert.equal((await a.checkStale(J("2026-12-13T08:15:00"))).sent, 0); // 同じ止まり方では1回だけ
  assert.equal((await a.checkStale(J("2026-12-13T11:05:00"))).sent, 1); // 3時間たっても止まったまま
});

test("新しい版が公開されたら「戻りました」を1回だけ送る", async () => {
  const { a, sent } = setup();
  a.set("pstate", { day: "2026-12-13", built: "2026-12-13 00:30", seen: seen("2026-12-13", ["08:35", "20:45"]), dl: {} });
  await a.checkStale(J("2026-12-13T09:00:00"));
  a.set("pstate", { ...a.get("pstate"), built: "2026-12-13 11:52" });
  assert.equal((await a.checkStale(J("2026-12-13T11:55:00"))).sent, 1);
  assert.match(sent.at(-1).title, /戻りました/);
  assert.equal((await a.checkStale(J("2026-12-13T12:00:00"))).sent, 0);
});

test("ふだん（5分ごとに公開）や夜は送らない", async () => {
  const { a } = setup();
  a.set("pstate", { day: "2026-12-13", built: "2026-12-13 11:50", seen: seen("2026-12-13", ["08:35", "20:45"]), dl: {} });
  assert.equal((await a.checkStale(J("2026-12-13T12:05:00"))).sent, 0);
  a.set("pstate", { day: "2026-12-13", built: "2026-12-13 20:40", seen: seen("2026-12-13", ["08:35", "20:45"]), dl: {} });
  assert.equal((await a.checkStale(J("2026-12-13T23:30:00"))).sent, 0); // 最後の締切の後
});

test("日付が古いまま（その日の一覧が一度も公開されていない）なら 9:30〜21:00 に知らせる", async () => {
  const { a, sent } = setup();
  a.set("pstate", { day: "2026-12-12", built: "2026-12-13 00:30", seen: seen("2026-12-12", ["08:35", "20:45"]), dl: {} });
  assert.equal((await a.checkStale(J("2026-12-13T09:00:00"))).sent, 0);
  assert.equal((await a.checkStale(J("2026-12-13T09:45:00"))).sent, 1);
  assert.deepEqual(sent.map((x) => x.to), ["owner-phone"]);
});
