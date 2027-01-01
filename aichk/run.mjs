import { think } from "./ai.mjs";
import fs from "node:fs";
const { URL_, KEY } = process.env, C = JSON.parse(fs.readFileSync("cases.json", "utf8")), out = [];
// 使った量を自分で数えて、決めた量で止める（無料の枠は1日10,000）
const P = { "gemma-4-26b-a4b-it": [9091, 27273], "gpt-oss-120b": [31818, 68182], "gpt-oss-20b": [18182, 27273], "glm-4.7-flash": [5500, 36400], "glm-5.3-flash": [13636, 45455], "qwen3-30b-a3b-fp8": [4625, 30475], "glm-5.2": [127273, 400000], "deepseek-v4.1-flash-1214": [27273, 109091] };
let n = 0; const MAX = Math.min(C.max || 500, 4000);
const call = (log, over) => async (model, body) => {
  const t0 = Date.now(), r = await fetch(URL_, { method: "POST", headers: { "x-key": KEY, "content-type": "application/json" }, body: JSON.stringify({ model: over || model, body }), signal: AbortSignal.timeout(120000) });
  const t = await r.text(); let j; try { j = JSON.parse(t); } catch { j = { err: r.status + " " + t.replace(/<[^>]*>/g, " ").slice(0, 120) }; }
  const k = j.r?.usage?.neurons || 0; n += k; log.push({ ms: Date.now() - t0, k: +k.toFixed(1), i: j.r?.usage?.prompt_tokens, o: j.r?.usage?.completion_tokens, err: j.err, text: j.r?.choices?.[0]?.message?.content ?? j.r?.response, fin: j.r?.choices?.[0]?.finish_reason });
  if (j.err) throw new Error(j.err); return j.r;
};
async function one(c) {
  const log = [], t0 = Date.now(); let r;
  try { if (c.raw) r = await call(log)(c.raw.model, c.raw.body); else r = await think({ ...c.o, deep: c.var.deep }, call(log, c.var.model)); } catch (e) { r = { err: String(e.message).slice(0, 300) }; }
  out.push({ id: c.id, q: c.o?.q, ms: Date.now() - t0, r: c.raw ? { done: !r.err, err: r.err } : r, log });
}
for (let i = 0; i < 30; i++) { const r = await fetch(URL_, { method: "POST", headers: { "x-key": KEY }, body: "{}" }).catch(() => 0); if (r && r.status !== 404) break; await new Promise(r => setTimeout(r, 3000)); }
const q = [...C.cases]; await Promise.all(Array.from({ length: C.par || 2 }, async () => { while (q.length && n < MAX) { const c = q.shift(); try { await one(c); } catch (e) { out.push({ id: c.id, model: c.model, err: String(e).slice(0, 200).replaceAll(KEY, "*") }); } } }));
fs.writeFileSync("out.json", JSON.stringify({ neurons: +n.toFixed(1), left: q.length, out }, null, 1)); console.log("件数", out.length, "量", n.toFixed(1), "残り", q.length);
