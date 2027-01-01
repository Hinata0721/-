// 動画を、頼まれた範囲だけ返す（2027-01-02）。Cloudflare の静的ファイルは Range を見ずに全部を 200 で返すが、
// iPhone の Safari は 206（範囲だけ）で返らないと動画を再生しない。鍵の確認を通った後にだけ呼ばれる。
// 何かあれば null を返し、これまでどおり全部を返す。同じ動画を何度も読まないよう、最後の2本だけ手元に置く（最大でも 25MB×2）
const keep = new Map();
export async function videoPart(req, env, path) {
  if (req.method !== "GET" || !/^\/videos\/[\w-]+\.mp4$/.test(path)) return null;
  const m = /^bytes=(\d*)-(\d*)$/.exec((req.headers.get("range") || "").trim());
  if (!m || (!m[1] && !m[2])) return null;
  try {
    let v = keep.get(path);
    if (!v) {
      const r = await env.ASSETS.fetch(new Request(new URL(path, req.url)));
      if (r.status !== 200 || !/^video\//.test(r.headers.get("content-type") || "")) return null;
      // 頭の少しだけ（動画があるかの確かめや、再生の最初の問い合わせ）なら、全部は読まずにそこで止める。何人も同時に開いた時の重さを減らす
      const total = Number(r.headers.get("content-length")), a0 = Number(m[1]), end = m[1] && m[2] ? Number(m[2]) : Infinity;
      if (total > 0 && a0 <= end && end < 65536 && end < total) {
        const out = new Uint8Array(end + 1), rd = r.body.getReader(); let got = 0;
        while (got <= end) { const { done, value } = await rd.read(); if (done) return null; const c = value.subarray(0, end + 1 - got); out.set(c, got); got += c.byteLength; }
        rd.cancel().catch(() => {});
        return new Response(out.subarray(a0), { status: 206, headers: { "content-type": r.headers.get("content-type"), "accept-ranges": "bytes", "content-range": `bytes ${a0}-${end}/${total}`, "content-length": String(end + 1 - a0) } });
      }
      v = { type: r.headers.get("content-type"), b: new Uint8Array(await r.arrayBuffer()) };
      keep.set(path, v); while (keep.size > 2) keep.delete(keep.keys().next().value);
    }
    const n = v.b.byteLength, a = m[1] ? Number(m[1]) : Math.max(0, n - Number(m[2])), z = m[1] && m[2] ? Math.min(Number(m[2]), n - 1) : n - 1;
    const h = { "content-type": v.type, "accept-ranges": "bytes" };
    if (a >= n || a > z) return new Response(null, { status: 416, headers: { ...h, "content-range": `bytes */${n}` } });
    return new Response(v.b.subarray(a, z + 1), { status: 206, headers: { ...h, "content-range": `bytes ${a}-${z}/${n}`, "content-length": String(z - a + 1) } });
  } catch (e) { return null; }
}
