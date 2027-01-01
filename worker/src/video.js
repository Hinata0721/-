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
      v = { type: r.headers.get("content-type"), b: new Uint8Array(await r.arrayBuffer()) };
      keep.set(path, v); while (keep.size > 2) keep.delete(keep.keys().next().value);
    }
    const n = v.b.byteLength, a = m[1] ? Number(m[1]) : Math.max(0, n - Number(m[2])), z = m[1] && m[2] ? Math.min(Number(m[2]), n - 1) : n - 1;
    const h = { "content-type": v.type, "accept-ranges": "bytes" };
    if (a >= n || a > z) return new Response(null, { status: 416, headers: { ...h, "content-range": `bytes */${n}` } });
    return new Response(v.b.subarray(a, z + 1), { status: 206, headers: { ...h, "content-range": `bytes ${a}-${z}/${n}`, "content-length": String(z - a + 1) } });
  } catch (e) { return null; }
}
