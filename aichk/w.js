// 試験用の入口。合言葉が合う時だけ、期限まで・決めた回数まで AI に渡す。試験が終わるたびに消す
let n = 0;
export default { async fetch(req, env) {
  if (!env.KEY || req.method !== "POST" || req.headers.get("x-key") !== env.KEY || Date.now() > +env.UNTIL || ++n > 400) return new Response("no", { status: 404 });
  const { model, body } = await req.json(), t = Date.now();
  try { return Response.json({ r: await env.AI.run(model, body), ms: Date.now() - t }); }
  catch (e) { return Response.json({ ms: Date.now() - t, err: String((e && e.message) || e).slice(0, 400) }); }
} };
