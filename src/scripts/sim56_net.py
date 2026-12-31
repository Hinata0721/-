"""学習済みの網を numpy だけで動かす（torch なし）。Net＝人気の先読み（q̂）、Sim＝レースの流れのシミュレーション"""
import itertools
import numpy as np
from scipy.special import erf
P = np.array(list(itertools.permutations(range(6), 3))); A_, B_, C_ = P.T
AM = np.zeros((126, 120), np.float32)
for c_, (a_, b_, d_) in enumerate(P):
    for q_ in (3 * a_, 3 * b_ + 1, 3 * d_ + 2, 18 + 6 * a_ + b_, 54 + 6 * a_ + d_, 90 + 6 * b_ + d_): AM[q_, c_] = 1.
R2 = np.float32(np.sqrt(2.))
def gelu(x): return x * (.5 * (1 + erf(x / R2))).astype(np.float32)
def lin(W, n, x): y = x @ W[n + ".weight"].T; return y + W[n + ".bias"] if n + ".bias" in W else y
def ln(W, n, x): m = x.mean(-1, keepdims=True); v = x.var(-1, keepdims=True); return (x - m) / np.sqrt(v + 1e-5) * W[n + ".weight"] + W[n + ".bias"]
def mix(W, n, h):
    N, _, d = h.shape; x = ln(W, n + ".n1", h); g = W[n + ".w"].shape[0]; y = np.einsum('gij,njgk->nigk', W[n + ".w"], x.reshape(N, 6, g, d // g), optimize=True).reshape(N, 6, d); m = np.broadcast_to(x.mean(1, keepdims=True), x.shape)
    h = h + gelu(lin(W, n + ".o", np.concatenate([x, y, m], 2))); return h + lin(W, n + ".f.3", gelu(lin(W, n + ".f.0", ln(W, n + ".n2", h))))
def lse(x, ax): m = x.max(ax, keepdims=True); return np.squeeze(m, ax) + np.log(np.exp(x - m).sum(ax))
def rac_ix(kp, tb): i = np.minimum(np.searchsorted(kp, tb), len(kp) - 1); return np.where(kp[i] == tb, i + 1, 0)
def recent(W, n, h, hs):
    """直近の走りを1走ずつ見て、今のレースに合わせた重みで足す（1レースずつ）"""
    F, rel, ll, mask = hs; e = W[n + ".v.weight"].shape[1]; hd = W[n + ".q.weight"].shape[0] // e; x = ln(W, n + ".n", lin(W, n + ".a.2", gelu(lin(W, n + ".a.0", np.concatenate([F, rel], -1)))) + W[n + ".ln.weight"][ll]); L = x.shape[1]
    w = (lin(W, n + ".k", x).reshape(6, L, hd, e) * lin(W, n + ".q", h).reshape(6, 1, hd, e)).sum(-1) / e ** .5; w = np.where(mask[..., None], w, -1e4); w = np.exp(w - w.max(1, keepdims=True)); w /= w.sum(1, keepdims=True); y = np.einsum('ilh,ile->ihe', w, lin(W, n + ".v", x)) * mask.any(1)[:, None, None]; return lin(W, n + ".o", y.reshape(6, -1).astype(np.float32))
def enc(W, X, j, tb, hs=None):
    h = lin(W, "inp.3", gelu(lin(W, "inp.0", X.astype(np.float32)))) + W["lane.weight"][None] + W["ven.weight"][j][:, None] + lin(W, "rp", W["rac.weight"][rac_ix(W["kp"], tb)]); k = 0
    if "h1.v.weight" in W: q = ln(W, "hn", h); h = h + np.stack([recent(W, "h1", q[n], hs[n][0]) + recent(W, "h2", q[n], hs[n][1]) for n in range(len(X))])
    while f"enc.{k}.w" in W: h = mix(W, f"enc.{k}", h); k += 1
    return ln(W, "nm", h)
def energy(W, t, u, rk):
    n = len(t); l = lin(W, "l", t).reshape(n, 6, 3, rk).transpose(0, 2, 1, 3); r = lin(W, "r", t).reshape(n, 6, 3, rk).transpose(0, 2, 3, 1); return np.concatenate([u.reshape(n, 18), ((l @ r) / np.float32(rk ** .5)).reshape(n, 108)], 1) @ AM + W["lb"]
def net_lp(W, X, j, tb): h = enc(W, X, j, tb); L = energy(W, h, lin(W, "u", h), W["l.weight"].shape[0] // 3); return L - lse(L, 1)[:, None]

def sim_lp(W, X, j, tb, keys, draws=2000, chunk=500, seed=56, hs=None):
    """1レースごとに進入順→スタート→着順を draws 回引いて平均した対数確率。乱数はレース番号で固定（何回計算しても同じ答え）"""
    h = enc(W, X, j, tb, hs); a = lin(W, "st", h); mu = a[..., 0] * .05 + .16; sg = .02 + .05 * np.log1p(np.exp(a[..., 1] + .5)); g = lin(W, "g", h); u0 = lin(W, "u0", h); en = lin(W, "en", h)[..., 0] * 4; L = np.tril(W["ch"]); L = L / np.linalg.norm(L, axis=1, keepdims=True)
    rk = W["l.weight"].shape[0] // 3; TT = (W["T"][:, A_, B_, 0] + W["T"][:, A_, C_, 1]).T + W["kl"][A_]; out = np.zeros((len(X), 120)); sk = "sk.weight" in W
    if sk: b_ = lin(W, "sk", h); ep = .6 * np.tanh(b_[..., 0]); dl = np.exp(.4 * np.tanh(b_[..., 1]))
    for n in range(len(X)):
        rg = np.random.default_rng([seed, int(keys[n])]); s = np.zeros(120); cs = np.zeros(6); done = 0
        while done < draws:
            B = min(chunk, draws - done); done += B; e = rg.standard_normal((B, 6), np.float32) @ L.T; e = np.sinh((np.arcsinh(e) + ep[n]) / dl[n]) if sk else e; y = np.clip(mu[n] + sg[n] * e, -.05, .6).astype(np.float32); o = np.argsort(-(en[n] - np.log(-np.log(rg.random((B, 6)).clip(1e-9, 1 - 1e-7)))), 1)
            c = np.take_along_axis((y - .16) / .07, o, 1); lf = np.concatenate([c[:, :1] * 0, c[:, :-1]], 1); rt = np.concatenate([c[:, 1:], c[:, -1:] * 0], 1); m = c.mean(1, keepdims=True); inn = np.minimum.accumulate(c, 1); z = np.stack([c, c - lf, c - rt, c - m, c - c[:, :1], c - inn], 2).clip(-5, 5).astype(np.float32); ps = np.argsort(o, 1); z = np.take_along_axis(z, ps[:, :, None], 1)
            t = g[n][None] * (1 + lin(W, "zg", z)) + lin(W, "z", z) + W["ce.weight"].T[ps]; t = ln(W, "n2", mix(W, "m", t)); b = energy(W, t, lin(W, "u", t) + u0[n], rk); q = lin(W, "k", t).reshape(B, 6, 3, 5)
            J = b[:, :, None] + q[:, A_, 0] + q[:, B_, 1] + q[:, C_, 2] + TT[None]; J = J - J.max((1, 2), keepdims=True); p = np.exp(J); p = p.sum(2); p /= p.sum(1, keepdims=True); s += p.sum(0)
        out[n] = np.log(np.maximum(s / draws, 1e-30))
    return out
def load(fn):
    with np.load(fn, allow_pickle=False) as z: return {k: (z[k].astype(np.float32) if z[k].dtype.kind == "f" else z[k]) for k in z.files}
