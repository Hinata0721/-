import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
"""外れの分析：結果が出たレースごとに「なぜ外れたか」を残し、たまったら傾向をまとめる。

- 対象：live_record.json の races（おすすめ＝bet、見送りの参考予想＝skip の両方。集計は別枠）
- レースごと：公式の競走成績（K ファイル）の着順・進入コース・スタート・決まり手・風・波・3連単の人気と、
  予想時点の記録（12点・軸艇・自信度・艇ごとの1着確率・展示の進入とスタート）を照らして、外れ方と理由のタグを付ける
- 傾向：タグごとの件数、条件ごと（自信度・風・決まり手・軸艇のコース・場）の当たり率を、おすすめ／見送りで分けて出す
- 結果は live_record.json の races[].miss と miss_trends に書く（reconcile.py が毎回作り直すので、毎回付け直す）
- 予想・おすすめ・買い目には使わない。再学習にも使わない（記録と振り返り用）
"""
import json, os, re, sys
from collections import defaultdict
sys.path.insert(0, ROOT + "/src/scripts")

W = ROOT + "/work"
MIN_TREND = 30   # この件数未満の区分は「参考」と表示する

def load_k(day):
    fn = ROOT + f"/raw/K/k{day[2:4]}{day[5:7]}{day[8:10]}.lzh"
    if not os.path.exists(fn): return None
    import parse
    races, boats = parse.parse_k(fn)
    R = {(r["jcd"], r["rno"]): dict(r, boats={}) for r in races}
    for b in boats:
        k = (b["jcd"], b["rno"])
        if k in R: R[k]["boats"][b["lane"]] = b
    return R

def analyze(d, k):
    """1レース分。d は予想の記録（結果つき）、k は公式の競走成績。"""
    combos = d.get("combos") or []
    res = d["result"]; r1, r2, r3 = (int(x) for x in res.split("-"))
    axis = int(combos[0].split("-")[0]) if combos else None
    hit = res in combos
    if hit: kind = "的中"
    elif r1 != axis: kind = "1着の読み違い（軸艇が1着を逃した）"
    elif not any(c.startswith(f"{r1}-{r2}-") for c in combos): kind = "2着の読み違い"
    else: kind = "3着の読み違い"
    tags = []
    B = (k or {}).get("boats", {})
    ab = B.get(axis, {}) if axis else {}
    wp = d.get("win_probs")
    # 1着の艇をモデルが何番手に見ていたか
    win_rank = None
    if wp and len(wp) == 6:
        order = sorted(range(6), key=lambda i: -wp[i]); win_rank = order.index(r1 - 1) + 1
    if not hit:
        fr = ab.get("finish_raw")
        if fr and not str(fr).isdigit():
            tags.append(f"軸艇{axis}号艇が{ {'F': 'フライング', 'L': '出遅れ', 'K': '欠場', 'S': '失格'}.get(str(fr)[0], '着外') }（{fr}）")
        if ab.get("course") and axis and ab["course"] != axis:
            tags.append(f"軸艇{axis}号艇の進入が{ab['course']}コースに変わった")
        moved = [l for l, b in B.items() if b.get("course") and b["course"] != l]
        if moved and not (ab.get("course") and ab["course"] != axis):
            tags.append("進入が枠なりでなかった（" + "・".join(f"{l}号艇{B[l]['course']}コース" for l in sorted(moved)) + "）")
        sts = {l: b.get("st_race") for l, b in B.items() if b.get("st_race") is not None}
        if axis in sts and sts:
            best = min(sts.values())
            if sts[axis] - best >= 0.05:
                tags.append(f"軸艇のスタートが遅れた（ST {sts[axis]:.2f}、最速 {best:.2f}）")
            if r1 in sts and r1 != axis and sts[r1] == best:
                tags.append(f"1着の{r1}号艇がトップスタート（ST {best:.2f}）")
        ex = d.get("ex_st") or {}
        ea = (ex.get(str(axis)) or ex.get(axis) or {}).get("st") if axis else None
        if ea is not None and axis in sts and sts[axis] - ea >= 0.08:
            tags.append(f"軸艇が展示より本番のスタートが遅い（展示 {ea:.2f}→本番 {sts[axis]:.2f}）")
        km = k.get("kimarite") if k else None
        if km and r1 != axis:
            tags.append(f"決まり手：{r1}号艇の{km}")
        wind, wave = (k or {}).get("wind"), (k or {}).get("wave")
        if (wind is not None and wind >= 5) or (wave is not None and wave >= 5):
            tags.append(f"風・波が強い（風{wind}m・波{wave}cm）")
        if win_rank and win_rank >= 3:
            tags.append(f"1着の{r1}号艇をモデルは{win_rank}番手と見ていた")
        pop = d.get("tri_pop") or (k or {}).get("tri_pop")
        if pop and pop >= 30:
            tags.append(f"人気薄の決着（3連単{pop}番人気）")
        if r1 >= 4:
            tags.append(f"外枠の{r1}号艇が1着")
    c = d.get("conf") or 0
    return dict(kind=kind, tags=tags, axis=axis, winner=r1, winner_rank=win_rank,
                axis_course=ab.get("course"), axis_st=ab.get("st_race"), kimarite=(k or {}).get("kimarite"),
                wind=(k or {}).get("wind"), wave=(k or {}).get("wave"), tri_pop=(k or {}).get("tri_pop"),
                conf_bin=("70%以上" if c >= .70 else "60〜70%" if c >= .60 else "50〜60%" if c >= .50 else "50%未満"))

def trends(rows):
    n = len(rows); h = sum(r["hit"] for r in rows)
    by_kind = defaultdict(int); by_tag = defaultdict(int)
    for r in rows:
        if not r["hit"]:
            by_kind[r["m"]["kind"]] += 1
            for t in r["m"]["tags"]:
                key = "決まり手：" + t.split("の")[-1] if t.startswith("決まり手") else re.sub(r"[1-6](号艇|コース)", r"〇\1", t.split("（")[0])
                by_tag[key] += 1
    def grp(key):
        g = defaultdict(lambda: [0, 0])
        for r in rows:
            v = key(r)
            if v is None: continue
            g[v][0] += 1; g[v][1] += r["hit"]
        return {k: dict(n=a, hit=b / a, ref=a < MIN_TREND) for k, (a, b) in sorted(g.items(), key=lambda x: -x[1][0])}
    wb = lambda w: None if w is None else ("0〜2m" if w <= 2 else "3〜4m" if w <= 4 else "5m以上")
    return dict(n=n, hit=h / n if n else None, misses=n - h, min_n=MIN_TREND,
                miss_kind=dict(sorted(by_kind.items(), key=lambda x: -x[1])),
                miss_tags=dict(sorted(by_tag.items(), key=lambda x: -x[1])[:15]),
                by_conf=grp(lambda r: r["m"]["conf_bin"]),
                by_wind=grp(lambda r: wb(r["m"]["wind"])),
                by_kimarite=grp(lambda r: r["m"]["kimarite"]),
                by_axis=grp(lambda r: f"軸{r['m']['axis']}号艇" if r["m"]["axis"] else None),
                by_venue=grp(lambda r: r["venue"]))

def main():
    fn = f"{W}/live_record.json"
    if not os.path.exists(fn): return
    rec = json.load(open(fn, encoding="utf-8"))
    races = rec.get("races") or []
    K = {}
    done = {"bet": [], "skip": []}
    for d in races:
        if not d.get("result") or not d.get("combos") or d.get("state") not in done: continue
        if d["day"] not in K: K[d["day"]] = load_k(d["day"])
        k = (K[d["day"]] or {}).get((d["jcd"], d["rno"]))
        try:
            d["miss"] = analyze(d, k)
        except Exception as e:
            d["miss"] = dict(error=str(e)[:100]); continue
        done[d["state"]].append(dict(hit=d["result"] in d["combos"], m=d["miss"], venue=d["venue"]))
    rec["miss_trends"] = dict(bet=trends(done["bet"]), skip=trends(done["skip"]),
                              note="外れたレースごとの理由（公式の競走成績と予想時点の記録から自動で判定）と、条件ごとの当たり率。"
                                   f"{MIN_TREND}R未満の区分は参考。予想・おすすめ・再学習には使っていない")
    json.dump(rec, open(fn, "w", encoding="utf-8"), ensure_ascii=False, default=float)
    t = rec["miss_trends"]
    print("miss_analysis", {s: (t[s]["n"], t[s]["misses"]) for s in ("bet", "skip")})

if __name__ == "__main__":
    main()
