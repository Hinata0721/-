"""穴5点のうち最大1点だけを入れ替える2案。検証前に固定したルール。

入力はサイトが出した13点（本命3・抑え5・穴5の順）と、締切前に保存された
120通りの3連単オッズから作った市場確率だけ。結果・配当は使わない。
"""
from common import COMBOS, INDEX

RULES = {
    "version": 1,
    "drop": "穴5点（9〜13番目）のうち、締切前オッズの市場確率が一番低い1点。同じなら後ろの券",
    "head": {"name": "1着候補を補う", "min_win_prob": 0.15,
             "pick": "13点で1着に置いていない艇のうち、120通りのオッズから出した1着確率が一番高い艇。"
                     "その艇を1着にした券のうち市場確率が一番高い1点を入れる"},
    "third": {"name": "3着候補を補う", "min_third_share": 0.15,
              "pick": "本命3点にある1着→2着の並びを保ち、その並びで13点にない3着のうち市場確率が一番高い1点を入れる。"
                      "発動はその並びの中での3着の割合が基準以上のとき"},
    "note": "当初は本命1の並びだけ・割合25%としたが、結果を見る前の発動数の確認で621件中6件しか発動しなかったため、"
            "採点前に本命3点の並び・割合15%へ広げた（発動数だけで決め、結果・配当は見ていない）",
    "common": "入れる券の市場確率が外す券より高いときだけ入れ替える。オッズの時刻を締切前と確認できないレースは元の13点",
}


def drop_index(site, market):
    """外す券の位置（9〜13番目のどれか、0始まり）。"""
    return min(range(8, 13), key=lambda i: (market[INDEX[site[i]]], -i))


def head_candidate(site, market):
    heads = {c[0] for c in site}
    win = {b: 0.0 for b in "123456"}
    for i, c in enumerate(COMBOS):
        win[c[0]] += market[i]
    others = [b for b in "123456" if b not in heads]
    if not others:
        return None, 0.0
    b = max(others, key=lambda x: (win[x], -int(x)))
    pick = max((c for c in COMBOS if c[0] == b), key=lambda c: (market[INDEX[c]], -INDEX[c]))
    return pick, win[b]


def third_candidate(site, market):
    best = None
    for prefix in dict.fromkeys(c[:3] for c in site[:3]):
        pair = [c for c in COMBOS if c[:3] == prefix]
        total = sum(market[INDEX[c]] for c in pair)
        for c in pair:
            if c in site or total <= 0:
                continue
            v = (market[INDEX[c]], -INDEX[c], c, market[INDEX[c]] / total)
            if best is None or v[:2] > best[:2]:
                best = v
    if best is None:
        return None, 0.0
    return best[2], best[3]


def apply(plan, site, market):
    """(新しい13点, 発動したか, 入れた券, 外した券, 強さ) を返す。"""
    site = list(site)
    if market is None or len(site) != 13:
        return site, False, None, None, None
    if plan == "head":
        pick, strength = head_candidate(site, market)
        ok = pick is not None and strength >= RULES["head"]["min_win_prob"]
    else:
        pick, strength = third_candidate(site, market)
        ok = pick is not None and strength >= RULES["third"]["min_third_share"]
    if not ok:
        return site, False, None, None, strength
    j = drop_index(site, market)
    if market[INDEX[pick]] <= market[INDEX[site[j]]]:
        return site, False, None, None, strength
    new = site[:j] + site[j + 1:] + [pick]
    return new, True, pick, site[j], strength
