"""シミュレーション入りの新モデル（sim56）の横の記録と、今の本番を、同じレース・同じ期間で比べる（2026-12-31〜。表示・購入・本番の判定には使わない）。
- sim56：snapshots/sim56/日付.jsonl の、各レースの締切前の最後の行。30R・19R・13R の3つの線
- 本番：work/live_record.json の同じレース（state が bet、実際の金額）。live_record.json は読むだけで書き換えない
- 年越し版（sim56-2）は snapshots/sim56/b/ に同じ形で
出力：snapshots/sim56/record.json, snapshots/sim56/b/record.json"""
import datetime as dt, glob, json, os
from live_rec_v3 import acc, add, fin
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())

LINES = ("30R", "19R", "13R", "30R_2", "19R_2", "13R_2")   # _2 は同じレース・同じ13点で、金額の配り方だけ違う（stake2 が記録された分だけ）

def main(D):
    last = {}
    for fn in sorted(glob.glob(f"{D}/????-??-??.jsonl")):
        for l in open(fn, encoding="utf-8"):
            try: x = json.loads(l)
            except ValueError: continue
            if "conf" in x and (x.get("deadline") or "99:99") >= x["rec"][11:16]: last[(x["day"], x["jcd"], x["rno"])] = x
    races = {(d["day"], d["jcd"], d["rno"]): d for d in json.load(open(f"{ROOT}/work/live_record.json", encoding="utf-8")).get("races") or []}
    A = dict(prod=acc(), old25=acc(), **{k: acc() for k in LINES}); by = {}; days = set(); pend = 0
    for k, x in sorted(last.items()):
        d = races.get(k)
        if d is None or not d.get("result") or d.get("tri_pay") is None: pend += 1; continue
        days.add(k[0]); pay = float(d["tri_pay"]); b = by.setdefault(k[0], dict(prod=acc(), old25=acc(), **{g: acc() for g in LINES}))
        for t in (A, b):
            if d.get("state") == "bet": add(t["prod"], k[0], d.get("combos") or [], d.get("stakes"), d["result"], pay)
            o = d.get("allin25") or {}   # 全部入り25R線（新モデルに切り替えた後も、切り替える前の本番と比べるため）
            if o.get("go") and o.get("stake"): add(t["old25"], k[0], o["combos"], o["stake"], d["result"], pay)
            for g, go in x["go"].items():
                if go: add(t[g], k[0], x["combos"], x["stake"], d["result"], pay)
                if go and x.get("stake2"): add(t[g + "_2"], k[0], x["combos"], x["stake2"], d["result"], pay)
    n = len(days); out = dict(updated=dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="minutes"), days=n, races=len(last) - pend, pending=pend, **{k: fin(v, n) for k, v in A.items()}, by_day={d: {k: fin(v, 1) for k, v in b.items()} for d, b in by.items()},
               note="どれも13点・1R 3,600円。sim56 が記録できたレースだけで、今の本番と3つの線を数える。お金は使わない記録")
    os.makedirs(D, exist_ok=True); tmp = f"{D}/record.json.tmp"; json.dump(out, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float); os.replace(tmp, f"{D}/record.json")
    print("sim56 まとめ", D[-8:], {k: (out[k]["races"], out[k]["hit"], out[k]["roi"]) for k in A}, "結果待ち", pend)

if __name__ == "__main__":
    main(f"{ROOT}/snapshots/sim56")
    if os.path.isdir(f"{ROOT}/snapshots/sim56/b"): main(f"{ROOT}/snapshots/sim56/b")   # 年越し版
