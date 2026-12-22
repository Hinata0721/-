"""一回だけの直し（2026-12-22 ユーザーの指摘「理由欄だけ旧設定のまま」）。
12月22日から本番になった20R版（engine20＝pool20）で判定したレースの、すでに記録した理由欄（work/pred_detail/日付.json の explain）だけを直す。
- 自信度の基準：v2.2 の 75.5% と書いていたのを、実際に使った 20R版の線（work/pool20.json の thr、73.9%）に。合否（ok）も実際の線で付け直す
- 金額の説明：「確率の5乗に比例」→「確率の6乗に比例」
- 確率の説明に Trio20 と半々で混ぜていることを足す
予想・判定・買い目・金額・記録（live_log・live_record）は触らない。Trio20 が出せなかったレース（engine20＝fallback）は v2.2 の線と5乗が正しいので触らない。
使い方：python src/scripts/fix_explain_pool20.py 2026-12-22 [2026-12-23 ...]"""
import json, os, re, sys
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
W = os.path.join(ROOT, "work")
THR = float(json.load(open(f"{W}/pool20.json", encoding="utf-8"))["thr"])
NEW = f"{THR * 100:.1f}%"
OLD_RE = re.compile(r"(基準 ?|（)75\.5%")
MIX = "確率は、2つのAIを混ぜた確率に、展示・今節の機力・スタート・進入の傾向の補正をかけたものです。"
T20 = "さらに別の独立したモデル（Trio20）の確率と半々で混ぜています。"


def fix_text(s):
    return OLD_RE.sub(lambda m: m.group(1) + NEW, s).replace("確率の5乗に比例", "確率の6乗に比例")


def fix_one(v):
    ex = v.get("explain")
    if v.get("engine20") != "pool20" or not isinstance(ex, dict): return False
    before = json.dumps(ex, ensure_ascii=False)
    conf = v.get("conf")
    for c in ex.get("checks") or []:
        if c.get("label") == "自信度":
            c["rule"] = fix_text(c.get("rule", ""))
            if conf is not None: c["ok"] = bool(conf >= THR)
    if isinstance(ex.get("head"), str):
        ex["head"] = fix_text(ex["head"])
    pl = ex.get("plan") or {}
    lines = pl.get("lines") or []
    for i, l in enumerate(lines):
        l = fix_text(l)
        if MIX in l and T20 not in l: l = l.replace(MIX, MIX + T20)
        lines[i] = l
    return json.dumps(ex, ensure_ascii=False) != before


def main(days):
    for day in days:
        fn = f"{W}/pred_detail/{day}.json"
        if not os.path.exists(fn): print("なし", fn); continue
        d = json.load(open(fn, encoding="utf-8")); n = sum(fix_one(v) for v in d.values())
        tmp = fn + ".tmp"; json.dump(d, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"), default=float); os.replace(tmp, fn)
        print(day, "直したレース", n, "/", len(d))


if __name__ == "__main__":
    main(sys.argv[1:])
