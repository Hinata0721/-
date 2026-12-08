"""前検タイムと選手コメントを、各場の公式サイトから控えめに集める（2026-12-09 ユーザーの「集め始めて」で開始。分析用で、予想・表示・購入には使わない）。
- 対象は利用条件を確かめた場だけ。浜名湖・宮島（転載・送信の禁止）と大村（選手コメントの利用禁止）は取らない。
- 1回の実行で1場2ページまで（前検の表とコメント）。間を3秒以上、curl の標準の名乗り。403/429 はその場をその日は止める。
- 公開リポジトリなので、元のページ・タイムそのもの・文章・選手名は残さない。残すのは：
  前検 … 節の中の順位と、いちばん速い人との差（秒）、モーター・ボート番号
  コメント … 長さと、出足・行き足・伸び・回り足などの言葉ごとの良い(+1)／悪い(-1)の印、文の指紋（変わったかを見るだけ）
  出力: work/venue_zenken.jsonl, work/venue_comment.jsonl, work/venue_extra_state.json
ページの場所は checks/zenken_check.txt（2026-12-09 の調査）"""
import os, re, json, time, gzip, csv, hashlib, subprocess, datetime as dt, urllib.parse as up
ROOT = os.environ.get("YOSO_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
W = ROOT + "/work"
JST = dt.timezone(dt.timedelta(hours=9))
SITES = {1: "https://www.kiryu-kyotei.com", 3: "https://www.boatrace-edogawa.com", 5: "https://www.boatrace-tamagawa.com",
         8: "https://www.boatrace-tokoname.jp", 9: "https://www.boatrace-tsu.com", 10: "https://www.boatrace-mikuni.jp",
         11: "https://www.boatrace-biwako.jp", 12: "https://www.boatrace-suminoe.jp", 13: "https://www.boatrace-amagasaki.jp",
         14: "https://www.n14.jp", 15: "https://www.marugameboat.jp", 18: "https://www.boatrace-tokuyama.jp",
         19: "https://www.boatrace-shimonoseki.jp", 20: "https://www.wmb.jp", 21: "https://www.boatrace-ashiya.com",
         22: "https://www.boatrace-fukuoka.com", 23: "https://www.boatrace-karatsu.jp"}
EXCLUDED = {6: "利用条件で転載・送信を禁止", 17: "利用条件で転載・送信を禁止", 24: "利用条件で選手コメントの利用を禁止"}
# 2026-12-09 の調査で前検・コメントのページが見つからなかった場：2 戸田, 4 平和島, 7 蒲郡, 16 児島
JLC = {1, 5, 8, 9, 10, 11, 13, 14, 18, 19, 20, 21, 22, 23}
GAP = 3

def fetch(u):
    time.sleep(GAP)
    r = subprocess.run(["curl", "-sS", "-m", "25", "-L", "-w", "\n__CODE__%{http_code}", u], capture_output=True)
    b = r.stdout; m = re.search(rb"\n__CODE__(\d+)$", b)
    code = int(m.group(1)) if m else 0; b = b[:m.start()] if m else b
    for enc in ("utf-8", "cp932", "euc-jp"):
        try: return code, b.decode(enc)
        except UnicodeDecodeError: pass
    return code, b.decode("utf-8", "replace")

def text(h):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", re.sub(r"(?is)<(script|style).*?</\1>", " ", h))).strip()

def tobans():
    p = ROOT + "/data/fan/fan.csv.gz"
    if not os.path.exists(p): return None
    with gzip.open(p, "rt") as f:
        return {r["toban"].zfill(4) for r in csv.DictReader(f)}

def parse_zenken(h, known):
    """表の行から 登録番号・前検タイム・モーター・ボート を読む。順位と差に直して返す"""
    rows = []
    for tr in re.findall(r"(?is)<tr.*?</tr>", h):
        cells = [text(c) for c in re.findall(r"(?is)<t[hd][^>]*>(.*?)</t[hd]>", tr)]
        cells = [(re.match(r"(\d{4})\D", c + " ").group(1) if re.match(r"\d{4}\s*\D", c) and not re.fullmatch(r"\d{4}", c) else c) for c in cells]  # 「登番 名前」が1マスの場
        ti = [i for i, c in enumerate(cells) if re.fullmatch(r"\d{4}", c) and (known is None or c in known)]
        tm = [c for c in cells if re.fullmatch(r"[5-8]\.\d{2}", c)]
        if len(ti) != 1 or len(tm) != 1: continue
        ints = [c for c in cells[ti[0] + 1:] if re.fullmatch(r"\d{1,3}", c)]
        rows.append({"t": cells[ti[0]], "x": float(tm[0]), "motor": int(ints[0]) if ints else None,
                     "boat": int(ints[1]) if len(ints) > 1 else None})
    if len(rows) < 12: return None
    rows.sort(key=lambda r: r["x"]); best = rows[0]["x"]
    out = []
    for k, r in enumerate(rows, 1):
        out.append({"t": r["t"], "rank": k, "n": len(rows), "diff": round(r["x"] - best, 2), "motor": r["motor"], "boat": r["boat"]})
    return out

ASPECT = ["出足", "行き足", "伸び", "回り足", "乗り心地", "直線", "ターン", "スタート", "レース足", "足", "ペラ", "回転", "エンジン", "モーター"]
POS = ["良い", "良く", "良か", "いい", "よか", "よく", "強い", "強め", "上位", "節一", "戦える", "上々", "まずまず", "問題な", "悪くな", "上向", "仕上が", "力強", "出て", "来て", "合って"]
NEG = ["悪い", "悪く", "悪か", "弱い", "弱め", "劣", "下位", "重い", "物足りな", "イマイチ", "いまいち", "もう一つ", "もうひとつ", "厳し", "足りな", "負け", "合ってな", "出てな", "来てな", "ない感じ", "ダメ", "だめ"]

def tags(s):
    a, pos, neg = {}, 0, 0
    for part in re.split(r"[。、！!？?\n]|けど|が、", s):
        p = sum(part.count(w) for w in POS) - sum(part.count(w) for w in ("悪くな",))
        n = sum(part.count(w) for w in NEG)
        sc = (1 if p > n else -1 if n > p else 0)
        pos += sc > 0; neg += sc < 0
        for k in ASPECT:
            if k in part:
                if k == "足" and any(x in part for x in ("出足", "行き足", "回り足", "レース足")): continue
                a[k] = a.get(k, 0) + sc
                break
    return {"pos": pos, "neg": neg, "asp": a}

def names_by_venue(day):
    """直近の番組表（raw/B）から、場ごとの 名前→登録番号。コメントのページに登録番号が無い場のため"""
    import sys, glob, unicodedata
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from parse import parse_b
    d0 = dt.date.fromisoformat(day); out = {}
    for k in range(-8, 3):
        p = f"{ROOT}/raw/B/b{(d0 + dt.timedelta(days=k)).strftime('%y%m%d')}.lzh"
        if not os.path.exists(p): continue
        try: _, rows = parse_b(p)
        except Exception: continue
        for r in rows:
            nm = re.sub(r"\s", "", unicodedata.normalize("NFKC", r["name"]))
            if len(nm) >= 2: out.setdefault(r["jcd"], {})[nm] = str(r["toban"]).zfill(4)
    return out

def _segments(t, hits):
    """hits: (名前・番号の開始位置, 終わり位置, 登録番号)。次の人の開始までをその人のコメントとする"""
    out = {}
    for k, (i, e, tb) in enumerate(hits):
        seg = t[e: hits[k + 1][0] if k + 1 < len(hits) else min(len(t), e + 400)]
        if len(seg) < 8 or tb in out: continue
        g = tags(seg); g.update({"t": tb, "len": len(seg), "fp": hashlib.sha1(seg.encode()).hexdigest()[:10]})
        out[tb] = g
    v = list(out.values())
    ok = len(v) >= 6 and sorted(x["len"] for x in v)[len(v) // 2] >= 15  # 短すぎるのは選手の一覧などで、コメントではない
    return v if ok else None

def parse_comment(h, known, names=None):
    if not known: return None
    t = text(h)
    r = _segments(t, [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"(?<!\d)\d{4}(?!\d)", t) if m.group(0) in known])
    if r or not names: return r
    import unicodedata
    t = re.sub(r"\s", "", unicodedata.normalize("NFKC", t))
    hits = sorted((m.start(), m.end(), names[nm]) for nm in names for m in re.finditer(re.escape(nm), t))
    return _segments(t, hits)

def pages(j, base):
    if j in JLC:
        return [("zenken", base + "/modules/raceinfo/?page=index_timerank"), ("comment", base + "/modules/raceinfo/?page=index_racers_comment")]
    if j == 3:
        return [("zenken", base + "/modules/kouryaku/motor_cyusen.php")]
    return [("find", base + "/")]  # 住之江・丸亀：トップから前検のページを探す（日ごとに名前が変わる）

def main():
    now = dt.datetime.now(JST); day = now.strftime("%Y-%m-%d")
    sp = W + "/venue_extra_state.json"
    st = json.load(open(sp)) if os.path.exists(sp) else {}
    if st.get("day") != day: st = {"day": day, "refused": {}, "seen": st.get("seen", {})}
    known = tobans()
    try: nmap = names_by_venue(day)
    except Exception as e: nmap = {}; print("names_by_venue failed", e)
    log = {"at": now.isoformat(timespec="seconds"), "req": 0, "zenken": {}, "comment": {}, "refused": [], "miss": []}
    zf, cf = open(W + "/venue_zenken.jsonl", "a"), open(W + "/venue_comment.jsonl", "a")
    for j, base in SITES.items():
        if str(j) in st["refused"]: continue
        todo = pages(j, base)
        while todo:
            kind, u = todo.pop(0)
            code, h = fetch(u); log["req"] += 1
            if code in (403, 429):
                st["refused"][str(j)] = code; log["refused"].append(j); break
            if code != 200: log["miss"].append(f"{j}:{kind}:{code}"); continue
            if kind == "find":
                m = re.search(r'href="([^"]*zenken/zenken\d+\.htm)"', h)
                if m: todo.append(("zenken", up.urljoin(base + "/", m.group(1))))
                continue
            if kind == "zenken":
                r = parse_zenken(h, known)
                if not r: continue
                sig = hashlib.sha1(",".join(sorted(x["t"] for x in r)).encode()).hexdigest()[:10]
                key = f"z{j}:{sig}"
                if st["seen"].get(key): continue  # 同じ節は1回だけ
                st["seen"][key] = day
                zf.write(json.dumps({"day": day, "jcd": j, "meet": sig, "rows": r}, ensure_ascii=False) + "\n")
                log["zenken"][j] = len(r)
            else:
                import unicodedata
                tt = text(h); tn = re.sub(r"\s", "", unicodedata.normalize("NFKC", tt))
                log.setdefault("cdbg", {})[j] = [len(tt), sum(1 for m in re.finditer(r"(?<!\d)\d{4}(?!\d)", tt) if known and m.group(0) in known),
                                               sum(1 for nm in (nmap.get(j) or {}) if nm in tn), h.count("<table"), len(nmap.get(j) or {})]
                r = parse_comment(h, known, nmap.get(j))
                if not r: continue
                new = [x for x in r if not st["seen"].get(f"c{j}:{x['t']}:{x['fp']}")]
                for x in new: st["seen"][f"c{j}:{x['t']}:{x['fp']}"] = day
                if new:
                    cf.write(json.dumps({"day": day, "at": now.strftime("%H:%M"), "jcd": j, "rows": new}, ensure_ascii=False) + "\n")
                log["comment"][j] = len(new)
    zf.close(); cf.close()
    cut = (now - dt.timedelta(days=60)).strftime("%Y-%m-%d")
    st["seen"] = {k: v for k, v in st["seen"].items() if v >= cut}
    st.setdefault("runs", []); st["runs"] = (st["runs"] + [log])[-6:]
    json.dump(st, open(sp, "w"), ensure_ascii=False)
    print("venue_extra:", json.dumps(log, ensure_ascii=False))

if __name__ == "__main__":
    main()
