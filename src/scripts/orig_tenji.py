"""オリジナル展示（一周・まわり足・直線）を、場のサイトから控えめに集める（2026-12-03 ユーザーの依頼で開始。分析用で、予想・表示・購入には使わない）。
- 対象は、利用条件と robots.txt を確かめた場（SOURCES）。桐生・福岡は 2026-12-06 から試し（TRIAL、形が違えば1日3ページで止まる）。浜名湖・宮島（転載・送信の禁止）と大村（選手コメントの利用禁止）は対象外。
- 取り方：締切の14分前〜2分後のレースだけ、1レース最大3回、1回の更新で最大6ページ、間を2秒あけ、curl の標準の名乗りで取る。
- 残すのは、レース内の順位と、いちばん速い艇との差（秒）だけ。元のページやタイムそのもの・選手名は残さない（公開リポジトリのため）。
  出力: work/orig_tenji.jsonl（1行1レース）、work/orig_tenji_state.json（その日の取得回数）"""
import os, re, json, time, subprocess, datetime as dt
ROOT = os.environ.get("YOSO_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
W = ROOT + "/work"
JST = dt.timezone(dt.timedelta(hours=9))
# 場コード → そのレースのページ（race にレース番号）。調べた結果は docs/DATA_SPEC.md
SOURCES = {11: "https://www.boatrace-biwako.jp/sp/index.php?page=yosou-cyokuzen&race={rno}",
           # 2026-12-06 追加（びわこと同じ作りのスマホ版。robots.txt は /sp/ を止めていない）。形が違う日は TRIAL_MISS 回で止める
           1: "https://www.kiryu-kyotei.com/sp/index.php?page=yosou-cyokuzen&race={rno}",
           22: "https://www.boatrace-fukuoka.com/sp/index.php?page=yosou-cyokuzen&race={rno}"}
TRIAL = {1, 22}      # 読み取れることをまだ本物で確かめていない場
TRIAL_MISS = 3       # その日、1つも読み取れないまま「見出しなし・形違い」がこの回数になったら、その日はその場を取りに行かない
EXCLUDED = {6: "利用条件で転載・送信を禁止", 17: "利用条件で転載・送信を禁止", 24: "利用条件で選手コメントの利用を禁止"}
MAX_PAGES, MAX_TRIES, BEFORE, AFTER = 6, 3, 14, 2
ROW = re.compile(r"(?<![\d.])([1-6]) (\d{2,3}\.\d) (-?\d\.\d) (\d\.\d{2}|-) (\d{2}\.\d{2}|-) (\d\.\d{2}|-) (\d\.\d{2}|-)(?: \d\.\d)?(?![\d.])")

def fetch(u):
    time.sleep(2)
    r = subprocess.run(["curl", "-sS", "-m", "20", "-L", "-w", "\n__CODE__%{http_code}", u], capture_output=True)
    b = r.stdout
    m = re.search(rb"\n__CODE__(\d+)$", b)
    code = int(m.group(1)) if m else 0
    b = b[:m.start()] if m else b
    for enc in ("utf-8", "cp932"):
        try: return code, b.decode(enc)
        except UnicodeDecodeError: pass
    return code, b.decode("utf-8", "replace")

def text(h):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", re.sub(r"(?is)<(script|style).*?</\1>", " ", h)))

def parse(h):
    """表の6艇分を返す。形が想定と違えば None（その時は何も残さない）"""
    t = text(h)
    i = t.find("オリジナル展示"); k = t.find("計測内容", i)
    if i < 0: return None, "見出しなし"
    seg = t[i:k if k > 0 else i + 3000]
    if not all(w in seg for w in ("一周", "まわり足", "直線")): return None, "列名なし"
    rows = {}
    for m in ROW.finditer(seg):
        w = int(m.group(1))
        if w in rows: break
        f = lambda s: None if s == "-" else float(s)
        rows[w] = dict(lap=f(m.group(5)), turn=f(m.group(6)), straight=f(m.group(7)))
    if sorted(rows) != [1, 2, 3, 4, 5, 6]: return None, f"行が6つでない({len(rows)})"
    return rows, None

def derive(rows):
    """各項目のレース内順位（速い順、同タイムは同順位）と、いちばん速い艇との差（秒）"""
    out = []
    for w in range(1, 7): out.append(dict(waku=w))
    for key in ("lap", "turn", "straight"):
        vals = [rows[w][key] for w in range(1, 7)]
        ok = [v for v in vals if v is not None]
        for w, v in zip(range(1, 7), vals):
            out[w - 1][key + "_rank"] = (1 + sum(1 for x in ok if x < v)) if v is not None else None
            out[w - 1][key + "_diff"] = round(v - min(ok), 2) if v is not None else None
    return out

def main():
    try: live = json.load(open(W + "/live_today.json"))
    except Exception as e:
        print("orig_tenji: 今日のレース一覧なし", e); return
    day = str(live.get("day")); now = dt.datetime.now(JST)
    sf = W + "/orig_tenji_state.json"
    try: st = json.load(open(sf))
    except Exception: st = {}
    if st.get("day") != day: st = dict(day=day, tries={}, done=[])
    st.setdefault("miss", {})
    pages = 0; got = 0
    for r in sorted(live.get("races", []), key=lambda x: (x.get("deadline") or "", x["jcd"], x["rno"])):
        j, n, d = int(r["jcd"]), int(r["rno"]), r.get("deadline")
        if j not in SOURCES or not d: continue
        if j in TRIAL and st["miss"].get(str(j), 0) >= TRIAL_MISS and not any(k.startswith(f"{j}-") for k in st["done"]): continue
        key = f"{j}-{n}"
        if key in st["done"] or st["tries"].get(key, 0) >= MAX_TRIES: continue
        hh, mm = map(int, d.split(":"))
        dl = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        mins = (dl - now).total_seconds() / 60
        if not (-AFTER <= mins <= BEFORE): continue
        if pages >= MAX_PAGES: break
        pages += 1; st["tries"][key] = st["tries"].get(key, 0) + 1
        code, h = fetch(SOURCES[j].format(rno=n))
        if code != 200:
            print(f"orig_tenji: {j}場{n}R 応答{code}"); continue
        rows, why = parse(h)
        if rows is None:
            st["miss"][str(j)] = st["miss"].get(str(j), 0) + 1
            print(f"orig_tenji: {j}場{n}R まだ・形違い（{why}）"); continue
        if all(rows[w][k] is None for w in rows for k in ("lap", "turn", "straight")):
            print(f"orig_tenji: {j}場{n}R 未計測"); continue
        rec = dict(day=day, jcd=j, rno=n, deadline=d, at=now.strftime("%H:%M"), min_before=round(mins, 1),
                   n_ok=sum(1 for w in rows if rows[w]["lap"] is not None), boats=derive(rows))
        with open(W + "/orig_tenji.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        st["done"].append(key); got += 1
    json.dump(st, open(sf, "w"), ensure_ascii=False)
    print(f"orig_tenji: {pages}ページ取得、{got}レース記録（今日の記録 {len(st['done'])}レース）")

if __name__ == "__main__":
    main()
