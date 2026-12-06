"""（確認用・2026-12-06）桐生・福岡など、びわこと同じ作りに見える場で、オリジナル展示の読み取りが本物のページで動くかを確かめる。
robots.txt の /sp/ に関わる行、ページの応答と、読み取れた順位と差だけを出す（名前・元のタイムは出さない）。curl の標準の名乗り、間を2秒。
  python3 check_orig_tenji2.py 22:1,2 1:1"""
import re, sys
import orig_tenji as o
SITE = {1: "https://www.kiryu-kyotei.com", 22: "https://www.boatrace-fukuoka.com"}
for arg in sys.argv[1:]:
    j, rs = arg.split(":"); j = int(j); base = SITE[j]
    print(f"\n######## {j:02d}", flush=True)
    c, h = o.fetch(base + "/robots.txt")
    lines = [l.strip() for l in h.splitlines() if re.match(r"(?i)\s*(user-agent|disallow|allow)", l)]
    print("robots.txt", c, "行:", lines[:20])
    for n in map(int, rs.split(",")):
        r = o.subprocess.run(["curl", "-sS", "-m", "20", "-L", "-o", "/dev/null", "-w", "%{http_code} %{url_effective}",
                              f"{base}/sp/index.php?page=yosou-cyokuzen&race={n}"], capture_output=True, text=True)
        print(f"- {n}R 行き先:", r.stdout.strip())
        o.time.sleep(2)
        c, h = o.fetch(f"{base}/sp/index.php?page=yosou-cyokuzen&race={n}")
        t = o.text(h)
        print(f"  応答{c} 長さ{len(t)} オリジナル展示:{t.count('オリジナル展示')} 一周:{t.count('一周')} まわり足:{t.count('まわり足')} 直線:{t.count('直線')} 未開催:{'nokaisai' in h or '開催がありません' in t}")
        scripts = re.findall(r"(?:src|url)\s*[:=]\s*['\"]([^'\"]+)", h)
        print("  読み込み先:", [s for s in scripts if re.search(r"ajax|json|php", s)][:6])
        heads = [o.text(x).strip()[:20] for x in re.findall(r"(?is)<(?:h\d|th|dt|li class=[^>]*tab[^>]*)[^>]*>(.*?)</", h)]
        print("  見出し・列名:", [x for x in dict.fromkeys(heads) if x and not re.search(r"[一-龥]{2,}\s[一-龥]{1,}", x)][:40])
        print("  展示:", t.count("展示"), "直前:", t.count("直前"), "準備中:", t.count("準備中"), "小数:", len(re.findall(r"\d\.\d{2}", t)))
        rows, why = o.parse(h)
        print("  読み取り:", why or "OK")
        if rows:
            for b in o.derive(rows): print("   ", b)
        else:
            i = t.find("オリジナル展示")
            if i >= 0:
                seg = re.sub(r"[一-龥ぁ-んァ-ヶー々]{2,}\s?[一-龥ぁ-んァ-ヶー々]{1,4}(?=\s)", "（名）", t[i:i + 400])
                print("   見出しの後:", seg)
