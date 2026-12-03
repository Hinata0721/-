"""（調査用・2026-12-03）スマホ版トップがレースごとに読み込むページ（サイト自身の読み込み先）で、オリジナル展示が取れるかを確かめる。
下関・若松で、トップ1回とレース1つ分を数回、間を2秒、curl の標準の名乗り。結果は checks/venue_probe7.txt（数字の並びだけ。名前は伏せる）"""
import re, sys
from check_venue_pages import SITES, text
from check_venue_probe import get
day = "20261203"
for j in (19, 20):
    base = SITES[j]; print(f"\n######## {j:02d}", flush=True)
    h, code, eff = get(base + "/sp/")
    reqs = list(dict.fromkeys(re.findall(r"data-req=['\"]([^'\"]*)['\"]", h)))
    cats = re.findall(r"<a[^>]*class=['\"][^'\"]*tab_category[^'\"]*['\"][^>]*>(.*?)</a>", h, re.S)
    sel = re.findall(r"<a[^>]*class=['\"][^'\"]*tab_race[^'\"]*selected[^'\"]*['\"][^>]*>", h)
    print("   data-req の値:", reqs[:20]); print("   選択中:", sel[:1])
    tagged = re.findall(r"<a([^>]*data-req=[^>]*)>(.*?)</a>", h, re.S)
    print("   タブ:", " | ".join(f"{text(l).strip()[:12]}:{re.findall(r'data-req=.([^\"\\x27]*)', a)}" for a, l in tagged[:12]))
    for req in [r for r in reqs if re.search(r"cyokuzen|tenji|original|before", r, re.I)][:3] or reqs[:2]:
        for run in ("0", "1", "2"):
            u = f"{base}/sp/ajax/ajax_yosou.php?targetday={day}&race=1&req={req}&run={run}"
            h2, c2, e2 = get(u); t2 = text(h2)
            i = max(t2.find("一周"), t2.find("周回"))
            nums = re.findall(r"\d+\.\d{2}", t2)
            print(f"- {req} run={run} → {c2} 長さ{len(t2)} 一周:{t2.count('一周')} まわり:{t2.count('まわり')} 直線:{t2.count('直線')} 小数の数:{len(nums)} 例:{nums[:12]}")
            if i >= 0: print("    見出し:", re.sub(r"[一-龥ぁ-んァ-ヶー々]{2,}\s[一-龥ぁ-んァ-ヶー々]{1,}", "（名前）", t2[max(0,i-40):i+60]))
