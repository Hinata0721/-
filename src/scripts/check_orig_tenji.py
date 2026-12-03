"""（確認用・2026-12-03）orig_tenji.py の読み取りが本物のページで正しく動くかを、びわこの1レース分で確かめる。順位と差だけを出す。"""
import sys
import orig_tenji as o
rno = int(sys.argv[1]) if len(sys.argv) > 1 else 12
code, h = o.fetch(o.SOURCES[11].format(rno=rno))
rows, why = o.parse(h)
print("応答", code, "理由", why)
if rows:
    for b in o.derive(rows): print(b)
