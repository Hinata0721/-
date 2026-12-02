"""GitHub Pages に置く「移りました」のページを作る（鍵つきのサイトへ切り替えた後、古いアドレスに置く）。
使い方: python3 moved_page.py <出力フォルダ> <新しいアドレス(https://….workers.dev など)>"""
import html, os, re, sys

out, url = sys.argv[1], sys.argv[2].strip()
if not re.fullmatch(r"https://[A-Za-z0-9.-]+(/[A-Za-z0-9._~/-]*)?", url):
    url = ""  # 形のおかしい値は使わない（リンクなしのページにする）
os.makedirs(out, exist_ok=True)
link = f'<p><a class="b" href="{html.escape(url)}">新しいアドレスへ</a></p>' if url else ""
page = f"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>移転しました｜競艇3連単予想</title>
<style>body{{margin:0;background:#eef8fd;color:#132a44;font:16px/1.8 system-ui,-apple-system,sans-serif;display:grid;place-items:center;min-height:100vh}}
div{{background:#fff;border-radius:18px;padding:28px 30px;margin:16px;max-width:420px;box-shadow:0 2px 12px #0b72c41f}}
h1{{font-size:20px;margin:0 0 8px;color:#0b72c4}}a.b{{display:inline-block;margin-top:8px;background:linear-gradient(135deg,#0b72c4,#2aa6e0);color:#fff;text-decoration:none;font-weight:700;padding:12px 22px;border-radius:12px}}</style>
</head><body><div><h1>このサイトは移転しました</h1>
<p>競艇3連単予想は、鍵（パスワードと Face ID）のかかった新しいアドレスに移りました。</p>{link}</div></body></html>"""
for name in ("index.html", "404.html"):
    with open(os.path.join(out, name), "w", encoding="utf-8") as f:
        f.write(page)
