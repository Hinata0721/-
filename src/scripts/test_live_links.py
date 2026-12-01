import os as _os_root
ROOT = _os_root.environ.get("YOSO_ROOT", _os_root.getcwd())
import os, sys, json
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright
urls = json.loads(sys.argv[1])
px = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
proxy = None
if px:
    u = urlparse(px); proxy = {"server": f"{u.scheme}://{u.hostname}:{u.port}"}
    if u.username: proxy.update(username=u.username, password=u.password or "")
res = {}
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox", "--autoplay-policy=no-user-gesture-required"], proxy=proxy)
    ctx = b.new_context(ignore_https_errors=False, viewport={"width": 1280, "height": 900})
    for name, url in urls.items():
        pg = ctx.new_page(); info = {}
        try:
            pg.goto(url, wait_until="domcontentloaded", timeout=45000); pg.wait_for_timeout(9000)
            info["final_url"] = pg.url
            info["title"] = pg.title()
            info["video_tags"] = pg.evaluate("document.querySelectorAll('video').length")
            info["iframes"] = pg.evaluate("[...document.querySelectorAll('iframe')].map(f=>f.src).filter(Boolean).slice(0,5)")
            info["video_playing"] = pg.evaluate("[...document.querySelectorAll('video')].some(v=>v.readyState>=2 || v.currentTime>0)")
            txt = pg.evaluate("document.body.innerText.slice(0,400)")
            info["text"] = txt.replace("\n", " ")[:250]
            pg.screenshot(path=ROOT + f"/live_{name}.png")
        except Exception as e:
            info["error"] = str(e)[:200]
        res[name] = info; pg.close()
    b.close()
print(json.dumps(res, ensure_ascii=False, indent=1))
