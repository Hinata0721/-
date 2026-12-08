"""本番の切り替えを日付で入れる（2026-12-08 ユーザーの決定「直してから切替」）。

engine_config.json の "switch" に {"from": "YYYY-MM-DD", "set": {...}} があれば、その日以降の予想・サイトでは
"set" の値で設定を上書きする（predict.py と build_site.py が同じ関数を使う）。上書き前の値は "prod_before" に残す。
戻すとき：engine_config.json から "switch" を消す（または from を先の日付にする）。次の更新から元の本番に戻る。"""
import datetime as dt

JST = dt.timezone(dt.timedelta(hours=9))


def apply(cfg, day=None):
    sw = cfg.get("switch")
    if not sw or cfg.get("_switched"):
        return cfg
    day = str(day or dt.datetime.now(JST).date())[:10]
    if day < str(sw["from"]):
        return cfg
    cfg["prod_before"] = {k: cfg.get(k) for k in sw["set"]}
    cfg.update(sw["set"])
    cfg["_switched"] = str(sw["from"])
    return cfg
