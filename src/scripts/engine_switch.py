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
    # 2つ目の切り替え（2026-12-21 ユーザーの決定「切り替えて」：12月22日から本番を20R版に）。上書き前の値は "prod_before2" に残す。
    # 戻すとき：engine_config.json から "switch2" を消す（次の更新から v2.2 の混ぜた形に戻る）
    sw2 = cfg.get("switch2")
    if sw2 and day >= str(sw2["from"]):
        cfg["prod_before2"] = {k: cfg.get(k) for k in sw2["set"]}
        cfg.update(sw2["set"])
        cfg["_switched2"] = str(sw2["from"])
    # 3つ目の切り替え（2026-12-24 ユーザーの決定「切り替えよう」：12月25日から本番を全部入り13点の25R線に）。上書き前の値は "prod_before3" に残す。
    # 戻すとき：engine_config.json から "switch3" を消す（次の更新から20R版に戻る）
    sw3 = cfg.get("switch3")
    if sw3 and day >= str(sw3["from"]):
        cfg["prod_before3"] = {k: cfg.get(k) for k in sw3["set"]}
        cfg.update(sw3["set"])
        cfg["_switched3"] = str(sw3["from"])
    # 4つ目の切り替え（新モデル sim56。ユーザーの公開のOKを受けて入れる）。上書き前の値は "prod_before4" に残す。
    # 戻すとき：engine_config.json から "switch4" を消す（次の更新から25R線に戻る）
    sw4 = cfg.get("switch4")
    if sw4 and day >= str(sw4["from"]):
        cfg["prod_before4"] = {k: cfg.get(k) for k in sw4["set"]}
        cfg.update(sw4["set"])
        cfg["_switched4"] = str(sw4["from"])
    return cfg
