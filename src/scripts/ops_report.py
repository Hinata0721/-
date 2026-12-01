"""週報・月報を作る。

  python src/scripts/ops_report.py weekly    # reports/weekly/YYYY-MM-DD.md（直近7日）
  python src/scripts/ops_report.py monthly   # reports/monthly/YYYY-MM.md（前月＋再学習・配分・展示の検証結果）

中身：ライブ実績（予想数・的中率・回収率）を目標80%／90%と並べ、届いていなければ「未達成」と書く。
      見送りの検証（見送りで逃した的中／見送って正解）、モデル・設定の変更の有無、自動更新の失敗回数。
回収率は12点を各100円とした場合（照合の記録と同じ基準）。
"""
import datetime as dt, glob, json, os, sys
from collections import defaultdict
ROOT = os.environ.get("YOSO_ROOT", os.getcwd())
JST = dt.timezone(dt.timedelta(hours=9))
W = f"{ROOT}/work"

REF = "目安（2026年1〜11月の検証）：的中率81.1%（95%区間78.7〜83.3%）／目標80%、回収率82.5%／目標90%（未達成）"

def wilson(k, n, z=1.96):
    if not n: return None, None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return c - h, c + h

def judge(v, target, k=None, n=None):
    if v is None: return f"—（予想なし）。{REF}"
    ci = ""
    if k is not None and n:
        lo, hi = wilson(k, n); ci = f"・95%区間 {lo*100:.1f}〜{hi*100:.1f}%"
    return f"{v*100:.1f}%／目標{target*100:.0f}%（{'到達' if v >= target else '未達成'}{ci}）"

def section_live(races, label):
    bets = [d for d in races if d["state"] == "bet" and d.get("result")]
    n = len(bets); k = sum(1 for d in bets if d["hit"])
    inv = 1200 * n; pay = sum(d["tri_pay"] for d in bets if d["hit"])
    skips = [d for d in races if d["state"] == "skip" and d.get("result") and d.get("combos")]
    miss = sum(1 for d in skips if d["result"] in d["combos"])
    big = sorted([d for d in skips if d["result"] in d["combos"]], key=lambda d: -d["tri_pay"])[:5]
    lines = [f"## {label}", "",
             f"- 予想したレース：{n}R{'（参考値：100R未満）' if n < 100 else ''}",
             f"- 的中率：{judge(k / n if n else None, 0.8, k, n)}",
             f"- 回収率：{judge(pay / inv if inv else None, 0.9) if n else '—（予想なし）'}",
             f"- 見送り：{len(skips)}R（うち12点に入っていた＝見送りで逃した的中 {miss}R、見送って正解 {len(skips) - miss}R）"]
    if big:
        lines.append("- 見送りで逃した的中のうち払戻が大きかったもの：" + "、".join(f"{d['day'][5:]} {d['venue']}{d['rno']}R {d['tri_pay']:,}円" for d in big))
    return lines

def main():
    kind = sys.argv[1]
    now = dt.datetime.now(JST); today = now.date()
    rec = json.load(open(f"{W}/live_record.json")) if os.path.exists(f"{W}/live_record.json") else dict(races=[], summary={})
    races = rec.get("races", [])
    if kind == "weekly":
        start = today - dt.timedelta(days=7); label = f"週報 {start}〜{today - dt.timedelta(days=1)}"
        out = f"{ROOT}/reports/weekly/{today}.md"
    else:
        first = today.replace(day=1); prev_last = first - dt.timedelta(days=1); start = prev_last.replace(day=1)
        label = f"月報 {start:%Y年%m月}"; out = f"{ROOT}/reports/monthly/{start:%Y-%m}.md"
    end = today if kind == "weekly" else first
    period = [d for d in races if str(start) <= d["day"] < str(end)]
    lines = [f"# {label}", "", f"作成：{now:%Y-%m-%d %H:%M}（日本時間）", ""]
    lines += section_live(period, "この期間のライブ実績") + [""]
    s = rec.get("summary") or {}
    lines += [f"## 開始からの通算", "", f"- 予想したレース：{s.get('n', 0)}R",
              f"- 的中率：{judge(s.get('hit'), 0.8, s.get('k'), s.get('n'))}", f"- 回収率：{judge(s.get('roi'), 0.9) if s.get('n') else '—（予想なし）'}", ""]
    sa = s.get("skip_analysis") or {}
    if sa:
        lines += ["## 見送りの検証（通算）", "", "| 見送りの理由 | 見送り | 見送りで逃した的中 | 見送って正解 | 仮に買っていた場合の回収率（均等） | 大きかった取り逃し |", "|---|---|---|---|---|---|"]
        for k, v in sa.items():
            lines.append(f"| {k} | {v['races']}R | {v['would_hit']}R | {v['correct_skip']}R | {(v['would_roi_equal'] or 0)*100:.1f}% | {v['big_missed']}R |")
        near = sa.get("自信度不足（基準まで3ポイント以内）")
        lines.append("")
        if near and near["races"]:
            lo, hi = wilson(near["would_hit"], near["races"])
            cur_roi = s.get("roi")
            verdict = ("サンプル不足（100R未満）のため判断しない" if near["races"] < 100 else
                       "緩める余地あり（検証期間・最終テストで確認してから変更）" if (near["would_hit_rate"] >= 0.8 and lo >= 0.75 and cur_roi is not None and near["would_roi_equal"] >= cur_roi)
                       else "緩める余地なし")
            lines += [f"**見送り条件を緩める余地**：自信度が基準まで3ポイント以内で見送った {near['races']}R を仮に買っていた場合、"
                      f"的中率 {near['would_hit_rate']*100:.1f}%（95%区間 {lo*100:.1f}〜{hi*100:.1f}%）／目標80%、回収率 {near['would_roi_equal']*100:.1f}%／目標90%"
                      f"（今の予想の回収率 {('%.1f%%' % (cur_roi*100)) if cur_roi is not None else '—'}）→ {verdict}", ""]
        else:
            lines += ["**見送り条件を緩める余地**：該当する見送りがまだありません", ""]
    vers = json.load(open(f"{W}/versions.json"))
    changed = [v for v in vers if v.get("date", "") >= str(start)]
    cfg = json.load(open(f"{W}/engine_config.json"))
    lines += ["## モデル・設定の変更", "", f"- 現在の版：v{cfg['version']}（モデル {cfg.get('model_file')}・金額配分 {cfg.get('stake', 'inv_odds')}）"]
    lines += [f"- 変更あり：v{v['version']}（{v['date']}）{v['note']}" for v in changed] or ["- この期間の変更：なし"]
    st = json.load(open(f"{ROOT}/ops/status.json")) if os.path.exists(f"{ROOT}/ops/status.json") else {}
    fails = [h for h in st.get("history", []) if h["at"] >= str(start)]
    lines += ["", "## 自動更新", "", f"- 失敗：{len(fails)}回（最後の成功 {st.get('last_success', '記録なし')}、現在の連続失敗 {st.get('consecutive_failures', 0)}回）"]
    runs = [r for r in st.get("runs", []) if r["at"] >= str(start)]
    by = defaultdict(int)
    for r in runs: by[r.get("event", "?")] += 1
    days = sorted({r["at"][:10] for r in runs if r.get("event") == "schedule"})
    lines.append(f"- 実行回数：定期実行 {by.get('schedule', 0)}回・push時 {by.get('push', 0)}回・手動 {by.get('workflow_dispatch', 0)}回（定期実行があった日 {len(days)}日）")
    if by.get("schedule", 0) == 0:
        lines.append("- **定期実行できていません**（push した時だけ動いている）。考えられる原因：GitHub の定期実行の遅延・停止、Actions の無効化、リポジトリが60日間活動なしで定期実行が止まった。"
                     "対策：Actions 画面で refresh が「disabled」になっていないか確認して有効化／Run workflow で手動実行／続く場合は外部の定期実行サービスから workflow_dispatch を呼ぶ方法に切り替える（DATA_SPEC.md 16章）")
    elif len(days) < 5 and kind == "weekly":
        lines.append(f"- 定期実行が一部の日しか回っていません（{len(days)}日）。GitHub 側の遅延の可能性。サイトの「データ更新」時刻がレース中に進んでいるか確認してください")
    if kind == "monthly":
        for name, f in (("再学習", None), ("金額配分の再検証", "stake_recheck_latest.json"), ("展示データの検証", "exhibit_check_latest.json"), ("12点の入替案（ライブ並行比較）", "live_compare_latest.json")):
            if f:
                p = f"{ROOT}/reports/{f}"
                rj = json.load(open(p)) if os.path.exists(p) else None
                lines.append(f"- {name}：" + ((rj.get("status") or rj.get("verdict") or "") if rj else "未実行"))
                if rj and f == "live_compare_latest.json" and rj.get("races"):
                    a_, b_ = rj["current"], rj["swap"]
                    lines.append(f"  - {rj['races']}R：本番 的中{a_['hit']*100:.1f}%・回収{a_['roi']*100:.1f}% ／ 入替案 的中{b_['hit']*100:.1f}%・回収{b_['roi']*100:.1f}%（入替あり{rj['races_swapped']}R、拾えた的中{rj['gained']}・落とした的中{rj['lost']}）")
                if rj and rj.get("results") and f == "stake_recheck_latest.json":
                    lines += ["", "| 方式（後半のレースで評価） | 予想 | 的中率／目標80%（95%区間） | 回収率／目標90% | 採用 |", "|---|---|---|---|---|"]
                    for nm, v in rj["results"].items():
                        e = v["second_half"]
                        if not e.get("races"): continue
                        lines.append(f"| {nm} | {e['races']}R | {e['hit']*100:.1f}%（{e['lo']*100:.1f}〜{e['hi']*100:.1f}%） | {e['roi']*100:.1f}%{'' if e['roi'] >= 0.9 else '（未達成）'} | {'採用' if v['adopt'] else '—'} |")
                    lines.append("")
            else:
                reps = sorted(glob.glob(f"{W}/retrain_report_*.json"))
                if reps:
                    r = json.load(open(reps[-1])); t1, t0 = r["result"]["new"]["test"], r["result"]["current"]["test"]
                    lines.append(f"- 再学習（{r['tag']}）：新モデル 的中{t1['hit']*100:.1f}%・回収{t1['roi']*100:.1f}% ／ 現行 的中{t0['hit']*100:.1f}%・回収{t0['roi']*100:.1f}% → {'切り替え' if r['adopt'] else '切り替えなし'}")
                else:
                    lines.append("- 再学習：未実行")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(out)

if __name__ == "__main__":
    main()
