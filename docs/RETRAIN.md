# 再学習（重みの更新）の手順

再学習は**月1回**、`.github/workflows/monthly.yml` が毎月2日 3:00（日本時間）に行います（Actions 画面から手動でも起動可）。
期間は自動で決まり（最終テスト＝前月末までの約11か月、検証＝その前の6か月）、良くなった場合だけ切り替えます。結果は毎回 `work/retrain_report_{日付}.json` と月報に残ります。
下の手順は、手動で行う場合や中身を確認したい場合のものです。

## 決まりごと

- 学習の開始日は **2022-01-01 で固定**（`src/scripts/retrain.py` の `TRAIN_FROM`）。前の年へ広げない（DATA_SPEC.md 11章）。
- 新しい月は後ろに足していく。期間は「最終テスト＝直近の約11〜12か月」「検証＝その前の6か月」「学習＝2022-01-01〜検証の前日」。
- 切り替えるのは、**同じ最終テスト期間で、新モデルの的中率が現行以上・回収率が現行より上・検証期間の当てはまりが現行以上**のときだけ（retrain.py が判定）。

## A. GitHub Actions で行う（おすすめ）

1. リポジトリの **Actions** タブ → 左の「retrain」→ **Run workflow**
2. 入力（例：2027年1月に行う場合）
   - valid_from：`2025-08-01`
   - test_from：`2026-02-01`
   - test_to：`2026-12-31`（前月末）
   - apply：最初は **オフ**（比較レポートだけ作る）
3. 終わったら、実行結果の「Artifacts」から `retrain-report` をダウンロードし、`retrain_report_<日付>.json` を開く
   - `result.current.test` と `result.new.test` の `hit`（的中率）・`roi`（回収率）・`n`（予想数）を比べる
   - `adopt` が `true` なら切り替え条件を満たしている
4. 切り替える場合は、同じ入力で **apply をオン**にしてもう一度実行。`work/engine_config.json`（version が上がる）、`work/win_model_<日付>.txt`、`work/versions.json` などがコミットされ、次の10分更新から新モデルで予想する
5. 所要時間：数十分〜数時間（候補レースの直前情報・オッズの過去ページを取り直すため。2回目以降はキャッシュで短くなる）

## B. 手元のパソコンで行う

```bash
cd boatrace-yoso                      # リポジトリの一番上
pip install -r requirements.txt
python src/scripts/daily_update.py   # ① 足りない番組表・競走成績を raw/ に取得
python src/scripts/retrain.py \
  --valid-from 2025-08-01 --test-from 2026-02-01 --test-to 2026-12-31     # ② 比較レポートだけ
#   → work/retrain_report_<日付>.json を確認
python src/scripts/retrain.py \
  --valid-from 2025-08-01 --test-from 2026-02-01 --test-to 2026-12-31 --apply --skip-parse   # ③ 良ければ切り替え
git add work && git commit -m "retrain" && git push        # ④ リポジトリに反映
```

retrain.py の中で行う順番：
1. `parse.py`：`raw/` → `work/k_*.parquet`, `work/b_*.parquet`
2. `features.py`：特徴量 → `work/features.parquet`（約250MB。リポジトリには入れない）
3. 新モデルを学習（特徴量セットは `engine_config.json` の `feats`、現在 FEATS_V3）
4. 現行モデルと新モデルを、同じ検証・最終テスト期間で、本番と同じ見送り条件・データ不足ルール・金額配分（払戻をそろえる）で比較
5. `work/retrain_report_<タグ>.json` に保存
6. `--apply` かつ条件を満たすときだけ、`engine_config.json`（model_file, thr, a, b, version）、`bt_*_current.parquet`、`bt_totals.json`、`versions.json` を更新

メモリは 8GB 程度あれば足ります（GitHub Actions の標準ランナーで動く想定。未テスト）。

## 動作確認の記録

- 2026-12-01、Claude の作業環境で `retrain.py --valid-from 2025-07-01 --test-from 2026-01-01 --test-to 2026-11-30 --skip-parse` を実行し、現行モデルの最終テスト（1,133R・的中率81.1%・回収率82.5%）が再現されることを確認（同じデータでは新旧が同じになり adopt=false）。
- GitHub Actions 上での実行（retrain.yml）は未テスト。

## うまくいかないとき

- `retrain_report` の `n` が極端に少ない：候補レースのページ取得に失敗している可能性。もう一度実行すると、取れていない分だけ取り直す
- エラーで止まった：ログを Claude に貼れば修正できます
