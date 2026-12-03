# 競艇 3連単 的中重視予想（v1.6）

公式データ（boatrace.jp・公式ダウンロード）を中心に、自信度の高いレースだけ3連単12点の予想を出すサイトです。
このフォルダをそのまま GitHub リポジトリにすれば、GitHub Actions で10分ごとに更新し、GitHub Pages で公開できます。

## 現在の成績（バックテスト・最終テスト 2026-01-01〜2026-11-30）

| 項目 | 現在 | 目標 | 判定 |
|---|---|---|---|
| 的中率 | 81.1%（95%区間 78.7〜83.3%） | 80% | 点推定は到達。区間の下限は80%未満 |
| 回収率 | 82.5% | 90% | **未達成** |
| 予想レース数 | 1,133R | — | — |
| 見送り率 | 97.8% | — | — |

## 読む順番

1. **docs/MIGRATION.md** … 移行の手順（あなたがやること／Claude が GitHub 連携でできること）
2. **docs/RETRAIN.md** … 再学習（重みの更新）の手順
3. docs/DATA_SPEC.md … データの取得元・形式・取れない項目・保存先・未確認事項
4. docs/MODEL.md … モデル・閾値・特徴量の定義

## 中身（チェックリスト）

| 必要なもの | 場所 | 入っているか |
|---|---|---|
| ソース一式 | `src/scripts/*.py`（本番）、`src/scripts/history/`（過去の検証用）、`src/site/template.html`、`src/refresh.sh` | ✓ |
| モデルの重み | `work/win_model_B.txt`（LightGBM） | ✓ |
| 閾値・設定 | `work/engine_config.json`（自信度の線 thr、PL指数 a/b、特徴量セット、版、採否の記録） | ✓ |
| 特徴量の定義 | `docs/MODEL.md`、`src/scripts/features.py`（FEATS / FEATS_V2 / FEATS_V3 / VENUE_FEATS） | ✓ |
| 検証データ | `data/`（レース別バックテスト、全レースの予測、直前情報、金額配分の比較、特徴量の効き具合、全レース結果） | ✓ |
| 本番の検証集計 | `work/bt_valid_current.parquet`, `work/bt_test_current.parquet`, `work/bt_totals.json`, `work/model_compare/` | ✓ |
| 学習・予想に使う元データ | `raw/K`（競走成績）、`raw/B`（番組表）2022-01-01〜、`raw/tide`（気象庁 潮位表）2022〜2026 | ✓ |
| データ取得の仕様 | `docs/DATA_SPEC.md` | ✓ |
| スナップショット保存 | `src/scripts/snapshot.py`（保存先 `snapshots/`、形式は DATA_SPEC.md 10章） | ✓ |
| ライブ実績の記録 | `work/live_log.jsonl`, `work/live_record.json`（形式は DATA_SPEC.md 12章） | ✓ |
| GitHub Actions | `.github/workflows/refresh.yml`（10分ごと）、`.github/workflows/retrain.yml`（手動） | ✓（未テスト。MIGRATION.md の手順で確認） |
| 依存パッケージ | `requirements.txt` | ✓ |

## 自動で動くもの

| いつ | 何を | 設定 |
|---|---|---|
| 5分ごと（その日の最初の1Rの締切45分前〜24:59。番組表から決める。モーニングの日は7:47ごろ） | 予想の更新・結果照合・スナップショット保存・公開。3回続けて失敗したら Issue で通知 | `refresh.yml` |
| 毎週月曜 9:00 | 週報（ライブ実績・見送りの検証・変更の有無）を Issue で通知 | `weekly.yml` |
| 毎月2日 3:00 | 再学習・金額配分の再検証・展示データの検証・月報 | `monthly.yml` |

運用のきまりは docs/DATA_SPEC.md 15・16章。

## 手元のパソコンで動かす（確認用）

```bash
pip install -r requirements.txt
bash src/refresh.sh            # site/index.html ができる。ブラウザで開いて確認
```

`src/refresh.sh` はリポジトリの一番上を基準に動きます（環境変数 `YOSO_ROOT` で変更可）。

## 注意

- 20歳未満は舟券を購入できません。表示している成績は過去のもので、的中や利益を保証しません。
- 公式サイトへの取得は同時接続を抑えています。間隔を詰めないでください。
