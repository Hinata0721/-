# PC と GitHub の確率のずれを探すためのファイル（2026-11-26）

作り方: `YOSO_ROOT=$(pwd) python lab/debug_dump.py 2026-11-26`（PC で実行。モデルとルールは変えていない）

| ファイル | 中身 |
|---|---|
| `20261126/inputs.csv.gz` | 1行＝1艇。モデルが読む全部の列（ネットの76項目、LightGBM の項目と ctx、見送り判定の列）。予想に渡したそのままの値 |
| `20261126/hist.npz` | 履歴の特徴：S (レース,6,15,26)・sday（日番号、2000-01-01=0）・sjcd・ok（その位置に走があるか）・tobans・jcd・rno |
| `20261126/probs_parts.npz` | C_final（混ぜた確率）、C_nn（履歴ネット30回）、C_gbm（LightGBM 9回）。順番は jcd・rno |
| `20261126/probs.csv.gz` | 1行＝1レース：3連単120通りの確率（混ぜたもの）と、ネット・LightGBM それぞれの1着確率 |
| `20261126/provenance.json` | 使ったデータファイル（大きさ・sha256・行数・最終日）、その日より前の k_boats の行数とハッシュ、レーティングの基準日、ライブラリの版 |

## 比べ方（ずれがどこで入るかを順に絞る）
1. `inputs.csv.gz` と GitHub 側の入力を、(jcd, rno, lane) ごと・列ごとに比べる。違う列がそのまま原因の候補。
2. 入力が同じなら `hist.npz` を比べる（k_boats の違い）。
3. 両方同じなら `C_nn`・`C_gbm` のどちらがずれるかを見る（計算の違い）。

## PC 側で思い当たる違い
- **展示タイム・風・波の出どころ（いちばん怪しい）**:
  - PC の `work/features.parquet` は、公式の競走成績ファイル（K）にある展示タイム・風・波を使っている（`features.py` 冒頭のメモのとおり「直前情報とほぼ同じ」の近似）。
  - 本番の `predict.py` は、その日の直前情報のページの値を使う。
  - GitHub 側で 11/26 の入力を直前情報（キャッシュ）から作ったなら、`ex_time`・`ex_rank`・`ex_diff`・`ex_dev`・`wind`・`wave` が少し違い、確率が少しずれる。見送り（風4m超）や点数の境目にあるレースだけ、判定が変わる。
  - 学習も本番と同じく K の値で行っている。
- **データの版**:
  - PC のデータは main の `ab86804e`（refresh 2026-12-06T15:16Z）時点の raw ファイルを、PC で `parse.py` → `features.py` したもの。
  - 各ファイルの sha256 は `provenance.json` にある。その後 GitHub 側で raw や k_boats が直っていれば違いが出る。
- **レーティング**:
  - PC は `mixmodel.rating_state`（11/25 までの 1,632,684 行）を使い、キャッシュは `work/lab_rating_cache.npz`。
  - GitHub 側の `work/mix/rating_state.npz` の基準日と行数が違えば、`rt_*` がずれる。
- **Windows の文字コード**: `features.py` は PYTHONUTF8=1 なしだと場の特徴（v_*）を飛ばす（cp932 エラー）。PC の最終データには v_* が入っていることを確認済み（99.9%）。GitHub（Linux）では起きない。
- **ライブラリ**: PC は pandas 3.1.1（本番は 3.1.2）。GitHub 側で同じ版にしても同じずれとのことなので、原因ではなさそう。
- **PC の中での一致**: PC の CPU 予想と GPU 学習時の予想の差は最大 3e-5。PC の中ではずれていない。
