# 6艇の出走表から13点すべてを作る通常モデル（研究）
PR #22の1点入替やPR #25の場別頻度モデルではない。全国/当地成績、モーター/ボートの2連率、級、年齢、体重、枠、場、レース番号を使い、出走表から120通り全部を採点する。欠損はゼロと混同しない。1着を仮定した2着、1・2着を仮定した3着の条件付きsoftmax。着順間の枠の関係と、先着艇と残り艇の選手・機材の情報の掛け合わせを学習する。13点・本命3/抑え5/穴5。市場併用版も120通り全体を確率で混ぜ、既存の12点や13点は新モデルの入力に使わない。

## 期間と結果
- 固定年次版：2022〜25年の218,812Rで学習。2026/12/7までの51,808Rで29,941的中（57.79%）、均等仮想回収率76.66%。前回PR #25の簡易研究モデルは同じ歴史データで24,847的中。歴史全体の現行サイト再現ではない。12/8のBと確定結果123Rは近況比較用に読み込み、学習には未使用。
- 直近重視版：12/1より前の全アーカイブで、古い年の重みを0.77倍/年にして学習。12/1〜7の1,026Rで600的中。年次版の2026通年と期間が違うため、直接優劣を付けない。
- 12/4〜8に同じ締切前ログ/6艇のB/120オッズ/確定結果が揃った491R。v2.1の実際のログ13点が対照。SG/PG1/G1/G2を除き、おすすめ判定は両モデルとも現行基準に固定。Bは番組表の静的項目で、Kの当日展示・本番情報・配当は使わない。オッズは締切5分前までに保存されていたもののみ。12/8は途中。
- 既確認487Rでは、年次版と市場オッズ50%（幾何平均）候補は285/487（現行286/487）、均等仮想回収率75.77%（現行77.94%）。ただし現行おすすめ57Rでは47→49的中、68.29→81.58%、共通最大払戻1件除外で69.51→74.49%。市場人気順のみは48的中、73.18%、同レース除外後74.49%。年次版と直近版の50%候補はこの57Rでは同じ集計。
- 後から揃った4Rは新旧とも2的中。新モデルの優位を主張できない。次の評価では年次版と市場オッズ50%を固定し、v2.2の未使用日で比較。現時点でマージ・本番反映をしない。

## 再現
[PR #25]の `build_archive.py` で作成した艇番・選手番号一致のB/Kアーカイブを使う。原データの固定コミットは `5e3f545e0a64104a0ddb926575f9062378573e0c`。パーサーはPR #19 `58c5ffa7743ce68bd5a810b3ec960ef588a76d6f` の `experiments/major-races`。締切前の選択処理はPR #25 `14fdee4428133bb6c4ed70c00de5faef5e8aa97b` の `experiments/main-13-conditional/replay.cjs` を流用。予想ロジックは流用していない。各日ログの参照パスはPR #25のREADMEを参照。

```sh
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python test_model.py
python build.py /path/raw/B archive.json /path/to/pr19/experiments/major-races result-08.json programs.npz
node collect_live.cjs /path/to/pr25/replay.cjs paths.json strict-live.json 2.1
python train.py programs.npz annual-weights.json --maxiter 150
python train.py programs.npz rolling-weights.json --cutoff 20261201 --decay .77 --maxiter 150
python eval.py programs.npz annual-weights.json strict-live.json annual-metrics.json
python eval.py programs.npz rolling-weights.json strict-live.json rolling-metrics.json
```
[PR #25]: https://github.com/Hinata0721/-/pull/25
