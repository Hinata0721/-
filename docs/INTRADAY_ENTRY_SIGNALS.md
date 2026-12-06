# 途中検証：当日の先行結果と、展示進入をそのまま使わない理由

目標は的中87%・回収88%、風4m/s以下、1日約18R、13点。PR #11が締切順で選んだ固定レースと13位分の金額表を使い、約17.33R/日・11,371Rの3期間で1着・2着だけの補正を比較しました。参考予測はNN10＋GBM3。本番の重み、設定やワークフローは変更しません。

## 当日の先行レースから得る信号

同じ場で先に締め切ったレースから、1着・2着の枠別成績と予測との差、および同じ選手がそれまでに走ったときの3着以内の成績と予測との差を学習。過去の検証期間を前後に分けて係数と方式を決め、テストは別期間。古い開催は結果の正確な発表時刻がないため、先行レースの予定締切から45分（主条件）・75分（感度確認）を超えたものだけを参照する**仮定付き**の検証です。直近12/3〜6の時刻があるログでは、45分条件に入る2,726組のうち2,606組の先行結果が次レース締切より前にログに到着していました。全レースの配信記録ではなく、古い期間にはそのまま当てはめられません。

| 45分条件・同じ11,371R | 的中率 | 回収率 | 新規的中／喪失 |
|---|---:|---:|---:|
| 現行 | 79.20% | 84.86% | 0／0 |
| 場と選手の補正 | 79.23% | 84.89% | 9／6 |
| 検証期間で採用方式を選択 | 79.22% | 84.91% | 5／3 |

75分条件の場と選手の補正も同じ79.23%・84.90%。補足の10/19〜11/30では全方式で的中率81.79%のままで、場と選手の補正の回収は87.80%→87.76%。改善が再現したとは判断しません。

## 前日までの記録から進入を予測

各選手が同じ枠から出たときの、前日まで365日間のコース変化を集計。全6艇が別々のコースに入る制約を720通りの順序にかけて、枠どおりからずれる確率と各艇の内寄り・外寄りの確率を計算しました。現在の実進入は学習ラベル・診断だけに使用し、予測補正には使いません。

- 実進入が変わった2,149Rでは、現行の的中75.57%・回収82.81%。進入の予測を加えても的中75.57%・回収82.58%で、買い目の改善は確認できませんでした。
- 進入変更確率のブライア得点は0.135（小さい方がよい）、変化なしと断定する対照は0.189。進入変化に情報はあっても、それだけで13点の的中は改善しません。
- この実験で「実進入が変わった」とは、Kの実走コースが枠順と異なったこと。途中で観測される展示進入や、進入変更を事前に見抜けたかとは別です。

## 展示進入と実際の進入の突き合わせ

12/2〜5、風4m/s以下、締切5〜30分前に6艇すべての展示進入が保存され、対応するK結果があった509R。これは予想採用レースに限らない探索です。13点の的中・回収試験でもありません。

| 観測 | 件数 |
|---|---:|
| 展示で枠順と違った | 60 |
| 本番で枠順と違った | 91 |
| 両方で枠順と違った | 51 |
| 本番で枠順と違い、展示と全6艇の順序が一致した | 31 |
| 全体で展示と本番が一致 | 440／509 |
| 1コース艇が合致・展示をそのまま使用 | 504／509 |
| 1コース艇が合致・番組表の枠をそのまま使用 | 506／509 |

**次の検証では展示順を実進入として上書きしません。** 進入変化の警戒材料の一つとして使う版と、展示STの相対差を別に足す版を固定し、未使用の後続期間で検証します。途中検証の2方式が目標に近づいたとは見なしません。

## 再現

PR #11の締切CSVと参照予測を使います。番組表から選手IDを、結果から実走コースを抽出するだけで、外部取得はしません。

```sh
PYTHONPATH=src/scripts python - <<'PY'
from pathlib import Path
import pandas as pd
from parse import parse_b, parse_k
b=[p for p in Path('raw/B').glob('*.lzh') if '240701'<=p.stem[1:]<='261206']
k=[p for p in Path('raw/K').glob('*.lzh') if '220101'<=p.stem[1:]<='261130']
k2=[p for p in Path('raw/K').glob('*.lzh') if '261202'<=p.stem[1:]<='261205']
def out(paths, parse, prefix, parts):
    pd.DataFrame({c:r[c] for c in parts} for p in sorted(paths) for r in parse(str(p))[1]).to_csv(prefix,index=False)
r=['date','jcd','rno','lane','toban']
out(b,parse_b,'/tmp/study-riders.csv.gz',r)
out(k,parse_k,'/tmp/study-entry-history.csv.gz',r+['course'])
out(k2,parse_k,'/tmp/study-recent-entry.csv.gz',r+['course'])
PY
python src/scripts/intraday_signal_study.py --schedule /tmp/study-deadlines.csv \
  --riders /tmp/study-riders.csv.gz --ref /local/saved-reference --output /tmp/intraday-result.json
python src/scripts/entry_propensity_study.py --schedule /tmp/study-deadlines.csv \
  --riders /tmp/study-riders.csv.gz --ref /local/saved-reference \
  --entry-history /tmp/study-entry-history.csv.gz --output /tmp/entry-result.json
python src/scripts/timed_entry_audit.py --history /tmp/study-recent-entry.csv.gz --output /tmp/timed-entry-result.json
```

保存結果：[先行結果](intraday_results.json)、[進入予測](entry_results.json)、[展示・実進入照合](timed_entry.json)。単体テスト7件。
