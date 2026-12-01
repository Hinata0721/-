#!/bin/bash
# 予想の更新を1回行う（10分ごとに実行する想定）。リポジトリのどこから呼んでも動く。
set -e
cd "$(dirname "$0")/.."
export YOSO_ROOT="$(pwd)"
python3 src/scripts/daily_update.py           # 足りない番組表・競走成績・潮位表を取得（raw/ に追加）
python3 src/scripts/parse.py > /dev/null      # raw/ → work/*.parquet（毎回作り直す）
python3 src/scripts/predict.py                # 今日の予想 → work/live_today.json、判定の記録 → work/live_log.jsonl
python3 src/scripts/live_video.py || true     # ライブ映像の動画ID（取れなくても続行）
python3 src/scripts/reconcile.py || true      # 前日までの結果と照合 → work/live_record.json
python3 src/scripts/build_site.py             # site/index.html を作る
