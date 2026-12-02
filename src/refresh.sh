#!/bin/bash
# 予想の更新を1回行う（10分ごとに実行する想定）。リポジトリのどこから呼んでも動く。
# ログは work/refresh.log に残す（失敗時の原因調査用。ops_status.py が ops/last_failure.log に写す）
cd "$(dirname "$0")/.."
export YOSO_ROOT="$(pwd)"
mkdir -p work
exec > >(tee work/refresh.log) 2>&1
echo "refresh start $(TZ=Asia/Tokyo date '+%F %T')"
python3 src/scripts/daily_update.py || echo "WARN daily_update failed (続行。前回までのデータで予想)"
python3 src/scripts/parse.py > /dev/null || { echo "ERROR parse"; exit 1; }
python3 src/scripts/predict.py || { echo "ERROR predict"; exit 1; }
python3 src/scripts/live_video.py || echo "WARN live_video failed (続行)"
python3 src/scripts/reconcile.py || echo "WARN reconcile failed (続行)"
python3 src/scripts/live_select2.py || echo "WARN live_select2 failed (続行)"
python3 src/scripts/miss_analysis.py || echo "WARN miss_analysis failed (続行)"
python3 src/scripts/build_site.py || { echo "ERROR build_site"; exit 1; }
# 毎晩の学習し直し：日本時間4:35以降に始まった夜の回だけ動く（それ以外はすぐ終わる）。入れ替えは直近28日の比較で勝った時だけ
timeout 160m python3 src/scripts/nightly_retrain.py || echo "WARN nightly_retrain failed (続行)"
echo "refresh done $(TZ=Asia/Tokyo date '+%F %T')"
