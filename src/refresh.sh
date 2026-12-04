#!/bin/bash
# 予想の更新を1回行う（日中は5分ごとに実行する想定）。リポジトリのどこから呼んでも動く。
# ログは work/refresh.log に残す（失敗時の原因調査用。ops_status.py が ops/last_failure.log に写す）
cd "$(dirname "$0")/.."
export YOSO_ROOT="$(pwd)"
mkdir -p work
exec > >(tee work/refresh.log) 2>&1
echo "refresh start $(TZ=Asia/Tokyo date '+%F %T')"
python3 src/scripts/daily_update.py || echo "WARN daily_update failed (続行。前回までのデータで予想)"
# 番組表・成績のファイル（名前と大きさ）と parse.py が前回と同じで、解析済みのファイルが残っていれば解析を省く（更新を速くするため。2026-12-02）
STAMP="$( { find raw/B raw/K -name '*.lzh' -printf '%f %s\n' | sort; md5sum src/scripts/parse.py; } | md5sum | cut -c1-32)"
if [ -f work/k_races.parquet ] && [ -f work/b_boats.parquet ] && [ "$(cat work/parsed.stamp 2>/dev/null)" = "$STAMP" ]; then
  echo "parse: 変更なし（前回の解析結果を使う）"
else
  python3 src/scripts/parse.py > /dev/null || { echo "ERROR parse"; exit 1; }
  echo "$STAMP" > work/parsed.stamp
fi
python3 src/scripts/predict.py || { echo "ERROR predict"; exit 1; }
python3 src/scripts/live_video.py || echo "WARN live_video failed (続行)"
python3 src/scripts/orig_tenji.py || echo "WARN orig_tenji failed (続行)"  # オリジナル展示を控えめに集める（分析用、表示・予想には使わない。2026-12-03）
python3 src/scripts/reconcile.py || echo "WARN reconcile failed (続行)"
python3 src/scripts/live_select2.py || echo "WARN live_select2 failed (続行)"
python3 src/scripts/live_market15.py || echo "WARN live_market15 failed (続行)"
python3 src/scripts/live_tansho.py || echo "WARN live_tansho failed (続行)"  # 単勝1点の並行記録（表示・購入には使わない。2026-12-03）
python3 src/scripts/live_prev12.py || echo "WARN live_prev12 failed (続行)"  # 13点と12/4夕方までの12点の同じレースでの比較（2026-12-04）
python3 src/scripts/miss_analysis.py || echo "WARN miss_analysis failed (続行)"
python3 src/scripts/build_site.py || { echo "ERROR build_site"; exit 1; }
# 毎晩の学習し直し：日本時間4:35以降に始まった夜の回だけ動く（それ以外はすぐ終わる）。入れ替えは直近28日の比較で勝った時だけ
timeout 160m python3 src/scripts/nightly_retrain.py || echo "WARN nightly_retrain failed (続行)"
echo "refresh done $(TZ=Asia/Tokyo date '+%F %T')"
