#!/bin/bash
# 予想の更新を1回行う（日中は5分ごとに実行する想定）。リポジトリのどこから呼んでも動く。
# ログは work/refresh.log に残す（失敗時の原因調査用。ops_status.py が ops/last_failure.log に写す）
cd "$(dirname "$0")/.."
export YOSO_ROOT="$(pwd)"
mkdir -p work
exec > >(tee work/refresh.log) 2>&1
echo "refresh start $(TZ=Asia/Tokyo date '+%F %T')"
# 記録（live_log・odds_history）の今日と昨日より前の日を、日ごとのファイル（snapshots/）へ移す（2026-12-06。1つのファイルが大きくなりすぎないように）
python3 src/scripts/livelog.py || echo "WARN livelog failed (続行。元のファイルのまま読める)"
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
python3 src/scripts/live_rec_v3.py || echo "WARN live_rec_v3 failed (続行)"  # 3連単の改良形（補正＋5乗の金額）の並行記録。表示・購入には使わない（2026-12-07〜）
python3 src/scripts/live_lab.py || echo "WARN live_lab failed (続行)"  # PCで作った2つの形（3連単・数を変える／単勝＋2連複）の並行記録。表示・購入には使わない（2026-12-07〜）
python3 src/scripts/live_ana40.py || echo "WARN live_ana40 failed (続行)"  # 40倍狙い3点の並行記録。表示・購入には使わない（2026-12-07〜）
python3 src/scripts/live_chain.py || echo "WARN live_chain failed (続行)"  # 3連単の連鎖モデル（13点・20点）の並行記録。表示・購入には使わない（2026-12-08〜）
python3 src/scripts/live_mix13.py || echo "WARN live_mix13 failed (続行)"  # 連鎖＋改良形を混ぜた形（13点）の並行記録。表示・購入には使わない（2026-12-08〜）
python3 src/scripts/live_margin13.py || echo "WARN live_margin13 failed (続行)"  # 着差補正つき13点の並行記録。表示・購入には使わない（2026-12-12〜）
python3 src/scripts/live_trio20.py || echo "WARN live_trio20 failed (続行)"  # Trio20（ChatGPTの独立モデル）13点の並行記録。表示・購入には使わない（2026-12-12〜）
python3 src/scripts/live_pool20.py || echo "WARN live_pool20 failed (続行)"  # 本番×Trio20 の20R版13点の並行記録。表示・購入には使わない（2026-12-14〜）
python3 src/scripts/live_prod22.py || echo "WARN live_prod22 failed (続行)"  # 20R版の本番と切り替え前の本番 v2.2 の比較。表示・購入には使わない（2026-12-22〜）
python3 src/scripts/live_allin25.py || echo "WARN live_allin25 failed (続行)"  # 全部入り13点の25R線の並行記録。表示・購入には使わない（2026-12-20〜）
python3 src/scripts/live_trial.py || echo "WARN live_trial failed (続行)"  # 回収重視の試し記録（大きいレースの1点・毎日の2点。おすすめではない。2026-12-06〜）
python3 src/scripts/miss_analysis.py || echo "WARN miss_analysis failed (続行)"
python3 src/scripts/build_site.py || { echo "ERROR build_site"; exit 1; }
# 毎晩の学習し直し：日本時間4:35以降に始まった夜の回だけ動く（それ以外はすぐ終わる）。入れ替えは直近28日の比較で勝った時だけ
timeout 160m python3 src/scripts/nightly_retrain.py || echo "WARN nightly_retrain failed (続行)"
# 公開前の重さチェック（2026-12-06。履歴が重くなりすぎて iPhone の Safari が落ちたため）。スマホ幅で全ページを開いて測り、
# 上限（部品の数・ページの高さ・いちばん大きい枠・メモリ・ページの大きさ・JSのエラー）を超えたらこの回は公開しない（今出ている版が残る）。
# Chrome が無いなど測れないときは警告だけで通す。結果は ops/page_weight.json
if command -v node >/dev/null 2>&1; then
  PW=0; timeout 5m node src/scripts/check_page_weight.mjs site || PW=$?
  # 重さ（ページ・メモリ・日ごとのファイルの大きさ）だけで止まりそうなときは、公開を止めずに自動で軽くして作り直す（2026-12-13。
  # 12/13 0時半〜11時半、ページが4MBを超えて公開が止まり、前の予想が出たままになったため）。PAGE_SLIM の中身は build_site.py
  size_only() { python3 -c 'import json,sys; f=json.load(open("ops/page_weight.json")).get("fails") or []; sys.exit(0 if f and all(any(k in x for k in ("htmlMB","heapMB","dayFileMB")) for x in f) else 1)'; }
  for SLIM in 1 2; do
    [ "$PW" = 3 ] && size_only || break
    echo "WARN page_weight: 重いので軽くして作り直します（PAGE_SLIM=$SLIM）"
    PAGE_SLIM=$SLIM python3 src/scripts/build_site.py || { echo "ERROR build_site (PAGE_SLIM=$SLIM)"; exit 1; }
    PW=0; timeout 5m node src/scripts/check_page_weight.mjs site || PW=$?
  done
  # それでも重さだけが上限を超えるなら、前の予想が残るより良いので、警告を出して公開する（表示の崩れ・JSのエラーのときは止める）
  if [ "$PW" = 3 ] && size_only; then echo "WARN page_weight: 軽くしても重さの上限を超えましたが、公開は止めません（ops/page_weight.json）"; PW=0; fi
  if [ "$PW" = 3 ]; then echo "ERROR page_weight（表示の崩れ・エラーがあるので公開しません。ops/page_weight.json を見てください）"; exit 1; fi
  [ "$PW" = 0 ] || echo "WARN page_weight: チェックが最後まで動かなかったので通します（終了コード $PW）"
else
  echo "WARN page_weight: node が無いので重さチェックを飛ばします"
fi
# シミュレーション入りの新モデル（sim56）の並行記録（2026-12-31〜 ユーザーの返事「まず記録」）。表示・購入・本番の判定には使わない。
# サイトを作り終えた後に別に動かし、失敗しても100秒で時間切れになっても、予想とサイトの公開はそのまま進む。やめるとき：この3行を消す
timeout -k 5 100 python3 src/scripts/sim56.py || echo "WARN sim56 failed (続行)"
timeout -k 5 30 python3 src/scripts/sim56_tally.py || echo "WARN sim56_tally failed (続行)"
echo "refresh done $(TZ=Asia/Tokyo date '+%F %T')"
