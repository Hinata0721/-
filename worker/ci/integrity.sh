#!/usr/bin/env bash
# 書き換えの見張り（Cloudflare へ公開した直後に毎回動く）。おかしなところがあれば GitHub の Issue で知らせる（メールが届く）。
#  1. Cloudflare に、この仕組み（gh-actions）以外から入った版がないか（管理画面からの変更・別の鍵での公開など）
#  2. いま公開中の版が、たった今この仕組みが公開した版と同じか
#  3. サイトが実際に返している版の番号が同じか（/_auth/health）
#  4. main ブランチに、決まった人（持ち主・自動更新）以外が書き込んでいないか、履歴の強制書き換えがないか
# 鍵（トークン）の中身は表示しない。
set -uo pipefail
: "${CLOUDFLARE_API_TOKEN:?}" "${CLOUDFLARE_ACCOUNT_ID:?}" "${DEPLOY_LOG:?}" "${GITHUB_REPOSITORY:?}"
NAME=boatrace-yoso
ALLOWED=" ${ALLOWED_PUSHERS:-Hinata0721 github-actions[bot]} "
API="https://api.cloudflare.com/client/v4/accounts/$CLOUDFLARE_ACCOUNT_ID/workers/scripts/$NAME"
cf() { curl -fsS --max-time 30 -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" "$API/$1"; }
problems=()

VID=$(grep -oE 'Current Version ID: [0-9a-f-]+' "$DEPLOY_LOG" | tail -1 | awk '{print $4}')
URL=$(grep -oE 'https://[a-z0-9.-]+\.workers\.dev' "$DEPLOY_LOG" | head -1)
[ -n "$VID" ] || problems+=("公開した版の番号が読み取れませんでした")

# 1. 版の履歴（新しい20件）
if vers=$(cf "versions?per_page=20"); then
  while IFS= read -r line; do [ -n "$line" ] && problems+=("この仕組み以外から入った版：$line"); done < <(
    jq -r '(.result.items // .result // [])[]
      | select(((.annotations["workers/message"] // "") | startswith("gh-actions ")) | not)
      | "\(.metadata.created_on // "?")・入れた人 \(.metadata.author_email // "?")・方法 \(.metadata.source // "?")・種類 \(.annotations["workers/triggered_by"] // "?")・版 \(.id)"' <<<"$vers")
else problems+=("Cloudflare の版の一覧を読めませんでした（鍵が無効になった可能性があります）"); fi

# 2. いま公開中の版
if [ -n "$VID" ]; then
  if deps=$(cf "deployments"); then
    act=$(jq -r '(.result.deployments // [])[0].versions // [] | map("\(.version_id):\(.percentage|floor)") | join(",")' <<<"$deps")
    [ "$act" = "$VID:100" ] || problems+=("公開中の版が、この仕組みが公開した版と違います（公開中：${act:-なし}）")
  else problems+=("Cloudflare の公開状況を読めませんでした"); fi
fi

# 3. サイトが返す版の番号（反映まで少し待つ）
if [ -n "$VID" ] && [ -n "$URL" ]; then
  got=""
  for i in 1 2 3 4 5 6 7 8; do
    got=$(curl -fsS --max-time 15 "$URL/_auth/health" | jq -r '.version // ""' 2>/dev/null || true)
    [ "$got" = "$VID" ] && break; sleep 8
  done
  [ "$got" = "$VID" ] || problems+=("サイトが返している版が違います（返ってきた版：${got:-読めず}）")
fi

# 4. main への書き込み（24時間分）
since=$(date -u -d '24 hours ago' +%Y-%m-%dT%H:%M:%SZ)
if acts=$(gh api "repos/$GITHUB_REPOSITORY/activity?ref=refs/heads/main&per_page=100"); then
  while IFS=$'\t' read -r ts type who; do
    [ -z "$ts" ] && continue
    if [ "$type" = "force_push" ]; then problems+=("main の履歴が強制的に書き換えられました：$ts・$who")
    elif [[ "$ALLOWED" != *" $who "* ]]; then problems+=("決まった人以外が main に書き込みました：$ts・$who・$type"); fi
  done < <(jq -r --arg s "$since" '.[] | select(.timestamp >= $s) | [.timestamp, .activity_type, .actor.login] | @tsv' <<<"$acts")
else echo "::warning::main の書き込み履歴を読めませんでした"; fi

if [ ${#problems[@]} -eq 0 ]; then echo "見張り：異常なし（版 $VID）"; exit 0; fi

# 同じ内容で何度も知らせないよう、開いている Issue に書いてあるものは除く
TITLE="【要確認】サイトが書き換えられたかもしれません"
num=$(gh api "repos/$GITHUB_REPOSITORY/issues?state=open&per_page=100" --jq ".[] | select(.title == \"$TITLE\") | .number" | head -1)
known=""
[ -n "$num" ] && known=$(gh api "repos/$GITHUB_REPOSITORY/issues/$num" --jq .body; gh api "repos/$GITHUB_REPOSITORY/issues/$num/comments?per_page=100" --jq '.[].body')
new=()
for p in "${problems[@]}"; do [[ "$known" == *"$p"* ]] || new+=("$p"); done
[ ${#new[@]} -eq 0 ] && { echo "見張り：既に知らせた内容のみ"; exit 0; }
body="見張りが次のことを見つけました（$(TZ=Asia/Tokyo date '+%Y-%m-%d %H:%M') 日本時間）。"$'\n\n'
for p in "${new[@]}"; do body+="- $p"$'\n'; echo "::warning::$p"; done
body+=$'\n'"自分でした変更でなければ：①管理ページの「すぐ止める」を押す ②Cloudflare と GitHub のパスワードを変え、2段階認証を確かめる ③管理ページの「バックアップから戻す」で書き換えの前の日付に戻す。"$'\n'"自分でした変更なら、この Issue を閉じてください。"
if [ -n "$num" ]; then gh api "repos/$GITHUB_REPOSITORY/issues/$num/comments" -f body="$body" >/dev/null
else gh api "repos/$GITHUB_REPOSITORY/issues" -f title="$TITLE" -f body="$body" >/dev/null; fi
exit 0
