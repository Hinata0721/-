# 移行手順（GitHub + GitHub Pages）

## 0. 役割の境目

| 作業 | 誰が | 理由 |
|---|---|---|
| GitHub アカウント・リポジトリの作成 | **あなた** | アカウントの持ち主しかできない |
| Settings（Pages の公開元、Actions の権限）の変更 | **あなた** | 同上。Claude からは設定画面を操作できない |
| zip の中身をリポジトリに入れる（push） | あなた、**または Claude** | Claude の会話で「このリポジトリに push して」と頼み、リポジトリへのアクセスを許可すれば、Claude が中身を入れてコミット・push できる |
| Actions の初回実行（Run workflow）とログの確認 | **あなた**（ボタンを押す） | Claude は実行結果を見て直すことはできるが、ボタンを押すのはあなた |
| 失敗したときのコード修正 | **Claude** に頼める | エラーのログを貼ってもらえれば直して push できる |
| 公開ページの URL を外部の人に送る | **あなた** | |
| 再学習の起動（retrain.yml） | **あなた** | docs/RETRAIN.md |

Claude が GitHub に push するには、その会話でリポジトリが接続されている必要があります（会話の中で「owner/リポジトリ名 を追加して」と頼むと、許可の確認が出ます）。

## 1. リポジトリを作る（あなた）

1. GitHub で新しいリポジトリを作る（例：`boatrace-yoso`）。**Public** にする（無料プランで Pages を使う場合は Public が必要）。README などは作らずに空で作成。
2. zip を展開し、`boatrace-yoso` フォルダの**中身**をリポジトリの一番上に置いて push する。
   ```bash
   cd boatrace-yoso
   git init && git add . && git commit -m "initial"
   git branch -M main
   git remote add origin https://github.com/<あなたのID>/boatrace-yoso.git
   git push -u origin main
   ```
   （コマンドが難しければ、この手順は Claude に頼めます。0章参照）
   - 大きいファイルの確認：一番大きいのは `work/win_model_B.txt`（約2MB）で、100MB 制限には当たりません。

## 2. リポジトリの設定（あなた・順番どおり）

1. **Settings → Actions → General**
   - 「Actions permissions」：**Allow all actions and reusable workflows**
   - 「Workflow permissions」：**Read and write permissions** を選んで Save（データのコミットに必要）
2. **Settings → Pages**
   - 「Build and deployment」→ Source：**GitHub Actions** を選ぶ（ブランチではない）
3. **Settings → Environments**
   - `github-pages` という環境が自動で作られます。「Deployment branches」が `main` を許可していることを確認（初期設定のままで可）

## 3. 初回の動作確認（あなた）

1. **Actions** タブ → 左の「refresh」→ 右の **Run workflow** → main で実行
2. 緑のチェックになれば成功。失敗したら、赤くなったステップを開いてログを Claude に貼る
3. 成功すると Settings → Pages に公開 URL（`https://<あなたのID>.github.io/boatrace-yoso/`）が表示される。開いて表示を確認
4. 以後は5分ごと（日本時間でその日の最初の1Rの締切45分前〜24:59。当日の番組表から決める）に自動で動く。GitHub の混雑で数分〜十数分遅れることがある

確認する点：
- [ ] サイトが開ける
- [ ] 「今日のレース」に今開催中の会場が出る
- [ ] リポジトリに `snapshots/年/月/日付.jsonl.gz` が増えていく
- [ ] 翌日以降、`work/live_record.json` に照合結果がたまる

## 4. 移行後に足すこと（任意）

- ライブ映像タブを YouTube 埋め込みに切り替える（GitHub Pages では iframe が使える。DATA_SPEC.md 8章）
- マクールの再確認（DATA_SPEC.md 13章）
- 金額配分の再検証（DATA_SPEC.md 14章）

## 5. 有料プランの解約前に

1. この zip を手元に保存
2. 1〜3章を済ませ、GitHub Pages 版が動いていることを確認
3. 外部の人に送るリンクを GitHub Pages の URL に切り替える
4. claude.ai の公開リンクが解約後も見られるかは公式ヘルプに記述がないため、必要なら support.claude.com から問い合わせる
