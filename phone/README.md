# スマホ（Pixel）を計算機に使う

利用者のスマホの Termux が、充電中に 15 分ごとに起きて、**署名つきの仕事**を 1 つ取りに行って回す。測定・Rust のビルド・小さな学習用。

- 仕事：枝 `claude/project-thread-gsdg8a-phone-jobs` の `jobs/<id>.sh` と ed25519 署名 `<id>.sh.sig`。署名の公開鍵は `jobs_sign_pub.pem`。
  署名が合わない仕事は動かさない（公開リポジトリに誰かが置いても走らない）。秘密鍵は project files の `phone-runner/` だけ。
- 結果：`out/`（`$OUT`）とログを age で暗号にして、枝 `claude/project-thread-gsdg8a-phone-results` の `results/<id>.age` へ。復号の鍵はスマホに置かない。
- 条件：充電中・電池 50% 以上・電池の温度 40℃ 未満。途中で外れたら仕事ごと止め、次に条件がそろったら最初からやり直す。`nice 10` で、使っているアプリより後に回る。
- 1 回に 1 つ。一度終えた ID は二度と動かない。

## 入れ方（利用者、1 回だけ）
1. F-Droid から Termux と Termux:API を入れる。
2. GitHub で fine-grained トークンを作る（Only select repositories = ColabMagi だけ、Contents: Read and write、Workflows は付けない、期限 90 日）。
   Workflows が無いので、トークンが漏れても `.github/workflows/` は書き換えられない。ただし ColabMagi の他のファイルは書けるので、
   自動処理が動かすスクリプトを書き換えられるおそれは残る（利用者の選択 12-28、専用リポジトリは作らない）。
3. Termux で `curl -fsSL https://raw.githubusercontent.com/ichirocc/ColabMagi/<版>/phone/setup.sh | bash -s <版>` を貼り、トークンを貼る。
   Termux にストレージの許可は出さない（写真・録音に届かないように）。
やめる：アプリで「止める」→ アプリと Termux を消す → GitHub の Settings → Developer settings → Fine-grained tokens でトークンを Delete。ログ：`~/.magi-phone/tick.log`。

## Claude の側
- 置く：`bash phone/sign_job.sh ID SCRIPT`（仕事の中では `$OUT` に結果を書く）。
- 読む：`bash phone/open_result.sh ID DIR`（`run.json` に終了コード・時間・機種・コア数）。
