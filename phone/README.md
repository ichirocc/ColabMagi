# スマホ（Pixel）を計算機に使う

利用者のスマホの Termux が、充電中に 15 分ごとに起きて、**署名つきの仕事**を 1 つ取りに行って回す。測定・Rust のビルド・小さな学習用。

- 仕事：枝 `claude/project-thread-gsdg8a-phone-jobs` の `jobs/<id>.sh` と ed25519 署名 `<id>.sh.sig`。署名の公開鍵は `jobs_sign_pub.pem`。
  署名が合わない仕事は動かさない（公開リポジトリに誰かが置いても走らない）。秘密鍵は project files の `phone-runner/` だけ。
- 結果：`out/`（`$OUT`）とログを age で暗号にして、非公開リポジトリ `ichirocc/magi-phone-results`（中身は暗号の結果だけ、鍵も自動処理も無い）の `results/<id>.age` へ。
  スマホのトークンはこのリポジトリだけに書ける。漏れても ColabMagi（Kaggle の鍵を使う自動処理）には届かない。復号の鍵はスマホに置かない。
- 条件：充電中・電池 50% 以上・電池の温度 40℃ 未満。途中で外れたら仕事ごと止め、次に条件がそろったら最初からやり直す。`nice 10` で、使っているアプリより後に回る。
- 1 回に 1 つ。一度終えた ID は二度と動かない。

## 入れ方（利用者、1 回だけ）
1. F-Droid から Termux と Termux:API を入れる。
2. GitHub で fine-grained トークンを作る（Only select repositories = magi-phone-results だけ、Contents: Read and write、期限 90 日）。
3. Termux で `curl -fsSL https://raw.githubusercontent.com/ichirocc/ColabMagi/<版>/phone/setup.sh | bash -s <版>` を貼り、トークンを貼る。
   Termux にストレージの許可は出さない（写真・録音に届かないように）。
やめる：アプリで「止める」→ アプリと Termux を消す → GitHub の Settings → Developer settings → Fine-grained tokens でトークンを Delete。ログ：`~/.magi-phone/tick.log`。

## Claude の側
- 置く：`bash phone/sign_job.sh ID SCRIPT`（仕事の中では `$OUT` に結果を書く）。
- 読む：`bash phone/open_result.sh ID DIR`（`run.json` に終了コード・時間・機種・コア数）。

## Google Play 版の Termux で回す（計算係のアプリなし）

Play 版の Termux には、ほかのアプリから呼んでもらう仕組み（RUN_COMMAND）がありません。代わりに Termux に内蔵の予約
（`termux-job-scheduler`）が 15 分ごとに `tick.sh` を起こします。始めてよいかは `tick.sh` が仕事ごとに見ます。
- 充電中で電池 50% 以上。先頭の 5 行に `# magi-phone-unplugged: ok` がある仕事は、充電なしでも 60% 以上で始め、40% 未満で止める。
  `# magi-phone-unplugged: only` の仕事は、充電していないときだけ始める（ふだん使うときの速さを測る）。
- 電池の温度が 38℃ 未満（40℃ で止める）。
- 回線は問わない（携帯の回線でも動く）。大きなモデルは `~/.magi-phone/cache` に残し、2 回目からは取り込まない。

`setup.sh` は Play 版を見分けて予約まで入れます。

- 予約を入れる: `bash ~/.magi-phone/schedule.sh on`
- 予約を消し、動いている仕事も止める: `bash ~/.magi-phone/schedule.sh off`
- 予約と最近の記録: `bash ~/.magi-phone/schedule.sh state`

途中経過は、15 分ごとの見回りの終わりと、仕事の間 10 分ごとに、暗号にして magi-phone-results の `status` の枝へ置く。読むのは `bash phone/open_status.sh`。
