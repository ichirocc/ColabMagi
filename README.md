# ColabMagi — MAGI 翻訳 LoRA（reboot v2 / v1）パイプライン

Google Drive も Hugging Face も使わずに、GitHub Actions（＋Kaggle の無料GPU）または Colab から同じパイプラインを動かすためのリポジトリ。費用はかからない。

| 置き場所 | 中身 |
|---|---|
| このリポジトリ (GitHub, public) | `pipeline/`（既定 reboot_v2_pipeline.py + reboot_v2_rules.json。旧版 reboot_v1_* は `--pipeline v1` / `MAGI_PIPELINE=v1`）, `runner/`（保管場所との同期・ステージ実行）, `notebooks/`, Actions |
| Kaggle の private データセット `<KAGGLE_USERNAME>/magi-store` | `store.pack` 1ファイル（tar）: ベンチマーク, care_*.jsonl, reboot_v2_*.jsonl, *.jsonl.gz（legacy・外部ベンチ）, ZIP, アダプター, GGUF, progress.json, レポート, `build/`（学習データ）。保存のたびに新しいバージョン |

`store.pack` の拡張子を .tar にしていないのは、Kaggle がアップロードされたアーカイブを自動展開するのを避けるため。

## 実行方法

| ステージ | 内容 | どこで |
|---|---|---|
| 机上検証 | 構文・統計関数・rules の正規表現・同期対象の漏れ・本番保護・Kaggle 受け渡し | Actions「机上検証」（push/PR で自動） |
| prepare（セル2） | 学習コーパス構築（v2: Val 600・厳格 OPUS） | Actions「データ準備（CPU）」 |
| train / loop / gate（セル3〜5） | 学習・Smart Loop・GGUF・ゲート（v2: Blind 1,841問 McNemar ＋ FLORES-200 chrF++） | Actions「GPUステージ（Kaggle 無料GPU）」→ Kaggle T4（週約30時間・1回12時間まで）。待ちきれなかったら「Kaggle 結果の回収」 |
| gate（GPU なし） | 上と同じ判定（同じ問題・採点・合格の条件）を CPU だけで動かす。訳は llama.cpp（圧縮なし f16 ＋ スマホに入れる GGUF）、判定役は同じ Qwen2.5-7B の GGUF。GPU の枠を使わない | `tools/gate_cpu_run.json` を push → Actions「昇格の判定（CPU）」（`tools/gate_cpu.py`。合格なら承認待ちに置くだけ） |
| gate の最後のまとめだけ | 終わった「gate（GPU なし）」の訳と採点をそのまま使い、合否だけを数分で出し直す。`try` を書くと「もし規則をこう変えたら」を見るだけの試しになり、何も保存しない | `tools/gate_again.json` を push → Actions「昇格の判定（最後のまとめだけやり直す）」 |
| 本番反映 | ゲート合格分の personal_lora.gguf を反映 | Actions「本番反映（承認）」 |
| 手動 | セル1〜5 | `notebooks/reboot_v1_colab.ipynb`（Colab・v1 のまま） |
| Colab（Kaggle と共存） | 1 セル | `notebooks/magi_colab_run.ipynb` → `runner/colab_run.py`（同じ magi-store・札 `runner/colab_lock.py` で同時実行を防ぐ） |
| 翻訳のあとに音声 | 自動 | `runner/colab_next.py`: 翻訳の Colab が終わったら、同じ Colab で音声の学習（`asr/colab_asr.py`、別ブランチ）を続ける。rules の `colab.then_asr.enabled` で切り替え（翻訳が終わった時点の最新の設定を見る）。翻訳が失敗で終わっていたら、音声のあとに 1 回だけやり直す |
| ▶ を押さずに Colab を動かす（許可が要る） | — | Google 公式の `google-colab-cli` で、Actions「Colab を動かす」から翻訳の Colab を始める（`tools/colab_remote.json` を push → `tools/colab_remote.py`・`tools/colab_cell.py`）。利用者が `notebooks/colab_permit.ipynb` で 1 回許可したときだけ動く。許可は暗号化して利用者の非公開の Kaggle データセットに置き、`runner/colab_permit.py revoke` で取り消せる。公開の記録には段階の名前だけを出す |
| ドライブの非公開ファイルを ▶ なしの Colab へ渡す | — | 利用者がブラウザの Colab で `notebooks/private_drop.ipynb` を 1 回押す（ファイル ID はセルで聞く）。ドライブの許可はその Colab の中だけで使い、保存しない。ファイルは Kaggle の鍵から作った鍵で暗号化し（AES-256-GCM）、利用者の非公開データセット `magi-private-drop` に置く。▶ なしの Colab では `python runner/private_drop.py get <名前> <書き出す先>`、消すときは `delete` |
| ログのファイル渡し | — | Colab は実行ログの写しを 10 分ごとに非公開データセット `magi-colab-lock` に置く。読む側は `tools/fetch_client.py`（「Kaggle の状態確認」の `fetch_key`。公開鍵で暗号化して受け取り、本文は公開の場所に出ない） |
| 追加学習の強さの調整 | — | 一から学習したとき: 改善ループの最後に、LoRA の重みを 0.5〜1.0 倍にして開発用の問題（FLORES dev・アプリの会話集の一部・検証用の人訳のうち学習に出てこないもの）で比べ、介護文を落とさずに一般文が戻る強さを焼き込む（`pipeline/lora_strength.py`、rules の `training.lora_strength`）。強化ラウンド: 始めに 1 度だけ強さを下げ（同 `round_start`。書いてある本番から始めるときだけ）、一緒に落ちる現場の言い方は CPO と仕上げで取り戻す（仕上げには、介護の学習データのうち本番より損失が大きくなった「忘れた文」を足す。rules の `phase4_annealing.recover`） |
| 学習データの書き方 | — | OPUS の日本語字幕（空白で区切り「。」が無い）とウェブの機械翻訳は、強化ラウンドの対照ペアの正解側と改善ループの復習に使わない（`_trusted_target`）。最初からの学び直しでは、rules の `data_prep.opus_filter.clean_style` と `data_prep.human_general` を true にすると、字幕を普通の文に直し、一般文の 6 割までを人の訳で埋める（既定は切）。学習の材料に 1 回も出てこなかった症状・介護の言葉（しゃっくり・げっぷ・寝返り・浣腸など）は、`human_phrases_care_words.jsonl`（日・ネ・ベトナムの対訳。magi-store）で補い、`human_general.first` のファイルは枠があふれても必ず全部使う |
| 学び直しの比較（TPU） | 条件の違う学習を 8 本同時に行い、開発用の約 2,200 問（FLORES dev・アプリの会話集の一部・検証用の人訳・現場の誤りの型。判定には入れていない）で本番と比べる（文字の近さ chrF++ と、意味の近さ = 採点モデル MetricX の平均。判定の COMET・判定役とは別のモデル）。自分に 1 文を何通りも訳させ、人の訳にいちばん近い訳を手本にする強化学習（rank）も試す。良かった条件から次の学習・強化学習・重みの混ぜ合わせへ自動で進む。人が書かれていない日本語の訳に「私」（tôi）があるベトナム語の行は、材料を作る前に「私は＋日本語」と「私を外した訳」の 2 行に直す（`runner/own_subject.py`、直すファイルは計画の `subject_fix`）。一般文の手本（元のモデル自身の訳・公開の人の訳）でも、強化学習の対でも、日本語に無い「私」がある訳は手本にしない。途中の候補を選ぶ点からは、本番より多い人のまちがい（足した私・足したほかの人・落とした私）を、数字落ちと同じ重さで引く（数える文は計画の `who_rows`。判定の試験の文と似ていないと、試験の文を持つ担当が確かめた文だけ）。学習から外すと決めた文は、計画の `drop_rows`（文の SHA-256 の一覧）で、どの向きの行も外す。始める前に、自分で書いた行が材料に何行残ったかを数え、種類ごとに 1 割を超えて落ちていれば学習しない（`runner/own_rows.py`、落ちてよい行は計画の `own_lost_ok`）。点は本番と元のモデルの両方と比べ、選ぶ元の run に終わっていない組があれば次へ進まない（計画の `partial_ok` で外せる）。本番にも magi-store にも書き込まない | Kaggle の TPU（v5e-8・週 20 時間の別枠・1 人 1 つまで・順番待ちは 1 日以上のことがある）。`tools/tpu_queue.json` を push すると並び、動き出すと `runner/tpu_boot.py` がこのブランチの最新のコードを取って `runner/tpu_train.py` を動かす。何を試すかは `tools/tpu_train.json`。計算は `runner/jax_plamo.py`（JAX）、採点モデルは `runner/jax_metricx.py`。終わったら `tools/tpu_queue.json` の action を fetch にして点と重みを受け取り、選んだ候補を `tools/gate_cpu_run.json` の from = `tpu:<run>/<条件>` で判定にかける。候補を渡すときの 1 枚（終わっていない組・学習が捨てられた組・本番と元のモデルとの差・重みの元・残った行と教えた型）は `tools/candidate_sheet.py` で作る |
| 同じ学び直しを Colab の GPU で（TPU を待たない） | 点の表と上位の重みを `magi-store` に足すだけ。本番には書き込まない | `tools/colab_remote.json` の stages を `lab` にして push すると、`runner/colab_lab.py` が `runner/tpu_train.py` を Colab の GPU で動かす（GPU は 1 台なので、条件は 1 つずつ）。何を試すかは `tools/colab_lab.json`。`max_units` = 使うユニットの上限（届く前に止めて、成果を置いてから Colab を返す）。上位の重みは `adapter_try_lab_1.safetensors` … として置かれ、`tools/gate_cpu_run.json` の from = `try:lab_1` で判定にかける |
| 強化ラウンドの出発点 | — | 最良の候補。本番が新しくなったら（昇格したら）今の本番から（`runner/run_stage.py` の `_sync_best_with_production`） |
| スマホの形での測定 | — | 4 ビット圧縮・アプリのプロンプトでの点や、強さごとの点を CPU で測る: `tools/phone_gap_run.json` を push（`tools/phone_gap_cpu.py`）。判定役の採点だけなら `tools/judge_run.json`（`tools/judge_cpu.py`） |
| 強化ラウンドの途中保存 | — | Colab の `cpo` ステージは、CPO の各回・自己蒸留が終わるたびに重みと進み具合を magi-store の `round_ckpt/` に送る（Colab は画面を閉じると 90 分ほどで切れる）。次の実行は続きから始まり、ステージが最後まで終わると消える。別のラウンド・データ・設定の途中保存は指紋が合わず使わない（`_RoundCkpt`・試験 `tests/test_round_resume_flow.py`）。Claude がログから作った強化学習ペアは `distill_cpo_claude.jsonl`（origin で区別・正解側が作った訳のペアは実対訳の 4 倍まで） |

### Kaggle（T4・1回12時間）での自動運転

- **12時間上限**: 起動から11時間で学習を安全に止め、チェックポイントを magi-store の `resume/` に保存。次の実行はそこから続きを学習し、最後まで終わった Phase は学習を省略してベストの重みを復元する（`runner/kaggle_patches.py`。パイプライン本体は無改変）。
- **精度**: T4 は bf16 非対応。既定は **fp32**（2026-12-17 の fp16 学習で vi→ja が 100%→96.9% に劣化、Colab bf16 では劣化なし）。`runner/kaggle_gpu.py` の `USE_FP16=True` で fp16 混合精度に戻せる（loss が inf/NaN になったら `magi_flags/NO_FP16` を残して一時停止し、次回 fp32 で続きから）。fp32 は遅いが、11時間で止めて続きから再開するので12時間上限は問題にならない。
- **自動続行**（`auto_next`、既定 ON）: 一時停止 → 続きから / train 完了 → loop / loop 完了 → gate。Actions の待機上限を超えたら自分を `attach` で起動し直して待ち続ける。失敗したら止まる。12回で打ち止め。**本番昇格は自動ではしない**。
- **止まる・固まる前提**: 学習は番犬（`runner/watchdog.py`）つきの子プロセスで動かす。出力・heartbeat・CPU・GPU が30分すべて止まったら「固まった」と判断して打ち切り、11.6時間で全段に非常ブレーキ。どんな終わり方（例外・固まり・時間切れ）でも、最後に result.json と result.tar（終わった成果物＋途中のチェックポイント）を必ず書いて12時間より前に自分で終わる。
- チェックポイントは保存のたびに再開用の置き場へ原子的に写す（壊れた途中コピーを残さない）。学習データの指紋（DATA_ID）が違うチェックポイントは使わない。
- 異常終了は1回だけ自動でやり直す。前進（新しく終わったステージか、チェックポイントの step の増加）なしの停止が2回続いたら自動続行を止める。
- 実行中のノートブックがあるときは新しく起動しない（途中で止めない）。同じ実行の結果を二重に保存しない（nonce）。
- 限界: 実行中の Kaggle にはトークンを渡さないので、途中経過が Kaggle の外に出るのはその実行が終わったとき。番犬が12時間より前に必ず終わらせることで、これを補っている。

ローカル: `KAGGLE_API_TOKEN=... KAGGLE_USERNAME=... python runner/run_stage.py --stage prepare`

## 設定（1回だけ）

- Kaggle: 電話番号認証（GPU とインターネットに必要）→ Settings → API → Create New Token（`KGAT_...`）
- GitHub: Settings → Secrets and variables → Actions → Secret `KAGGLE_API_TOKEN`、Variable `KAGGLE_USERNAME`
- GitHub: Settings → Environments → `production` に Required reviewers（自分）
- Colab: 🔑 シークレットに `KAGGLE_API_TOKEN` と `KAGGLE_USERNAME`（ノートブックからのアクセス ON）
- 移行: Colab で `tools/migrate_from_drive.ipynb` を1回実行（Drive は読むだけ）

## 学習に使う公開の人訳データ（出典）

仕上げの学習に、英語を軸に突き合わせた次の人訳を少量混ぜています（データ本体はこのリポジトリには置いていません）。

- Asian Language Treebank (ALT) Parallel Corpus, NICT — CC BY 4.0 — https://att-astrec.nict.go.jp/member/mutiyama/ALT/
- SMOL (SmolSent / SmolDoc), Google — CC BY 4.0 — https://huggingface.co/datasets/google/smol
