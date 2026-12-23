# ベトナム語の音声認識を VietASR 68M に替える（準備中）

まだアプリに渡していません。どのモデルにするかは、利用者のお返事待ちです（12-23 19:47 のカード）。VietASR が選ばれたら、このまま渡します。

    git am 0*.patch        # いまの main（d1823f5 = magi.440）に、リポジトリの一番上で当たる

## 1 つ目: 実行部（`rtranslator-native`）

- `src/zipformer.rs`: encoder・decoder・joiner・tokens.txt の 4 つを読み、音声を文にする。log-mel（Kaldi の形）、貪欲法。点数は、書いた字の対数確率の平均。
- `src/onnx`: このモデルの encoder に要る計算を足した（Exp・Atan・Sign・ReduceSum・GatherElements、小数の 2 次元 Conv、整数の Clip と ReduceMax）。
- 声の無い音に 1 語だけ書く弱点への手当て: 扉・扇風機・警告音などに「Ừ」（はい）と書くことがあり、点数では見分けられない。`ừ・à・đây・từ・tức・ơ・ờ` のどれか 1 語だけのときは、音に声が入っているか（`voice`）を見て、入っていなければ文を空にする。消した語は `Output.sound` に残る。2 語以上の文と、ほかの語は変えない。
- `examples/zipformer_check.rs`: 音の一覧を聞いて、文・点数・時間を書き出す。

## 2 つ目: アプリ側

- `VietAsr.java` と `src/jni_zipformer.rs`: モデルを `files/VietASR/` から読み、1 つの部分を文にする。ほかの音声モデルと同じく、10 分使わないとき・メモリが足りないとき・切り替えを切ったときに手放す。
- ベトナム語だけの部分は、内蔵の Whisper の代わりに VietASR が聞く。モデルが失敗したときだけ Whisper に戻る。設定 `geminiViAsr` がオンのとき（利用者のスマホではオフ）は、これまでどおり Gemini の文が先で、VietASR は、Gemini が時間内に答えないときの Whisper の代わりになる。
- 日本語とベトナム語の 2 つで聞く部分は、言葉の決め方を変えない（日本語の Parakeet → Whisper の 2 行）。Whisper がベトナム語とした部分の文だけを、VietASR のものにする。先に VietASR に聞けば Whisper の数秒を省けるので、`asr/lang_vi.py` で測ってから決める。
- モデルの画面に 1 行、設定「ベトナム語を新しいモデルで聞く」（`vietAsr`、初めはオン。ダウンロードするまでは何も変わらない）。
- 取り場所は公開元（Hugging Face の [zzasdf/viet_iter3_pseudo_label](https://huggingface.co/zzasdf/viet_iter3_pseudo_label)、Apache-2.0、版と SHA-256 を固定）。4 つで 70 MB。こちらから配り直すものは無い。

書く文の形: 句読点なし、数は言葉（`ba mươi tám độ hai`）、文の初めだけ大文字。人の名前も小文字になる。数はアプリの `ViNormalizer` が翻訳の前に数字にする。句読点と名前の扱いは、翻訳の担当に約 500 文を渡して確かめる（モデルを替える前の決まり）。

## 確かめ方

`.github/workflows/asr-vi-screen.yml`（画面側の試験と組み立て、取り場所）と、`.github/workflows/asr-vi-app.yml`（ARM の CPU での文・時間・メモリ、声の無い音。中身は `asr/vi_app.py`）。ほかのモデルとの比べは `asr/vi_compare.py`、2 つの言葉の聞き分けは `asr/lang_vi.py`（`.github/workflows/asr-lang-vi.yml`）。
