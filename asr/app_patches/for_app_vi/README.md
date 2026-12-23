# ベトナム語の音声認識を VietASR 68M に替える（準備中）

まだアプリに渡していません。どのモデルにするかは、利用者のお返事待ちです（12-23 19:47 のカード）。ここにあるのは、アプリの実行部（`rtranslator-native`）で VietASR を動かす所までの変更です。画面側（モデルの取得、ベトナム語の部分を渡す所、切り替え）は、お返事のあとに足します。

    git am 0001*.patch        # いまの main（d1823f5 = magi.440）に、リポジトリの一番上で当たる

## 中身

- `src/zipformer.rs`: encoder・decoder・joiner・tokens.txt の 4 つを読み、音声を文にする。log-mel（Kaldi の形）、貪欲法。点数は、書いた字の対数確率の平均。
- `src/onnx`: このモデルの encoder に要る計算を足した（Exp・Atan・Sign・ReduceSum・GatherElements、小数の 2 次元 Conv、整数の Clip と ReduceMax）。
- 声の無い音に 1 語だけ書く弱点への手当て: 扉・扇風機・警告音などに「Ừ」（はい）と書くことがあり、点数では見分けられない。`ừ・à・đây・từ・tức・ơ・ờ` のどれか 1 語だけのときは、音に声が入っているか（`voice`）を見て、入っていなければ文を空にする。消した語は `Output.sound` に残る。2 語以上の文と、ほかの語は変えない。
- `examples/zipformer_check.rs`: 音の一覧を聞いて、文・点数・時間を書き出す。

## モデル

[zzasdf/viet_iter3_pseudo_label](https://huggingface.co/zzasdf/viet_iter3_pseudo_label)（Apache-2.0、int8 で 73 MB）の `exp/{encoder,decoder,joiner}-epoch-12-avg-8.int8.onnx` を `encoder.int8.onnx` などの名前で、`data/Vietnam_bpe_2000_new/tokens.txt` を `tokens.txt` として 1 つのフォルダに置く。

測る道具は `asr/vi_app.py`、実行は `.github/workflows/asr-vi-app.yml`。ほかのモデルとの比べは `asr/vi_compare.py`。
