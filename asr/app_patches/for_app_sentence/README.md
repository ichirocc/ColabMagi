# アプリに渡す変更: 介護の用語を、文と実際の音に合わせて選ぶ（準備中）

まだ渡していない。利用者の声で確かめ、アプリに入れるかを利用者に聞いてから渡す（アプリ側との相談と返事は、MagiTranslator の main の docs/CONSULT.md）。

- `0001-care-terms-by-the-sentence.patch` … 設定 `parakeetSentenceTerms`（「介護の用語を音で直す」の下）、Rust の `sentence_repair.rs`、`sound_reader.rs`、`char_model.rs`、NOTICE。
- いっしょに要るデータ `app/src/main/resources/jane/asr_sentence_terms.bin` は、モデルにあたるので、利用者が公開を認めるまでここに置かない。作り方は asr/ja_context.py、asr/ja_kana.py、asr/sentence_learn.py、asr/sentence_pack.py。
- 手本の計算は asr/sentence_repair.py。速さとメモリ、試験、画面側の組み立ては .github/workflows/asr-ja-speed.yml。
