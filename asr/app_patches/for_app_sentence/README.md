# アプリに渡す変更: 介護の用語を、文と実際の音に合わせて選ぶ

利用者が 12-24 に「入れる（最初からオン）」と決め、MagiTranslator のプルリクエストで渡した（相談と返事は、MagiTranslator の main の docs/CONSULT.md）。

- `0001-care-terms-by-the-sentence.patch` … 設定 `parakeetSentenceTerms`（「介護の用語を音で直す」の下）、Rust の `sentence_repair.rs`、`sound_reader.rs`、`char_model.rs`、NOTICE。
- `0002-memory-at-loading-and-opposite-sides.patch` … 机上検証の指摘への直し。読み込むあいだのメモリ（27 MB で確かめる）、読めないファイルを読み直さない、2 つ目の読みは新しい仕組みだけ、健側と患側はもう一方より 1.5 以上点が高いときだけ書く。
- いっしょに要るデータ `app/src/main/resources/jane/asr_sentence_terms.bin` は、プルリクエストに入れた。作り方は asr/ja_context.py、asr/ja_kana.py、asr/sentence_learn.py、asr/sentence_pack.py。
- 手本の計算は asr/sentence_repair.py。速さとメモリ、試験、画面側の組み立ては .github/workflows/asr-ja-speed.yml。
- 結果（12-24、線 0.8。静か／雑音で、用語が正しく書けた割合。いまのアプリ → 新しい仕組み）
  - 利用者の声、調整に使わなかった 60 文: 67.8 → 88.1%／37.3 → 62.7%。余計な書きかえ 2 → 0
  - 機械の声の組 A〜D: 76.8 → 92.2%／66.9 → 86.4%。余計な書きかえ 24 → 18。組 E（2 度目に見た）: 65.5 → 84.9%／53.2 → 75.0%
  - 実際の会話 1,691 本: 余計な書きかえ 9 → 3。雑談 1,930 本: 1 → 3。普通の言葉の正しさは同じ
  - Rust と Python は、1,644 本のうち 1,643 本で同じ文
- `asr_sentence_terms.bin` は 12,682,557 バイト、SHA-256 3c6af2ec6273fe26fc0eb13da9e0e624916507fbce4af70397ee9f8a6dc81841
- ARM の CPU で、10 秒の声あたり 15.7 ミリ秒、メモリ 13.7 MB（初めて読み込むあいだだけ 27 MB）
