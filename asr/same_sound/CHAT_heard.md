# ふだんの会話を聞き取った文字での害（12-29 18:40 JST）
- RealPersonaChat の 13,583 会話から 1 文ずつ、前の発話と一緒に Kokoro で読ませ、Parakeet_ja_v5 で文字にした（Kaggle CPU、asr/chat_hear.py）。
- いま届いた 8,489 文（8 本中 5 本）に、聞き違いの表を当てて変わった文の数：
  - main（asr_care_fix.tsv のあと asr_care_context.tsv、文脈は文と前の発話に別々に当てる）：0。
  - PR 472 の head ded67795（v5・3 行・つないで 1 回当てる形）：0。
- 道具：rules/ChatHarm.java（javac のあと `java ChatHarm 表 文脈の表 sep|concat chat.*.tsv`）。残り 3 本が届いたら足す。

## 全部そろった（12-29 23:45 JST）
- 13,583 文すべて、PR 472 が入った main（f. 12-29 20:24 JST マージ）の表：変わった文は 1。「27てん5度」→「27.5度」で、正しい直し。害は 0。
