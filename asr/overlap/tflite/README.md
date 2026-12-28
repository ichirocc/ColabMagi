# 話者まわりの固定形 .tflite（1.5 秒窓、2026-12-28）

スマホのスレッドの依頼で、G5 の TPU 用にコンパイルする元として作った。どれも登録の要らない普通の .tflite で、中身は LiteRT 組み込みの演算だけ（CUSTOM と STABLEHLO は無し）。

| ファイル | 入力 | 出力 |
|---|---|---|
| detector_gru_trial_b{1,4}_* | log-mel (B, 148, 80)。1.5 秒＝24,000 サンプル、Hann 400・hop 160・mel 80（20〜8000 Hz）、log(x+1e-6)。計算は CPU 側で ColabMagi asr/overlap/model.Features と同じ式 | 20 ms ごと（B, 74, ·）: count 4（0/1/2/3 人以上、logit）、activity 3（枠ごとの話し中、logit）、change 1（logit） |
| campplus_b{1,4}_* | Kaldi の fbank (B, 150, 80)。1.5 秒＝speaker.rs の窓 47×512 サンプル。窓の時間平均は呼ぶ側で引く（speaker.rs と同じ） | 声の特徴 (B, 192) |

種類: fp32、fp16（重みだけ 16 ビット、計算は float）、a16w8（重み 8 ビット・活動 16 ビット、公開の音声 64 窓で較正）。

## 元の模型との一致（12-28 手元の確認、公開の混合音声 32 窓、x86 の LiteRT CPU。Actions で作った版の数字は check.json）

| | fp32 | fp16 | a16w8 |
|---|---|---|---|
| 検出器 b1: 人数の判定が同じ割合 | 100% | 100%（活動の差 最大 0.005） | 98.0%（logit の差 最大 4.8） |
| 検出器 b4 | 100% | 100% | CPU では動かない（int16 の SUB のずれ幅の制限）。TPU では未確認 |
| CAM++ b1: 声の特徴の cos（最小／平均） | 1.0 / 1.0 | 0.99995 / 1.0 | 0.926 / 0.978 |
| CAM++ b4 | 1.0 / 1.0 | 0.99995 / 1.0 | 0.969 / 0.993 |

所見: fp16 はどちらも元の模型と区別できない。a16w8 は検出器で 2% の窓の人数が変わり、CAM++ では cos が 0.93 まで落ちる（同じ人の判定は 0.2〜0.4 の差で決めているので、影響し得る）。まず fp16 で TPU に載せ、a16w8 は測ってから決めるのがよい。

## 注意
- 検出器は **0.3 時間の試しの重み**（調整用セットで重なり 1 秒 26/40、合格線に未達）。本番の 2 案（GRU 版・畳み込み版）が終わったら asr/overlap/tflite/make.py（RUN の push で Actions が作り直し、Kaggle に置く） で作り直す。形と演算は変わらない。
- CAM++ は sherpa-onnx の 3D-Speaker の写し（Apache-2.0、アプリと同じ）。100 フレームごとの区切り平均を「窓全体の平均」に置き換えている。1.5 秒窓（74 フレーム）なら元と同じ値（ONNX Runtime との差 6e-6 以下）だが、2 秒を超える窓には使えない。
- 録音も声の特徴も保存していない。較正と確認は公開の音声の混合だけ（Actions の版は LibriSpeech dev-clean）。
- 実機（Pixel / TPU）では未確認。

スクリプト: make.py（変換と確認）、camfx.py（CAM++ の形を定数にする）、camprep.py（CAM++ の ONNX を固定形にする）、recover.py（試しの ONNX から重みを戻す。GRU のゲート順を直す）。この版の数字は check.json（較正・確認は公開の LibriSpeech dev-clean の 2 人重ね）。
