#!/bin/bash
# 公開していないモデルを、スマホ用のファイル（model/）にし、同じ実行の中だけで開ける形（model.bin）に暗号化する。GitHub の x86 の機械で動かす。
#   bash asr/app_parakeet/make.sh 条件のファイル
# 条件の 1 行目: store = 保管場所で採用中のモデル / indic = 公開されたままの IndicConformer / mix A B x less = 混ぜた重み（asr/mix_eval.py）
set -eo pipefail
# 位置の表（sin・cos）の最後の桁は、CPU の種類で変わる（12-24 の公開で、測ったファイルと合わずに止まった）。どの機械で作っても同じファイルになるよう、共通の計算に揃える
export MKL_CBWR=COMPATIBLE
sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /usr/local/.ghcup /usr/share/swift &
pip install -q kaggle six cryptography numpy scipy soundfile
read -r M A B X LESS < "$1"
echo "測るモデル: $M $A $B $X $LESS"
export_onnx() { python3 asr/export_onnx.py --base base.nemo --out model "$@" > export.log 2>&1 || { tail -c 3000 export.log; exit 1; }; }
[ "$M" != store ] || python3 -m asr.parakeet_app fetch --out model --work w
if [ ! -f model/encoder.int8.onnx ]; then
  pip install -q --extra-index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu torchaudio==2.9.1+cpu "nemo_toolkit[asr]==3.0.0" onnx==1.24.0 onnxruntime==1.32.0 onnxscript==0.7.2
  INDIC='ai4bharat/indicconformer_stt_ne_hybrid_rnnt_large (MIT)'
  if [ "$M" = indic ]; then
    python3 asr/indic.py --out base.nemo > export.log 2>&1 || { tail -c 3000 export.log; exit 1; }
    export_onnx --source "$INDIC"
  elif [ "$M" = mix ]; then
    python3 -m asr.parakeet_app mix "$A" "$B" "$X" --out w
    python3 asr/kaggle_asr.py base base.nemo
    export_onnx --ckpt w/best.ckpt --train-layers 17 --less "${LESS:-0}" --source "$INDIC fine-tuned for Nepali (parakeet_ne)"
  else
    python3 asr/kaggle_asr.py base base.nemo
    export_onnx --tok w/tokenizer --ckpt w/best.ckpt --source "$(python3 -c 'from asr import kaggle_asr as k; print(k.BASE_SOURCES[k.base_name()])') fine-tuned for Nepali (parakeet_ne)"
  fi
fi
ls -l model
python3 -m asr.parakeet_app zip model Parakeet_ne.zip   # アプリに書く SHA-256 と大きさ。測ったファイルと公開するファイルが同じかも、これで分かる
python3 -m asr.parakeet_app seal model model.bin
