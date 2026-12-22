#!/bin/bash
# 昇格の判定の作業フォルダ（/tmp/work）を作る: 保管場所の中身を取り出し、tools/gate_cpu_run.json に書いた候補をそろえる。
# .github/workflows/gate-cpu.yml（はじめから判定する）と gate-again.yml（終わった判定の控えが消えていたとき）が使う。
# 要るもの: LLAMA = llama.cpp のソース、/tmp/hf = 元のモデル、pip で入れた kaggle・torch・peft など
set -eo pipefail
python -c "import sys; sys.path.insert(0, 'runner'); import store; store.pull('/tmp/work')"
cp pipeline/reboot_v2_rules.json /tmp/work/
python tools/gate_cpu.py begin /tmp/work
read -r S X F <<< "$(python -c "import json; r = json.load(open('tools/gate_cpu_run.json')); print(r.get('strength') or '-', r.get('mix') or 1, r.get('from') or 'adapter_production_current')")"
case "$F" in tpu:*)
  python tools/tpu_ctl.py fetch magi-tpu-train /tmp/tpu_out '(^|/)top\.tar$'
  python tools/gate_cpu.py tpu /tmp/work /tmp/tpu_out/top.tar "${F#tpu:}"; F=adapter_tpu;;
try:*) python tools/gate_cpu.py tried /tmp/work "${F#try:}"; F=adapter_tpu;;
esac
if [ "$S" != - ]; then python tools/gate_cpu.py make /tmp/work "$S" "$LLAMA" /tmp/hf "$F" "$X"; fi
rm -rf /tmp/work/round_ckpt /tmp/work/resume /tmp/work/logs /tmp/work/adapter_reboot_v2_phase1 /tmp/work/personal_lora_prev_prod_backup_* /tmp/work/pending_promotion /tmp/work/adapter_try_*
