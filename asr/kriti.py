"""公開のネパール語モデル Kriti Telephony 第 2 版（Naamche Labs、MIT、https://github.com/Naamche-Labs/kriti-telephony）の重みを、今のモデルと混ぜられる形で取る。

  python -m asr.kriti --out kriti.ckpt

いまのモデルと同じ IndicConformer（1.2 億）から出発し、人が書き起こしたふだんの話し声 458 時間（IndicVoices）で学んである。私たちの会話の正解文は、
モデルが書いたもの（語の約 2 割が誤り）しか無いので、これが足りなかったもの。形も文字の表も同じなら、重みを混ぜられる（mix_eval.mix）。
使うのは、作者自身が、だれでも取れる形で置いているものだけ。申し込みが要る形に変わっていたら、取らずに止まる。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO, FILE = 'Aarjan/kriti-telephony', 'kriti_telephony.nemo'


def fetch(out: str) -> None:
    import torch
    import nemo.collections.asr as nemo_asr
    from asr import indic
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}', timeout=60) as r:
        info = json.load(r)
    print(REPO, '版', info['sha'], '申し込み', info.get('gated'), '許諾', (info.get('cardData') or {}).get('license'), flush=True)
    if info.get('gated') or info.get('private'):
        raise SystemExit('申し込みが要るモデルなので、使いません')
    raw, one = out + '.download', out + '.nemo'
    subprocess.check_call(['curl', '-sSL', '--fail', '--retry', '5', '--retry-all-errors', '-C', '-', '-o', raw, f"https://huggingface.co/{REPO}/resolve/{info['sha']}/{FILE}"])
    with open(raw, 'rb') as f:
        print(FILE, os.path.getsize(raw), 'バイト sha256', hashlib.file_digest(f, 'sha256').hexdigest(), flush=True)
    indic.convert(raw, one)
    model = nemo_asr.models.ASRModel.restore_from(one, map_location='cpu')
    torch.save({'state_dict': model.state_dict(), 'vocab': list(model.joint.vocabulary)}, out)
    os.remove(raw)
    os.remove(one)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    fetch(ap.parse_args().out)
