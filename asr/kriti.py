"""公開のネパール語モデル Kriti Telephony 第 2 版（Naamche Labs、MIT、https://github.com/Naamche-Labs/kriti-telephony）の重みを、今のモデルと混ぜられる形で取る。

  python -m asr.kriti --out kriti.ckpt

いまのモデルと同じ IndicConformer（1.2 億）から出発し、人が書き起こしたふだんの話し声 458 時間（IndicVoices）で学んである。私たちの会話の正解文は、
モデルが書いたもの（語の約 2 割が誤り）しか無いので、これが足りなかったもの。形も文字の表も同じなら、重みを混ぜられる（mix_eval.mix）。
AI Lab（ネパール）のモデル（CC BY-NC 4.0、arXiv 2611.13512）も、同じ元のモデルから、講義・ポッドキャスト・ニュース・会話など 153 時間（下書きは Gemini、
人が確かめた文）で学んである。非営利の条件なので、混ぜたものは公開しない（持ち主が 12-27 に、非営利のものも使うと決めた）。
使うのは、作者自身が、だれでも取れる形で置いているものだけ。申し込みが要る形に変わっていたら、取らずに止まる。
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO, FILE = 'Aarjan/kriti-telephony', 'kriti_telephony.nemo'
AILAB, AILAB_FILE = 'ailabpvtltd/indicconformer-nepali-english-codemix-asr', 'indicconformer-ne-en-codemix.nemo'


def download(repo: str, file: str, raw: str) -> None:
    """作者が、だれでも取れる形で置いているファイルを取る。申し込みが要るなら止まる。"""
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}', timeout=60) as r:
        info = json.load(r)
    print(repo, '版', info['sha'], '申し込み', info.get('gated'), '許諾', (info.get('cardData') or {}).get('license'), flush=True)
    if info.get('gated') or info.get('private'):
        raise SystemExit('申し込みが要るモデルなので、使いません')
    subprocess.check_call(['curl', '-sSL', '--fail', '--retry', '5', '--retry-all-errors', '-C', '-', '-o', raw, f"https://huggingface.co/{repo}/resolve/{info['sha']}/{file}"])
    with open(raw, 'rb') as f:
        print(file, os.path.getsize(raw), 'バイト sha256', hashlib.file_digest(f, 'sha256').hexdigest(), flush=True)


def fetch(out: str) -> None:
    import torch
    import nemo.collections.asr as nemo_asr
    from asr import indic
    raw, one = out + '.download', out + '.nemo'
    download(REPO, FILE, raw)
    indic.convert(raw, one)
    model = nemo_asr.models.ASRModel.restore_from(one, map_location='cpu')
    torch.save({'state_dict': model.state_dict(), 'vocab': list(model.joint.vocabulary)}, out)
    os.remove(raw)
    os.remove(one)


def fetch_ailab(out: str) -> None:
    """AI Lab のモデルの、声を読む側（エンコーダ）の重みだけ。書く側は文字の表が違う（英字入りの 5,000 個）ので使えない。
    only_part = この保存に無い重みは、混ぜる相手のまま動かさない（mix_eval.whole）。"""
    import torch
    raw = out + '.download'
    download(AILAB, AILAB_FILE, raw)
    with tarfile.open(raw) as t:
        name = next(n for n in t.getnames() if n.endswith('model_weights.ckpt'))
        w = torch.load(io.BytesIO(t.extractfile(name).read()), map_location='cpu', weights_only=True)
    os.remove(raw)
    enc = {k: v for k, v in w.items() if k.startswith('encoder.')}
    print('声を読む側の重み', len(enc), '個', f'{sum(v.numel() for v in enc.values()) / 1e6:.1f}M', flush=True)
    torch.save({'state_dict': enc, 'only_part': True}, out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--ailab', action='store_true')
    a = ap.parse_args()
    (fetch_ailab if a.ailab else fetch)(a.out)
