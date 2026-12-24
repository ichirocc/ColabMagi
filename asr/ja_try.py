"""日本語の写しの学習（asr/ja_train.py）が、最後まで通るかを、無料の CPU の機械で、ごく少ない材料で試す。効き目を見るものではない。

  python -m asr.ja_try --data d --base base.nemo --work w

学習の前後で、FLEURS（CC BY 4.0）の dev の文を、アプリと同じ計算（asr/ja_compare.py の Parakeet）で文字にして、並べて出す。
学習していない重み（割合 0）を書き出したものが、アプリのいまのモデルと同じ文を書くことも確かめる。
"""
from __future__ import annotations

import argparse
import glob
import io
import os
import subprocess
import sys

from asr import ja_train
from asr.kaggle_asr import with_args

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    import soundfile as sf

    from asr.asr_model import read_manifest
    from asr.ja_compare import APP_MODEL, Parakeet
    ap = argparse.ArgumentParser()
    for k in ('data', 'base', 'work'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--layers', default='6')
    ap.add_argument('--steps', default='12')
    a = ap.parse_args()

    def run(prog: str, *args: str) -> None:
        subprocess.run([sys.executable, '-u', f'{HERE}/{prog}', '--base', a.base, '--keep-vocab', *args], check=True)
    args = with_args(ja_train.TRAIN_ARGS[1:], {'--epochs': '1', '--train-layers': a.layers, '--batch-sec': '48', '--val-every': '6', '--val-limit': '12', '--warmup': '4',
                                               '--save-every': '1000', '--workers': '1', '--max-steps': a.steps})
    run('train_asr.py', '--data', a.data, '--ckpt-dir', a.work + '/ck', *args)
    said = {}
    rows = read_manifest(a.data + '/manifests/eval_explore.jsonl')
    rows = rows[:10] + rows[-6:]
    for name, share in (('アプリ', None), ('割合 0', '0'), ('割合 0.5', '0.5')):
        out = a.work + '/app' + (share or '')
        if share:
            run('export_onnx.py', '--ckpt', a.work + '/ck/best.ckpt', '--train-layers', a.layers, '--share', share, '--out', out)
        model = Parakeet(out, APP_MODEL)
        said[name] = []
        for i, e in enumerate(rows):
            with open(f'{a.data}/shards/{e["shard"]}', 'rb') as f:
                f.seek(e['off'])
                x, sr = sf.read(io.BytesIO(f.read(e['len'])), dtype='float32')
            p = f'{a.work}/{i}.wav'
            sf.write(p, x, sr, subtype='FLOAT')
            said[name].append(model(p))
        del model
    for i, e in enumerate(rows):
        print('正解', e['text'], *(f'\n  {k}: {v[i]}' for k, v in said.items()))
    same = sum(x == y for x, y in zip(said['アプリ'], said['割合 0']))
    print(f'RESULT 学習していない重みの書き出しが、アプリと同じ文: {same} / {len(rows)}、保存: {[os.path.basename(p) for p in glob.glob(a.work + "/ck/*")]}')
    if same < len(rows) - 2:
        sys.exit('書き出しがアプリのモデルと合いません')


if __name__ == '__main__':
    main()
