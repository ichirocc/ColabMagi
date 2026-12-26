"""追加で学習したベトナム語のモデル（asr/vi_train.py）を、アプリが読む ONNX（int8）にする。

  python asr/vi_export.py make --new new.pt --share 0.7 --work W --out O     元の重みとの割合で混ぜて、書き出す（--new を付けなければ、元の重みのまま）
  python asr/vi_export.py check --public P --old A --new B --work W --texts t.tsv    書き出し方の確かめと、文の表

書き出しは、公開のモデルを作った icefall の export-onnx.py にまかせる。確かめ方: 元の重みを同じ手順で書き出したものが、公開されているファイルと同じ入り口・出口・
書きこみと、ほぼ同じ大きさを持ち、同じ音に同じ文を書くこと。そうなら、新しい重みのファイルも、アプリの中で同じように動く。
文は、翻訳の担当が 2 つのモデルの文の訳を比べるための表（読み上げの FLEURS だけ。CC BY 4.0）。まだ入れていないモデルの文なので、暗号化して渡す。
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import vi_train as vt  # noqa: E402

PARTS = ('encoder', 'decoder', 'joiner')


def make(new: str, share: float, work: str, out: str) -> None:
    import torch
    work = os.path.abspath(work)                   # 書き出しは別のフォルダーで動く
    os.makedirs(work, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    model, _ = vt.build(work)
    tokens = vt.get(vt.MODEL + 'data/Vietnam_bpe_2000_new/tokens.txt', f'{work}/tokens.txt')
    w = model.state_dict()
    if new:
        n = torch.load(new, map_location='cpu', weights_only=True)['model']
        assert n.keys() == w.keys(), '重みの名前が合いません'
        w = {k: (1 - share) * w[k] + share * v.to(w[k].dtype) if v.is_floating_point() else v for k, v in n.items()}
    exp = f'{work}/exp'
    os.makedirs(exp, exist_ok=True)
    torch.save({'model': w}, f'{exp}/epoch-1.pt')
    recipe = f'{work}/icefall/egs/librispeech/ASR'
    env = os.environ | {'PYTHONPATH': os.pathsep.join([f'{work}/icefall', f'{recipe}/zipformer', os.environ.get('PYTHONPATH', '')])}
    subprocess.run([sys.executable, 'zipformer/export-onnx.py', '--tokens', tokens, '--use-averaged-model', '0', '--epoch', '1', '--avg', '1',
                    '--exp-dir', exp], cwd=recipe, env=env, check=True)
    for p in PARTS:
        shutil.move(f'{exp}/{p}-epoch-1-avg-1.int8.onnx', f'{out}/{p}.int8.onnx')
    shutil.copy(tokens, f'{out}/tokens.txt')
    shutil.rmtree(exp)


def shape(path: str) -> tuple:
    import onnxruntime as ort
    s = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    return [(x.name, x.type) for x in s.get_inputs()], [(x.name, x.type) for x in s.get_outputs()], s.get_modelmeta().custom_metadata_map


def hear(folder: str, clips: list) -> list[str]:
    import sherpa_onnx
    r = sherpa_onnx.OfflineRecognizer.from_transducer(tokens=f'{folder}/tokens.txt', num_threads=os.cpu_count(),
                                                      **{p: f'{folder}/{p}.int8.onnx' for p in PARTS})
    out = []
    for x in clips:
        s = r.create_stream()
        s.accept_waveform(vt.SR, x)
        r.decode_stream(s)
        out.append(s.result.text)
    return out


def check(public: str, old: str, new: str, work: str, texts: str) -> int:
    ok = True
    for p in PARTS:
        a, b, c = (shape(f'{d}/{p}.int8.onnx') for d in (public, old, new))
        same = a == b == c
        print(p, '入り口・出口・書きこみが同じ' if same else f'違う: {a} / {b} / {c}', *(f'{os.path.getsize(f"{d}/{p}.int8.onnx") / 1e6:.1f} MB' for d in (public, old, new)))
        big = [os.path.getsize(f'{d}/{p}.int8.onnx') for d in (public, old, new)]
        ok &= same and max(big) < 1.05 * min(big)          # 大きさが違えば、int8 にならなかった計算がある
    rows = vt.fleurs('dev', work, 200)
    said = [hear(d, [x for x, _ in rows]) for d in (public, old, new)]
    n = sum(a == b for a, b in zip(*said[:2]))
    ok &= n >= .95 * len(rows)
    print(f'元の重み: 公開のファイルと、書き出し直したファイルが同じ文 {n} / {len(rows)} 本')
    print('語の誤り（公開・書き出し直し・新しい）', *(f'{vt.rate(vt.wrong(rows, t)):.2f}%' for t in said))
    rows = vt.fleurs('test', work, 10_000)
    said = [hear(d, [x for x, _ in rows]) for d in (public, new)]
    with open(texts, 'w', encoding='utf-8') as f:
        f.writelines('\t'.join(r) + '\n' for r in [('reference', 'now', 'new'), *zip((t for _, t in rows), *said)])
    print('FLEURS の test の語の誤り（いま・新しい）', *(f'{vt.rate(vt.wrong(rows, t)):.2f}%' for t in said), len(rows), '本')
    return 0 if ok else 1


def main() -> None:
    sub = (ap := argparse.ArgumentParser()).add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('make')
    p.add_argument('--new', default='')
    p.add_argument('--share', type=float, default=1.)
    p.add_argument('--work', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('check')
    for x in ('--public', '--old', '--new', '--work', '--texts'):
        p.add_argument(x, required=True)
    a = ap.parse_args()
    if a.cmd == 'make':
        make(a.new, a.share, a.work, a.out)
    else:
        sys.exit(check(a.public, a.old, a.new, a.work, a.texts))


if __name__ == '__main__':
    main()
