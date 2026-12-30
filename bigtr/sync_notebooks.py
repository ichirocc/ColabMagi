"""高精度で訳すモードのノートブックを、機械の種類ごとにそろえる。python3 bigtr/sync_notebooks.py（--check = 食い違いがあれば 1 で終わる）

  notebooks/bigtr.ipynb     … T4 を頼む。出ているアプリが開くのはこれ（L4 が取れない日でも機械が来る）
  notebooks/bigtr_l4.ipynb  … L4 を頼む。新しいアプリはこちらを先に開き、機械が来なければ bigtr.ipynb を開く
セルは 1 つで、中身はどちらも同じ。直すのは bigtr.ipynb だけにして、このプログラムで写す。
"""
import json
import os
import sys

TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE, KINDS = 'notebooks/bigtr.ipynb', {'notebooks/bigtr_l4.ipynb': 'L4'}


def made(kind: str) -> str:
    with open(os.path.join(TOP, BASE), encoding='utf-8') as f:
        nb = json.load(f)
    nb['metadata']['colab']['gpuType'] = kind
    return json.dumps(nb, indent=1, ensure_ascii=False)


def main(check: bool) -> int:
    bad = 0
    for path, kind in KINDS.items():
        want, full = made(kind), os.path.join(TOP, path)
        try:
            with open(full, encoding='utf-8') as f:
                same = f.read() == want
        except OSError:
            same = False
        if same:
            continue
        if check:
            print('食い違い:', path)
            bad = 1
        else:
            with open(full, 'w', encoding='utf-8') as f:
                f.write(want)
            print('書いた:', path)
    return bad


if __name__ == '__main__':
    sys.exit(main('--check' in sys.argv))
