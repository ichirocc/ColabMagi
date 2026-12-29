"""大きなモデルの訳の比べ（Colab 翻訳モードの机上の試し）だけで使う、非公開の置き場 magi-bigtr-drop。

runner/private_drop.py と同じ暗号（Kaggle の鍵から作る AES-256-GCM）で、置き場の名前だけを分ける（学習の置き場と混ぜない）。
put は置き場全体を取り直して新しい版を作るので、同時に 2 か所から書かない。中身はログに出さない（名前・大きさ・ハッシュだけ）。

  python bigtr/drop.py put <名前> <ファイル>
  python bigtr/drop.py get <名前> <書き出す先>
  python bigtr/drop.py delete
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'runner'))
import private_drop as P  # noqa: E402

P.SLUG, P.AAD = 'magi-bigtr-drop', b'magi-bigtr-drop'


def put(name: str, path: str) -> None:
    with open(path, 'rb') as f:
        data = f.read()
    P.put(name, data)
    print(f'✅ {name} を置きました（{len(data)} バイト）', flush=True)


get = P.get


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['put'] and len(a) == 3:
        put(a[1], a[2])
    elif a[:1] == ['get'] and len(a) == 3:
        get(a[1], a[2])
    elif a == ['delete']:
        P._kaggle('datasets', 'delete', P._dataset(), '--yes')
        print('✅ 置き場を消しました')
    else:
        raise SystemExit(__doc__)
