"""Colab で音声の学習が「始めから、学習の直前まで」と「学習の直後から、保管場所へ戻す直前まで」通るかを、本物の保管場所と学習データで確かめる。

12-22 に本物の Colab で始めて 33 秒で止まった（準備の所は、それまで一度も通しで動かしていなかった）ため。
  ・Colab と同じ中身のイメージの中で、/kaggle/input を読むだけのマウントにして動かす（本物の Colab がそうなっているという推定）。
  ・colab_asr.run() と kaggle_asr.GPU_ENTRY をそのまま使う。偽物に替えるのは、札の読み書き、保管場所への書き込み（中身だけ見て送らない）、
    GPU の有無、部品を入れて学習する所（asr/colab_env_check.py が別に確かめている。ここでは 1 歩だけ進んだことにする）。
  ・公開の記録に出すのは件数と大きさだけ（文は出さない）。
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import colab_asr as ca  # noqa: E402

CUT = '    # Kaggle の torch / torchaudio はそのまま'
STUB = r'''
    # 学習データが欠けていないか: 目録が指す場所が、音声の塊の中に全部あるか
    n, short = 0, 0
    for root in {data, *[os.path.dirname(os.path.dirname(p)) for p in glob.glob('__RL__')]}:
        size = {os.path.basename(p): os.path.getsize(p) for p in glob.glob(f'{root}/shards/*')}
        for mf in sorted(glob.glob(f'{root}/manifests/*.jsonl')):
            k = 0
            for line in open(mf, encoding='utf-8'):
                e = json.loads(line)
                if 'shard' in e:
                    k += 1
                    short += e['off'] + e['len'] > size.get(e['shard'], 0)
            n += k
            print(f'  目録 {os.path.basename(mf)}: 音声 {k:,} 件')
        print(f'  塊 {len(size)} 個 {sum(size.values()) / 1e9:.1f}GB')
    print(f'🔎 学習データ: 音声 {n:,} 件のうち、塊に無いもの {short} 件')
    assert n and not short
    # 学習が進んだことにする（層を増やした直後は、ステップ数を 0 から数え直す）
    st = json.load(open(f'{STATE}/train_state.json'))
    st['layers_changed'], st['gs'] = {'from': 6, 'to': 12}, 1
    json.dump(st, open(f'{STATE}/train_state.json', 'w'))
    res['status'], res['ok'] = 'paused', True
'''


def main() -> int:
    try:
        os.makedirs('/kaggle/input/magi-asr-store', exist_ok=True)
        print('ℹ️ この機械では /kaggle/input に書けます')
    except OSError as e:
        print('ℹ️ 直す前のプログラムは、ここで止まる:', repr(e))
    sent = []
    real_kaggle, real_kernel = ca.ka._kaggle, ca.ka.gpu_kernel

    def kaggle(*a, **k):
        if a[1] in ('version', 'create'):  # 送らずに、送るはずだった中身を見る
            d = a[a.index('-p') + 1]
            sent.append((json.load(open(f'{d}/dataset-metadata.json'))['id'].split('/')[1], ca.ka.pack_info(f'{d}/asr_store.pack')))
            return 0, ''
        return real_kaggle(*a, **k)

    def kernel(kdir, *a, **k):
        real_kernel(kdir, *a, **k)
        src = open(f'{kdir}/entry.py', encoding='utf-8').read()
        i, j = src.index(CUT), src.index('\nexcept BaseException as e:')
        open(f'{kdir}/entry.py', 'w', encoding='utf-8').write(src[:i] + STUB.replace('__RL__', f'{ca.KIN}/**/manifests/rl_pos.jsonl').replace(
            "glob.glob('", "glob.glob(recursive=True, pathname='") + src[j:])
    print('Kaggle で音声の学習が動いているか:', ca.kaggle_asr_running())
    ca.ka._kaggle, ca.ka.gpu_kernel = kaggle, kernel
    ca.kaggle_asr_running, ca.other_colab, ca.gpu_name = lambda: False, lambda: False, lambda: '（確認用。GPU なし）'
    ca.read_lock = lambda slug='': (None, '')
    notes = []
    ca.write_lock = lambda held, note='', *a, **k: notes.append((held, note)) or True
    ca.LEG_MIN_H = 99  # 1 区切りだけ
    rc = ca.run(3.0, sys.argv[1], use_drive=False)
    print('終了コード', rc, '/ 札:', notes)
    print('保管場所へ送るはずだったもの:', json.dumps(sent, ensure_ascii=False))
    left = [d for d in (ca.STORE_NOW, ca.STORE_NEW, ca.LEFT, ca.OVERLAY) if os.path.exists(d)]
    free = shutil.disk_usage('/').free / 1e9
    print(f'片付け残し: {left or "なし"} / ディスクの空き {free:.0f}GB / 取り込んだもの {len(glob.glob(ca.KIN + "/**", recursive=True))} 個')
    good = rc == 0 and len(sent) == 1 and sent[0][0] == ca.ka.STORE_SLUG and sent[0][1]['progress']['state']['layers'] == 12 and not left
    print('✅ 始めから戻す直前まで通りました' if good else '❌ 通りませんでした')
    return 0 if good else 1


if __name__ == '__main__':
    raise SystemExit(main())
