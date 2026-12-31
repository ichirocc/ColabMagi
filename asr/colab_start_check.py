"""Colab で音声の学習が、始めから、保管場所へ戻す直前まで通るかを、本物の保管場所と学習データで確かめる。

12-22 に本物の Colab で始めて 33 秒で止まった（準備の所は、それまで一度も通しで動かしていなかった）ため。
  python asr/colab_start_check.py <コードの版>           取り込みと、戻す塊を作る所まで（学習は 1 歩進んだことにする。約 10 分）
  python asr/colab_start_check.py <コードの版> --train   学習も本当に動かす（CPU で 2 歩ずつ。上 6 層の続き → 12 層 → 全 24 層）
環境変数 ASR_BASE=indic を付けると、元モデルを IndicConformer に替えたときの道を通す（保管場所が無い所から → 学習前のモデルを測る →
仕上げの学習（kaggle_asr.S3_ARGS の段。全 17 層。出発点を混ぜる段は、混ぜる所も）と、その合否判定 → スマホ用の書き出し）。

  ・Colab と同じ中身のイメージの中で、/kaggle/input を読むだけのマウントにして動かす（本物の Colab がそうなっているという推定）。
  ・colab_asr.run() と kaggle_asr.GPU_ENTRY をそのまま使う。偽物に替えるのは、札の読み書き、保管場所への書き込み（中身だけ見て送らない）、
    GPU の有無と、上に書いた学習の長さ、時間のかかる合否判定だけ。
  ・公開の記録に出すのは、記録の要点（colab_asr.key_lines。使ったデータが作られた時刻も）と件数だけ。文は出さない。
"""
from __future__ import annotations

import contextlib
import glob
import json
import os
import re
import resource
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import colab_asr as ca  # noqa: E402

# 学習データが欠けていないか: 目録が指す場所が、音声の塊の中に全部あるか
WHOLE = r'''
    n, short = 0, 0
    for root in {data, *[os.path.dirname(os.path.dirname(p)) for x in ('rl_pos', 'train_extra', 'train_count', 'train_talk')
                         for p in glob.glob(f'__KIN__/**/manifests/{x}.jsonl', recursive=True)]}:
        size = {os.path.basename(p): os.path.getsize(p) for p in glob.glob(f'{root}/shards/*')}
        for mf in sorted(glob.glob(f'{root}/manifests/*.jsonl')):
            before = n
            for line in open(mf, encoding='utf-8'):
                e = json.loads(line)
                if 'shard' in e:
                    n += 1
                    short += e['off'] + e['len'] > size.get(e['shard'], 0)
            print(f'🔎 {os.path.basename(mf)}: {n - before:,} 件')
        print(f'🔎 音声の塊 {len(size)} 個 {sum(size.values()) / 1e9:.1f}GB')
    print(f'🔎 学習データ: 目録の {n:,} 件のうち、塊に無いもの {short} 件')
    assert n and not short
'''
PRETEND = r'''
    # 学習が 1 歩進んだことにする（層を増やした直後は、ステップ数を 0 から数え直す）
    sf = f'{STATE}/train_state.json'
    st = json.load(open(sf)) if os.path.exists(sf) else {}
    st['layers_changed'], st['gs'] = {'from': 6, 'to': 12}, 1
    json.dump(st, open(sf, 'w'))
    if os.path.exists(f'{STATE}/PAUSED'):
        os.remove(f'{STATE}/PAUSED')  # 本物の学習も、始めに前の印を消す
    res['status'], res['ok'] = 'paused', True
'''


def edit(src: str, train: bool) -> str:
    """学習の実行プログラムを、確認用に短くする。"""
    def swap(a: str, b: str):
        nonlocal src
        assert src.count(a) == 1, (src.count(a), a)
        src = src.replace(a, b)
    install = '    # Kaggle の torch / torchaudio はそのまま'
    swap(install, WHOLE.replace('__KIN__', ca.KIN) + install)
    if not train:
        i, j = src.index(install), src.index('\nexcept BaseException as e:')
        return src[:i] + PRETEND + src[j:]
    swap(' assert torch.cuda.is_available();', '')
    short = ['--batch-sec', '24', '--max-steps', '2', '--val-every', '1', '--val-limit', '4', '--save-every', '1', '--workers', '1']
    swap("    if os.path.exists(f'{STATE}/LAYERS'):\n", f"    targs_s1 += {short}\n    if os.path.exists(f'{{STATE}}/LAYERS'):\n")
    swap('layers < FULL and best > 0.20', 'layers < FULL')  # 4 件だけの検証では、線（20%）を切ることがある
    swap("'--out', f'{ADOPTED}/eval.json']", "'--out', f'{ADOPTED}/eval.json', '--limit', '6']")
    swap("start] + extra + count_args + talk_args + more\n", f"start] + extra + count_args + talk_args + more + {short}\n")
    swap("'--prev-out', prev3]", "'--prev-out', prev3, '--limit', '4']")
    swap("if old3 and old3 != rl_id:", "if old3:")  # 保管場所で済んでいる段も、写しの上で最初から学ぶ（済んだ段は飛ばされ、何も確かめないまま不合格になる）
    swap("    if (status == 'trained' and os.path.exists(f'{STATE}/best.ckpt')", "    if (False and os.path.exists(f'{STATE}/best.ckpt')")
    return src


def main() -> int:
    train = '--train' in sys.argv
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
            sent.append((json.load(open(f'{d}/dataset-metadata.json'))['id'].split('/')[1], ca.ka.pack_info(f'{d}/asr_store.pack'),
                         round(os.path.getsize(f'{d}/asr_store.pack') / 1e9, 2)))
            return 0, ''
        return real_kaggle(*a, **k)

    def kernel(kdir, *a, **k):
        real_kernel(kdir, *a, **k)
        src = open(f'{kdir}/entry.py', encoding='utf-8').read()
        open(f'{kdir}/entry.py', 'w', encoding='utf-8').write(edit(src, train))
    print('Kaggle で音声の学習が動いているか:', ca.kaggle_asr_running())
    ca.ka._kaggle, ca.ka.gpu_kernel = kaggle, kernel
    ca.kaggle_asr_running, ca.other_colab, ca.gpu_name = lambda: False, lambda: False, lambda: '（確認用。GPU なし）'
    ca.REBUILD_MIN = 40  # 作り直しの途中なら、本物と同じように待つ。長さは、この仕事の制限時間（90 分）に収まるまで
    ca.read_lock = lambda slug='': (None, '')
    notes = []
    ca.write_lock = lambda held, note='', *a, **k: notes.append((held, note)) or True
    ca.LEG_MIN_H = 99  # 1 区切りだけ
    whole = '/content/check_all.txt'
    with open(whole, 'w', encoding='utf-8') as f, contextlib.redirect_stdout(f):
        rc = ca.run(3.0, sys.argv[1], use_drive=False)
    clean = lambda text: '\n'.join(ln for ln in text.split('\n') if not re.search('[\u0900-\u097f]', ln))  # noqa: E731
    print(clean(ca.key_lines(open(ca.LOG, encoding='utf-8', errors='replace').read(), 400)))
    print('終了コード', rc, '/ 札:', notes)
    print('保管場所へ送るはずだったもの（GB）:', json.dumps(sent, ensure_ascii=False))
    left = [d for d in (ca.STORE_NOW, ca.STORE_NEW, ca.LEFT, ca.OVERLAY) if os.path.exists(d)]
    print(f'片付け残し: {left or "なし"} / ディスクの空き {shutil.disk_usage("/").free / 1e9:.0f}GB / 取り込んだもの {len(glob.glob(ca.KIN + "/**", recursive=True))} 個')
    ram = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
    print(f'一番大きいプログラムが使ったメモリ {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024 / 1e9:.1f}GB / この機械の RAM {ram / 1e9:.1f}GB')
    prog = sent[0][1]['progress'] if len(sent) == 1 and sent[0][0] == ca.ka.STORE_SLUG else {}
    # どの段が（学習する層を増やした回, 歩数）どこまで進んでいるはずか。もとからネパール語のモデルは、仕上げの段だけを学ぶ
    want = {'state': (12, 1)} if not train else {f'state_{name}': (0, 2) for name, _ in ca.ka.S3_ARGS} if ca.ka.NATIVE else {'state': (24, 2)}
    good = rc == 0 and not left and all((prog.get(s, {}).get('layers'), prog.get(s, {}).get('gs')) == w for s, w in want.items())
    if not good:
        print('--- 終わりの 80 行 ---\n' + clean('\n'.join(ln[:300] for ln in open(whole, encoding='utf-8').read().split('\n')[-80:])))
    print('✅ 始めから戻す直前まで通りました' if good else '❌ 通りませんでした')
    return 0 if good else 1


if __name__ == '__main__':
    raise SystemExit(main())
