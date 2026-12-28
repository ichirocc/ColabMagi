"""日本語の写しの学習（asr/ja_train.py）を Colab の GPU で動かす。

  python asr/colab_ja.py run --max-hours 2     # Colab の中で（asr/colab_cell.py が、asr/COLAB_RUN.json の program を見て呼ぶ）

中身は Kaggle の GPU ノートブックと同じプログラム（ja_train.GPU_ENTRY）。材料は Kaggle のノートブック magi-asr-ja-data の出力から取り込み、
学習した重みは非公開のデータセット SLUG に置く（判定 asr-ja-judge.yml が、Kaggle で学習したときの出力の代わりにここから取る）。
ネパール語の保管場所には触れないので、Kaggle でネパール語の学習が動いていても始めてよい。翻訳の Colab とは、共通の札で順番に使う。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import colab_asr as ca, ja_train as jt, kaggle_asr as ka  # noqa: E402

SLUG = 'magi-asr-ja-trained' + (f'-{ca.SLOT}' if ca.SLOT else '')     # 並べて動かすときは、1 本ごとに分ける
ROOT, TMP = f'{ca.HOME}/ja_io', os.environ.get('ASR_TMP', '/tmp')     # 1 台で 2 本を動かすとき（asr/colab_pair.py）は、作業場所も 1 本ごとに分ける
DATA, OUT = f'{ROOT}/input/{jt.DATA_SLUG}', f'{ROOT}/working'
SAVE_H = .2          # 重みを保管場所へ送るために残す時間


def beat(stop: threading.Event) -> None:
    """共通の札を延ばし、進み具合の要点を音声の札に載せる（音声の札は立てない。立てると Kaggle のネパール語の学習が続けられなくなる）。"""
    wait = ca.FIRST_BEAT_S
    while not stop.wait(wait):
        wait = ca.BEAT_S
        ca.write_lock(False, 'ja', ca.LOG)
        if not stop.is_set():
            ca.write_lock(True, 'ja', slug=ca.SHARED_SLUG)


def save(ck: str, result: dict) -> None:
    """学習した重みを、非公開のデータセットへ送る。途中で止まったときは、続きに要るものも送る。"""
    d = f'{ROOT}/save'
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for f in ('best.ckpt', 'train_state.json') + (('last.ckpt',) if result['train']['state'] == 'PAUSED' else ()):
        os.link(f'{ck}/{f}', f'{d}/{f}')
    json.dump(result, open(f'{d}/result.json', 'w'), ensure_ascii=False)
    json.dump({'title': SLUG, 'id': f'{ka._user()}/{SLUG}', 'licenses': [{'name': 'other'}]}, open(f'{d}/dataset-metadata.json', 'w'))
    args = ('version', '-p', d, '-m', result['sha'][:7]) if ca.lock_exists(SLUG) else ('create', '-p', d)     # create は、何も付けなければ非公開
    rc, out = ka._kaggle('datasets', *args, '-q', timeout=1800)
    if rc:
        raise RuntimeError(f'重みを送れません: {out[-300:]}')


def run(max_hours: float, sha: str) -> int:
    end = time.time() + max_hours * 3600
    gpu = ca.gpu_name()
    ca.log(f'▶️ 日本語の写しの学習 {sha[:7]} / GPU: {gpu or "なし"}')
    if not gpu:
        return 1
    who = ca.others(ca.again('共通の札の確認', lambda: ca.read_lock(ca.SHARED_SLUG))[0])
    if who:
        ca.log(f'🛑 {who} が Colab を使用中なので始めません')
        return ca.BUSY_RC
    ca.write_lock(True, 'ja', slug=ca.SHARED_SLUG)
    stop = threading.Event()
    th = threading.Thread(target=beat, args=(stop,), daemon=True)
    th.start()
    try:
        if not os.path.exists(f'{DATA}/{ca.FETCHED}'):
            ca.log('📥 学習データ（日本語）を取り込みます')

            def fetch():
                why = ka.fetch_output(jt.DATA_SLUG, DATA, 'prep_report.json')
                if why:
                    raise RuntimeError(why)
            ca.again('材料の取り込み', fetch)
            open(f'{DATA}/{ca.FETCHED}', 'w').close()
        if not os.path.exists(f'{OUT}/result.json') or not json.load(open(f'{OUT}/result.json')).get('ok'):      # 学習は終わったのに送れなかったときは、送る所から
            os.makedirs(OUT, exist_ok=True)
            shutil.rmtree(f'{TMP}/ja_data', ignore_errors=True)       # 同じ Colab での 2 回目（学習プログラムが、材料をここへ写す）
            code = f'{ROOT}/entry.py'
            open(code, 'w').write(jt.entry(jt.GPU_ENTRY, sha, round((end - time.time()) / 3600 - SAVE_H, 2)).replace('/tmp/', f'{TMP}/').replace('/kaggle/', f'{ROOT}/'))
            ca.log('学習を始めます')
            with open(ca.LOG, 'a', encoding='utf-8') as f:
                p = subprocess.Popen([sys.executable, '-u', code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
                for line in p.stdout:
                    print(line, end='', flush=True)
                    f.write(line)
                    f.flush()
                p.wait()
        result = json.load(open(f'{OUT}/result.json'))
        if not result.get('ok'):
            ca.log('🛑 学習できませんでした:', result.get('error'))
            return 1
        ca.again('重みの保存', lambda: save(f'{OUT}/ck', result))
        ca.log('✅ 保管場所へ戻しました:', json.dumps(result['train'], ensure_ascii=False))
        open(ca.SAVED, 'w').close()
        return 0
    finally:
        stop.set()
        th.join(ca.BEAT_END_S)
        ca.write_lock(False, 'ja', ca.LOG)
        ca.write_lock(False, 'ja', slug=ca.SHARED_SLUG)


def main() -> None:
    ap = argparse.ArgumentParser()
    p = ap.add_subparsers(dest='cmd', required=True).add_parser('run')
    p.add_argument('--max-hours', type=float, required=True)
    a = ap.parse_args()
    sha = subprocess.check_output(['git', '-C', os.path.dirname(ca.HERE), 'rev-parse', 'HEAD'], text=True).strip()
    sys.exit(run(a.max_hours, sha))


if __name__ == '__main__':
    main()
