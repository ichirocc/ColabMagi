"""ベトナム語のモデルの追加学習（asr/vi_train.py）を Colab の GPU で動かす。

  python asr/colab_vi.py run --max-hours 2     # Colab の中で（asr/colab_cell.py が、asr/COLAB_RUN.json の program を見て呼ぶ）
  python asr/colab_vi.py show                  # 保管場所に置いた記録の要点と合否を出す（文は出さない）

中身は Kaggle の GPU ノートブックと同じプログラム（vi_train.ENTRY）で、学ぶ時間だけを --max-hours に収める。学んだ重みと記録は、非公開のデータセット SLUG に置く。
ネパール語の保管場所には触れないので、Kaggle でネパール語の学習が動いていても始めてよい。翻訳の Colab とは、共通の札で順番に使う。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import colab_asr as ca, kaggle_asr as ka, vi_train as vt  # noqa: E402

SLUG = 'magi-asr-vi-trained' + (f'-{ca.SLOT}' if ca.SLOT else '')     # 並べて動かすときは、1 本ごとに分ける
ROOT = '/content/vi_io'
OUT = f'{ROOT}/working'
REST_H = .6          # 学ぶ時間の外に残す時間（学び終えたモデルで聞く、重みを送る）


def beat(stop: threading.Event) -> None:
    """共通の札を延ばし、進み具合の要点を音声の札に載せる（音声の札は立てない。立てると Kaggle のネパール語の学習が続けられなくなる）。"""
    wait = ca.FIRST_BEAT_S
    while not stop.wait(wait):
        wait = ca.BEAT_S
        ca.write_lock(False, 'vi', ca.LOG)
        if not stop.is_set():
            ca.write_lock(True, 'vi', slug=ca.SHARED_SLUG)


def save(sha: str) -> None:
    """学んだ重みと記録を、非公開のデータセットへ送る。"""
    json.dump({'title': SLUG, 'id': f'{ka._user()}/{SLUG}', 'licenses': [{'name': 'other'}]}, open(f'{OUT}/dataset-metadata.json', 'w'))
    args = ('version', '-p', OUT, '-m', sha[:7]) if ca.lock_exists(SLUG) else ('create', '-p', OUT)     # create は、何も付けなければ非公開
    rc, out = ka._kaggle('datasets', *args, '-q', timeout=1800)
    if rc:
        raise RuntimeError(f'重みを送れません: {out[-300:]}')


def inputs(more: tuple = ()) -> dict:
    """Kaggle のノートブックにつなぐデータセット（YODAS の材料、v2 の重み、v4 では切れ端と v3 の重み）を取ってきて、vi_train が見る場所（MAGI_INPUT）にする。"""
    root = f'{ROOT}/input'
    for slug in (vt.YODAS, vt.V2, *more):
        if not os.path.isdir(f'{root}/{slug}'):
            rc, out = ka._kaggle('datasets', 'download', f'{ka._user()}/{slug}', '-p', f'{root}/{slug}', '--unzip', '-q', timeout=3600)
            if rc:
                raise RuntimeError(f'{slug} を取れません: {out[-300:]}')
    if not os.path.exists(f'{root}/{vt.MATERIAL}/stamp.json'):            # 先に作った材料（CPU のノートブックの出力）。無くても進む: 印が合わないときと同じく、その場で作る
        rc, out = ka._kaggle('kernels', 'output', f'{ka._user()}/{vt.MATERIAL}', '-p', f'{root}/{vt.MATERIAL}', '-o', '-q', tries=1, timeout=3600)
        if rc:
            shutil.rmtree(f'{root}/{vt.MATERIAL}', ignore_errors=True)
    return {**os.environ, 'MAGI_INPUT': root}


def run(max_hours: float, sha: str, yodas_hours: float = vt.YODAS_HOURS / 2, pieces: int = 0) -> int:
    end = time.time() + max_hours * 3600
    gpu = ca.gpu_name()
    ca.log(f'▶️ ベトナム語の追加学習 {sha[:7]} / GPU: {gpu or "なし"}')
    if not gpu:
        return 1
    who = ca.others(ca.again('共通の札の確認', lambda: ca.read_lock(ca.SHARED_SLUG))[0])
    if who:
        ca.log(f'🛑 {who} が Colab を使用中なので始めません')
        return ca.BUSY_RC
    ca.write_lock(True, 'vi', slug=ca.SHARED_SLUG)
    stop = threading.Event()
    th = threading.Thread(target=beat, args=(stop,), daemon=True)
    th.start()
    try:
        if not os.path.exists(f'{OUT}/result.json'):      # 測り終えたのに送れなかったときは、送る所から
            shutil.rmtree(f'{ROOT}/code', ignore_errors=True)
            os.makedirs(OUT, exist_ok=True)
            entry = f'{ROOT}/entry.py'
            until = end - REST_H * 3600
            more = ['--pieces', str(pieces), '--prev', vt.V3] if pieces else []
            open(entry, 'w').write(vt.entry(sha, ['--until', str(int(until)), '--yodas-hours', str(yodas_hours), *more]).replace('/tmp/', f'{ROOT}/').replace('/kaggle/', f'{ROOT}/'))
            env = ca.again('材料の取得', lambda: inputs((vt.SHORT, vt.V3)) if pieces else inputs())
            with open(ca.LOG, 'a', encoding='utf-8') as f:
                p = subprocess.Popen([sys.executable, '-u', entry], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', env=env)
                for line in p.stdout:
                    print(line, end='', flush=True)
                    f.write(line)
                    f.flush()
                rc = p.wait()
            if rc:
                ca.log('🛑 学習できませんでした')
                return 1
        ca.again('重みの保存', lambda: save(sha))
        ca.log('✅ 保管場所へ戻しました')
        open(ca.SAVED, 'w').close()
        return 0
    finally:
        stop.set()
        th.join(ca.BEAT_END_S)
        ca.write_lock(False, 'vi', ca.LOG)
        ca.write_lock(False, 'vi', slug=ca.SHARED_SLUG)


def show() -> int:
    d = tempfile.mkdtemp(prefix='asrvi_')
    rc, out = ka._kaggle('datasets', 'download', f'{ka._user()}/{SLUG}', '-f', 'result.json', '-p', d, '-q')
    if rc or not os.path.exists(f'{d}/result.json'):
        print('記録を取れません:', out[-200:])
        return 1
    r = json.load(open(f'{d}/result.json', encoding='utf-8'))
    print('RESULT', json.dumps(r, ensure_ascii=False))
    print('✅ 合格' if not r['bad'] else '❌ ' + ' / '.join(r['bad']))
    return 0


def main() -> None:
    sub = (ap := argparse.ArgumentParser()).add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--max-hours', type=float, required=True)
    r.add_argument('--yodas-hours', type=float, default=float(os.environ.get('VI_YODAS_HOURS', vt.YODAS_HOURS / 2)), help='YODAS から学ぶ時間。Kaggle（20 時間）と並べる別の組として、既定は半分')
    r.add_argument('--pieces', type=int, default=int(os.environ.get('VI_PIECES', 0)), help='1〜3 語の切れ端を学ぶ本数（v4。比べる相手は v3）')
    sub.add_parser('show')
    a = ap.parse_args()
    if a.cmd == 'show':
        sys.exit(show())
    sha = subprocess.check_output(['git', '-C', os.path.dirname(ca.HERE), 'rev-parse', 'HEAD'], text=True).strip()
    sys.exit(run(a.max_hours, sha, a.yodas_hours, a.pieces))


if __name__ == '__main__':
    main()
