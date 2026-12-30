"""Colab の公式の道具（google-colab-cli）を、返事が無いまま待ち続けないように動かす。asr/colab_slots.py の fit が、借りた道具の cli をこれに替える。

公式の道具の既知の不具合（googlecolab/google-colab-cli の #285。0.8.1 でも同じ）: できたての機械は、つながるまでに 20〜40 秒かかることがあるが、
道具は 10 秒しか待たない。過ぎると失敗の行を出したまま、終わらずに残る。残っている間、機械も付いたままになり、単位が減り続ける（12-30 に 37 分続いた）。
同じ形を手元で作って確かめた（本物の道具と、つながりを 25 秒おくらせた Jupyter）: 既定では失敗して終わらず、下の設定では 40 秒で動いた。
- 待つ長さを延ばす: 環境変数 REQUEST_TIMEOUT（道具が使う jupyter-kernel-client が読む）
- 始まりの合図（WATCH の行）が FIRST_S 秒来なければ、道具だけを止めて、同じ機械にもう一度頼む。頼み直しは AGAIN 回まで（中のプログラムが動いていれば、二重には始まらない）
- 上限（条件の max_hours ＋ spare_min）を過ぎても終わらなければ、外から止める。機械は、次の段の「Colab を返す」が返す
- 出てきた行は、その場で記録に書く。途中で止めても、記録が残る"""
from __future__ import annotations

import os
import subprocess
import threading
import time

FIRST_S, AGAIN, OTHER_S = 240, 1, 300   # 始まりの合図を待つ秒数、頼み直しの回数、始めるとき以外の頼みの上限の秒数


def limits(a: tuple, spare_s: float) -> tuple:
    """(始まりの合図を待つ秒数か None, 全体の上限の秒数か None)。始めるとき以外の exec と、new・stop・usage は、全体の上限だけを見る。"""
    env = dict(x.split('=', 1) for x in a if x.startswith('MAGI_') and '=' in x)
    if a[0] != 'exec' or 'MAGI_START' not in env:
        return None, OTHER_S
    hours = float(env.get('MAGI_HOURS') or 0)            # 見守りの続き（MAGI_START=0）には書かれていない: 上限は中のプログラムだけが見る
    return FIRST_S, hours * 3600 + spare_s if hours else None


def once(cmd: list, env: dict, first, total, path: str, say=print) -> tuple:
    """1 回動かす。戻り値 = (終了コード, 全文, 止めた理由か '')。"""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', env=env)
    seen, over, stopped, t0 = threading.Event(), threading.Event(), [], time.time()

    def guard():
        while not over.wait(min(1.0, (first or total or 60) / 20)):
            t = time.time() - t0
            why = 'no_first' if first and not seen.is_set() and t > first else 'too_long' if total and t > total else ''
            if why:
                stopped.append(why)
                p.kill()
                return
    w = threading.Thread(target=guard, daemon=True)
    w.start()
    out, f = [], open(path, 'a', encoding='utf-8') if path else None
    try:
        for ln in p.stdout:
            out.append(ln)
            if f:
                f.write(ln)
                f.flush()
            if ln.startswith('WATCH '):
                seen.set()
                say(ln, end='', flush=True)
        rc = p.wait()
    finally:
        over.set()
        if f:
            f.close()
    w.join(2)
    return rc, ''.join(out), (stopped or [''])[0]


def wrap(folder: str, why, spare_s=1800.0, tool=('colab', '--auth=adc')):
    """借りた道具の cli(*a, keep='') と同じ形の関数を返す。spare_s = 上限（max_hours）のあとに待つ秒数。中のプログラムが結果を戻し終えるまでの分。"""
    def cli(*a: str, keep: str = '') -> tuple:
        env = dict(os.environ, GOOGLE_APPLICATION_CREDENTIALS=f'{folder}/adc.json')
        env.setdefault('REQUEST_TIMEOUT', '90')
        first, total = limits(a, spare_s)
        cmd = [*tool, '--config', f'{folder}/sessions.json', *a]
        for n in range(1 + (AGAIN if first else 0)):
            rc, text, cut = once(cmd, env, first, total, f'{folder}/{keep}' if keep else '')
            if cut:
                print(f'⚠️ colab {a[0]} を止めました（{"始まりの合図が来ない" if cut == "no_first" else "上限の時間を過ぎた"}、{n + 1} 回目）', flush=True)
            if cut != 'no_first':
                break
        if rc and not cut:
            print(f'⚠️ colab {a[0]} が終了コード {rc}: {why(text)}', flush=True)
        return rc or bool(cut), text
    return cli
