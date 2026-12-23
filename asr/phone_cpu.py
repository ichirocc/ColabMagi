"""日本語の認識モデルの使用メモリと時間を、スマホと同じ ARM の CPU で測る（GitHub の無料の ARM 機）。

  python -m asr.phone_cpu --ev ev --app MagiTranslator の置き場

1. アプリの実行部（rtranslator-native の例 parakeet_bench）で、今の日本語モデルを動かす
2. onnxruntime で、今のモデルと入れ替え候補（asr/ja_compare.py の 3 つ）を同じ声で動かす
スマホでの時間は、実機の記録（今のモデルは音声 1 秒あたり 0.22〜0.27 秒）に 2 の比をかけて見積もる。
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import statistics
import subprocess
import sys
import threading
import time

import numpy as np
import soundfile as sf

from asr import ja_compare as jc

SECS = (3, 5, 10)


def watch(cmd, **env):
    """cmd を動かし、出力と、終わりごろ・最大の使用メモリ（MB。ファイルの写しは数えない）を出す。"""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, **env})
    out, mem = [], []
    t = threading.Thread(target=lambda: out.append(p.stdout.read()))
    t.start()
    while p.poll() is None:
        try:
            m = re.search(r'RssAnon:\s+(\d+)', open(f'/proc/{p.pid}/status').read())
        except OSError:
            break
        if m:
            mem.append(int(m[1]) / 1024)
        time.sleep(0.05)
    t.join()
    print(out[0].strip())
    print(f'  使用メモリ: 動かしている間 {statistics.median(mem[-25:]):.0f} MB、最大 {max(mem):.0f} MB', flush=True)


def one(ev, name):
    voice = np.concatenate([sf.read(p, dtype='float32')[0] for p in sorted(glob.glob(ev + '/wav/read_*.wav'))[:12]])
    f = jc.MODELS[name][0]()
    for s in SECS:
        sf.write('len.wav', voice[:s * jc.SR], jc.SR)
        f('len.wav')
        w, c = [], []
        for _ in range(4):
            a, b = time.time(), time.process_time()
            f('len.wav')
            w.append(time.time() - a)
            c.append(time.process_time() - b)
        print(f'  {s} 秒の声: {min(w):.2f} 秒（音声 1 秒あたり {min(w) / s:.3f}、CPU {min(c):.2f} 秒）')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ev', required=True)
    ap.add_argument('--app')
    ap.add_argument('--one', choices=jc.MODELS)
    a = ap.parse_args()
    if a.one:
        return one(a.ev, a.one)
    jc.Parakeet()       # アプリのモデルを取ってくる
    print('アプリの実行部（4 スレッド）: ' + jc.MODELS['parakeet'][1])
    watch([a.app + '/rtranslator-native/target/release/examples/parakeet_bench', glob.glob('app_model/**/config.json', recursive=True)[0].rsplit('/', 1)[0],
           *map(str, SECS)], RTRANSLATOR_THREADS='4')
    for name, (_, label) in jc.MODELS.items():
        print('onnxruntime（4 スレッド）: ' + label)
        watch([sys.executable, '-m', 'asr.phone_cpu', '--ev', a.ev, '--one', name])


if __name__ == '__main__':
    main()
