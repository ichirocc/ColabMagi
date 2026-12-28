"""Colab の 1 台で、学習を 2 本いっしょに動かす（GPU が片方の準備・検証・保存を待つ時間を、もう片方が使う）。

  python asr/colab_pair.py run --max-hours 1     # Colab の中で（asr/colab_cell.py が、条件 asr/colab_runs/<名前>.json の program を見て呼ぶ）

条件の pair に 2 本を書く: [{"name": "a", "program": "colab_ja.py", "env": {...}}, {"name": "b", ...}]。
  ・分けるもの: 作業場所、一時ファイル、記録、結果の置き場（magi-asr-ja-trained-<条件の名前>-<name>）、GPU の記憶の割合（env の JA_VRAM）
  ・2 本目は、1 本目の学習が動き出してから始める。準備（pip とバッチを決める測定）が重なると、入れている途中の部品や、足りない記憶に当たるため
  ・締切は 2 本とも同じ時刻。片方が失敗しても、もう片方は続ける。もう一度動かしたときは、結果を保存できていない方だけを動かす
バッチは空いている記憶で決まるので、判定に使う学習を載せるときは、1 本だけのときと同じ大きさになることを先に確かめる。
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = '/content'
GOING = '📈'          # 学習が動き出した印（train_asr.py が 2 分ごとに書く行）
WAIT_S = 25 * 60     # 1 本目が動き出すのを待つ上限。過ぎたら、待たずに 2 本目も始める
TICK_S = 2
MIN_H = .5           # 残りがこれより短ければ、2 本目は始めない（準備と保存だけで終わる）
GRACE_S = 5 * 60     # 締切を過ぎても終わらない 1 本を、止めるまでの時間


def log(*a) -> None:
    print(time.strftime('%H:%M:%S'), *a, flush=True)


class Run:
    """2 本のうちの 1 本。出力は、名前を頭に付けて流す。"""

    def __init__(self, slot: str, c: dict):
        self.slot, self.c, self.name, self.home = slot, c, c['name'], f'{TOP}/pair/{c["name"]}'
        self.saved, self.p, self.going, self.t = f'{self.home}/asr_saved', None, threading.Event(), {}

    def start(self, hours: float) -> None:
        os.makedirs(f'{self.home}/tmp', exist_ok=True)
        env = {**os.environ, **self.c.get('env', {}), 'ASR_SLOT': f'{self.slot}-{self.name}', 'ASR_HOME': self.home,
               'ASR_TMP': f'{self.home}/tmp', 'TMPDIR': f'{self.home}/tmp'}
        self.t['start'] = time.time()
        log(f'▶️ [{self.name}] を始めます（長くて {hours:.2f} 時間）')
        self.p = subprocess.Popen([sys.executable, '-u', f'{HERE}/{self.c["program"]}', 'run', '--max-hours', f'{hours:.2f}'], stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', env=env, start_new_session=True)
        threading.Thread(target=self.pump, daemon=True).start()

    def pump(self) -> None:
        for line in self.p.stdout:
            print(f'[{self.name}] {line}', end='', flush=True)
            if GOING in line and not self.going.is_set():
                self.t['going'] = time.time()
                self.going.set()

    def alive(self) -> bool:
        if self.p is None:
            return False
        if self.p.poll() is None:
            return True
        if 'end' not in self.t:
            self.t['end'] = time.time()
            log(f'⏹️ [{self.name}] が終わりました rc={self.p.returncode} 保存={"済み" if os.path.exists(self.saved) else "まだ"}')
        return False

    def kill(self) -> None:
        log(f'🛑 [{self.name}] が締切を過ぎたので止めます')
        for s, wait in ((signal.SIGTERM, 60), (signal.SIGKILL, 60)):
            try:
                os.killpg(self.p.pid, s)
                self.p.wait(wait)
                return
            except ProcessLookupError:
                return
            except subprocess.TimeoutExpired:
                pass


def run(slot: str, pair: list[dict], max_hours: float) -> int:
    end = time.time() + max_hours * 3600
    runs = [Run(slot, c) for c in pair]
    todo = [r for r in runs if not os.path.exists(r.saved)]
    for i, r in enumerate(todo):
        if i:
            first, t0 = todo[0], time.time()
            while first.alive() and not first.going.is_set() and time.time() - t0 < WAIT_S:
                time.sleep(TICK_S)
        left = (end - time.time()) / 3600
        if i and left < MIN_H:
            log(f'⏭️ [{r.name}] は、残り {left:.2f} 時間なので始めません')
            break
        r.start(left)
    while any([r.alive() for r in todo]):
        if time.time() > end + GRACE_S:
            for r in todo:
                if r.alive():
                    r.kill()
        time.sleep(TICK_S)
    done = [r.name for r in runs if os.path.exists(r.saved)]
    clock = {r.name: {k: time.strftime('%H:%M:%S', time.localtime(v)) for k, v in r.t.items()} for r in todo}
    log('🔎 PAIR', json.dumps({'saved': done, 'clock': clock}, ensure_ascii=False))
    if len(done) < len(runs):
        return 1
    open(f'{TOP}/asr_saved', 'w').close()
    return 0


def main() -> None:
    p = argparse.ArgumentParser().add_subparsers(dest='cmd', required=True).add_parser('run')
    p.add_argument('--max-hours', type=float, required=True)
    slot = os.environ['ASR_SLOT']
    with open(f'{HERE}/colab_runs/{slot}.json', encoding='utf-8') as f:
        pair = json.load(f)['pair']
    sys.exit(run(slot, pair, p.parse_args(sys.argv[2:]).max_hours))


if __name__ == '__main__':
    main()
