"""Colab で並べて動かす学習（.github/workflows/asr-colab-slots.yml）の、1 本ごとの準備。

  python3 asr/colab_slots.py                            # この push で足した・書き換えた条件の名前を、slots=[...] の形で書く
  python3 asr/colab_slots.py fit NAME TR SHA BRANCH     # 借りた道具（TR）を、この 1 本の条件・セル・Colab の名前に合わせる
  python3 asr/colab_slots.py back NAME TR               # Colab を返す。返せるまで繰り返し、返せなければ job を失敗にする
  python3 asr/colab_slots.py hold NAME TR               # 条件に hold_s があるときだけ: 終わったあと、機械が自分で返るのを見る
  python3 asr/colab_slots.py record NAME TR OUT         # 記録を暗号にする
"""
from __future__ import annotations

import glob
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS, LONGEST_H = 'asr/colab_runs', 4.5


def load(name: str) -> dict:
    """条件を読む。間違いは、Colab を開く前に止める。"""
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{1,24}', name):   # Colab の名前と、Kaggle の置き場の名前になる
        raise SystemExit(f'名前 {name} は使えません（小文字・数字・ハイフンで 25 字まで）')
    with open(f'{RUNS}/{name}.json', encoding='utf-8') as f:
        c = json.load(f)
    lost = [k for k in ('branch', 'program', 'machines', 'max_hours', 'key') if not c.get(k)]
    if lost or 'max_units' in c or not 0 < c['max_hours'] <= LONGEST_H or not os.path.exists(f'{HERE}/{c["program"]}'):
        raise SystemExit(f'{name} の条件が正しくありません（無いもの: {lost}。max_hours は {LONGEST_H} まで。max_units は書かない）')
    return c


def changed(before: str, branch: str) -> list[str]:
    """この push で足した・書き換えた条件のうち、この枝で動かすもの。"""
    if subprocess.run(['git', 'cat-file', '-e', f'{before}^{{commit}}'], capture_output=True).returncode:   # 新しい枝・書き直した枝
        before = 'HEAD~1'
    out = subprocess.run(['git', 'diff', '--no-renames', '--name-only', '--diff-filter=AM', before, 'HEAD', '--', f'{RUNS}/*.json'], check=True, capture_output=True, text=True).stdout
    names = [os.path.basename(p)[:-5] for p in out.split()]
    return [n for n in names if load(n)['branch'] == branch]


def swap(path: str, pairs: list[tuple[str, str]], out: str = '') -> None:
    with open(path, encoding='utf-8') as f:
        s = f.read()
    for a, b in pairs:
        if s.count(a) != 1:
            raise SystemExit(f'{path} に {a!r} が {s.count(a)} か所あります')
        s = s.replace(a, b)
    with open(out or path, 'w', encoding='utf-8') as f:
        f.write(s)


def fit(name: str, tr: str, sha: str, branch: str) -> None:
    c = load(name)
    with open(f'{tr}/tools/colab_remote.json', 'w', encoding='utf-8') as f:
        json.dump({**c, 'action': 'usage' if c.get('action') == 'usage' else 'start'}, f)   # usage = 残りのユニットを読むだけ（Colab を開かない）
    swap(f'{tr}/tools/colab_remote.py', [("NAME, WATCH_S, PAUSE_S = 'magi',", f"NAME, WATCH_S, PAUSE_S = 'magi-{name}',"),
                                         ('    if colab_lock.is_held(lock):', '    if False:   # 並べて動かすものは、共通の札を見ない'),
                                         ("if __name__ == '__main__':", f'sys.path.insert(0, {HERE!r})\nimport colab_patient  # noqa: E402\n'
                                          f'cli = colab_patient.wrap(DIR, why, {60 * float(c.get("spare_min", 30))})   # 返事が無いまま待ち続けない形に替える\n\n\nif __name__ == \'__main__\':')])
    swap(f'{HERE}/colab_cell.py', [("SHA = ''", f'SHA = {sha!r}'), ("RUN, SLOT = 'asr/COLAB_RUN.json', ''", f"RUN, SLOT = '{RUNS}/{name}.json', {name!r}"),
                                   ("'claude/project-thread-eqbu74'", repr(branch))], f'{tr}/tools/colab_cell.py')


def back(name: str, tr: str, sessions: str = '/tmp/colab_remote/sessions.json') -> None:
    for i in range(8):
        time.sleep(30 if i else 0)   # 返す操作は、通信の失敗で通らないことがある（12-30 の ne-s3k）
        out = subprocess.run([sys.executable, f'{tr}/tools/colab_remote.py', 'stop'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
        print(out, end='', flush=True)
        try:
            with open(sessions, encoding='utf-8') as f:
                held = f'"magi-{name}"' in f.read()   # 返せたときに、この名前が控えから消える
        except OSError:
            held = False
        if not held or ('残っている Colab: 0' in out and '⚠️ colab sessions' not in out):
            return
    raise SystemExit(f'::error::Colab（magi-{name}）を返せたことを確かめられません。機械が残って、ユニットが減り続けているかもしれません')


def hold(name: str, tr: str, tick=10.0) -> str:
    """機械の中のプログラムが自分で機械を返す確かめ（条件の hold_s 秒まで見る）。ここからは返さない（返すのは次の段。返っていれば、そこは空振りになる）。
    時間が過ぎても残っていたら、機械の中の記録（条件の hold_log）を読んで、暗号化する記録に入れる。公開の記録に出るのは、返ったかどうかと秒数だけ。"""
    c = load(name)
    if not c.get('hold_s'):
        return ''
    sys.path.insert(0, f'{tr}/tools')
    import colab_remote
    me, t0, seen = f'[{colab_remote.NAME}]', time.time(), False
    while time.time() - t0 < c['hold_s']:
        rc, text = colab_remote.cli('sessions', keep='hold.log')
        if rc == 0 and me not in text:
            print(f'機械は自分で返りました（見始めてから {time.time() - t0:.0f} 秒）' if seen else '見る機械がありません（取れなかったか、もう返っています）')
            return 'returned' if seen else 'none'
        seen = seen or me in text
        time.sleep(tick)
    print(f'{c["hold_s"]} 秒待っても、機械は自分では返りませんでした（次の段で返します）')
    if c.get('hold_log'):
        path = f'{tr}/tools/hold_read.py'
        with open(path, 'w', encoding='utf-8') as f:
            f.write(f"print(open({c['hold_log']!r}, encoding='utf-8', errors='replace').read()[-8000:].replace('WATCH ', ''))\n")
        colab_remote.cli('exec', '-s', colab_remote.NAME, '-f', path, '--timeout', '60', keep='hold.log')
    return 'stayed'


def record(name: str, tr: str, out: str) -> None:
    sys.path.insert(0, f'{tr}/tools')
    from drop_decrypt import encrypt
    from fetch_drop import key_to_pem
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode='w') as t:
        for p in glob.glob('/tmp/colab_remote/*.txt') + glob.glob('/tmp/colab_remote/*.log'):
            t.add(p, os.path.basename(p))
    with open(out, 'wb') as f:
        f.write(encrypt(b.getvalue(), key_to_pem(load(name)['key'])))


if __name__ == '__main__':
    if len(sys.argv) == 1:
        print('slots=' + json.dumps(changed(os.environ['BEFORE'], os.environ['BRANCH'])))
    else:
        {'fit': fit, 'hold': hold, 'back': back, 'record': record}[sys.argv[1]](*sys.argv[2:])
