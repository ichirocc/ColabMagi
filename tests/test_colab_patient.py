"""colab_patient.py（Colab の道具を待ち続けない形で動かす）の確かめ。偽の道具を使い、Colab にはつながない。"""
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../asr')
import colab_patient as cp  # noqa: E402

SLOT = 'vi-v4-pall'   # 条件の見本


def ok(what: str, cond) -> None:
    assert cond, what


# 偽の道具: 呼ばれた引数と環境を calls.jsonl に残し、FAKE の筋書きどおりに動く
FAKE = '''
import json, os, sys, time
d = os.environ['FAKE_DIR']; n = len(open(d + '/calls.jsonl').readlines()) if os.path.exists(d + '/calls.jsonl') else 0
open(d + '/calls.jsonl', 'a').write(json.dumps({'a': sys.argv[1:], 'timeout': os.environ.get('REQUEST_TIMEOUT'), 'cred': os.environ.get('GOOGLE_APPLICATION_CREDENTIALS')}) + '\\n')
do = os.environ['FAKE'].split(',')[min(n, len(os.environ['FAKE'].split(',')) - 1)]
if do == 'lost': print('RuntimeError: Connection was lost.', flush=True); time.sleep(60)          # 既知の不具合の形: 失敗の行を出したまま終わらない
if do == 'good': print('WATCH started', flush=True); print('inner line', flush=True); time.sleep(0.2); print('WATCH finished', flush=True)
if do == 'stuck': print('WATCH started', flush=True); time.sleep(60)                               # 始まったあとで、つながりが切れたまま戻らない
if do == 'bad': print('requests.exceptions.HTTPError: 503 Server Error', flush=True); sys.exit(3)
'''


def cli(d: str, plan: str, spare=0.0):
    os.environ.update(FAKE=plan, FAKE_DIR=d)
    open(f'{d}/fake.py', 'w').write(FAKE)
    return cp.wrap(d, lambda t: 'why', spare, tool=(sys.executable, f'{d}/fake.py'))


def calls(d: str) -> list:
    return [json.loads(x) for x in open(f'{d}/calls.jsonl')]


START = ('exec', '-s', 'magi-x', '-f', 'c.py', '--timeout', '0', '--env', 'MAGI_WATCH_S=100', '--env', 'MAGI_START=1', '--env', 'MAGI_HOURS=0.0005')   # 1.8 秒

TOOL = '''import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.environ.get('COLAB_REMOTE_DIR', '/tmp/colab_remote')
NAME, WATCH_S, PAUSE_S = 'magi', 19000, 90
def cli(*a, keep=''): raise SystemExit('old cli')
def why(t): return t
def first():
    if colab_lock.is_held(lock):
        return 1
def main(argv):
    print(cli.__module__, NAME); return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
'''


def test_does_not_wait_forever_for_an_answer():
    os.environ.pop('REQUEST_TIMEOUT', None)
    cp.FIRST_S, cp.OTHER_S = 0.8, 0.8

    with tempfile.TemporaryDirectory() as d:          # ふつうに終わる
        rc, text = cli(d, 'good', 5)(*START, keep='exec.log')
        c = calls(d)
        ok('終了コード 0', rc == 0 and text.count('WATCH') == 2)
        ok('つながるまで 90 秒待つ設定が渡る', c[0]['timeout'] == '90' and c[0]['cred'] == f'{d}/adc.json')
        ok('引数がそのまま渡る', c[0]['a'] == ['--config', f'{d}/sessions.json', *START] and len(c) == 1)
        ok('記録に全文が残る', open(f'{d}/exec.log').read() == text and 'inner line' in text)

    with tempfile.TemporaryDirectory() as d:          # 1 回目は合図が来ない → 止めて、頼み直しで動く
        t0 = time.time()
        rc, text = cli(d, 'lost,good', 5)(*START, keep='exec.log')
        ok('頼み直しで動く', rc == 0 and 'WATCH finished' in text and len(calls(d)) == 2)
        ok('待ち続けない', time.time() - t0 < 4)
        ok('止めた回の失敗の行も、記録に残る', 'Connection was lost' in open(f'{d}/exec.log').read() and 'Connection' not in text)

    with tempfile.TemporaryDirectory() as d:          # 2 回とも合図が来ない → あきらめる（機械は次の段が返す）
        rc, text = cli(d, 'lost', 5)(*START, keep='exec.log')
        ok('2 回であきらめる', rc and 'WATCH' not in text and len(calls(d)) == 2)

    with tempfile.TemporaryDirectory() as d:          # 始まったあとで固まる → 上限で止め、二重には始めない
        t0 = time.time()
        rc, text = cli(d, 'stuck', 0.5)(*START, keep='exec.log')
        ok('上限で止める', rc and text.count('WATCH') == 1 and 2.0 < time.time() - t0 < 5 and len(calls(d)) == 1)

    with tempfile.TemporaryDirectory() as d:          # 始めるとき以外の頼みも、固まったら止める。頼み直しはしない
        rc, text = cli(d, 'lost')('usage', keep='usage.txt')
        ok('ほかの頼みも待ち続けない', rc and len(calls(d)) == 1)
        rc, text = cli(d, 'bad,bad')('new', '-s', 'magi-x', '--gpu', 'T4', keep='new.log')
        ok('失敗の終了コードはそのまま', rc == 3 and '503' in open(f'{d}/new.log').read())

    ok('見守りの続きには、外からの上限を付けない', cp.limits(('exec', '--env', 'MAGI_START=0', '--env', 'MAGI_WATCH_S=9'), 60) == (0.8, None))
    ok('記録を読むだけの exec', cp.limits(('exec', '-s', 'x', '-f', 'hold_read.py', '--timeout', '60'), 60) == (None, 0.8))

    # 借りた道具への差し込み: fit で書き換えた道具が、この cli を使う
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(f'{d}/tr/tools')
        open(f'{d}/tr/tools/colab_remote.py', 'w').write(TOOL)
        subprocess.run([sys.executable, 'asr/colab_slots.py', 'fit', SLOT, f'{d}/tr', '0' * 40, 'claude/x'], check=True, cwd=f'{HERE}/..')
        r = subprocess.run([sys.executable, f'{d}/tr/tools/colab_remote.py'], capture_output=True, text=True)
        ok('差し込んだ道具が動く: ' + r.stderr[-200:], r.stdout.split() == ['colab_patient', f'magi-{SLOT}'])
        s = open(f'{d}/tr/tools/colab_remote.py').read()
        ok('待つ余りが条件から渡る', f'wrap(DIR, why, {60 * float(json.load(open(f"{HERE}/../asr/colab_runs/{SLOT}.json")).get("spare_min", 30))})' in s)
