"""asr/kaggle_asr.py の GPU 側プログラムのうち、学習の見張り（train_loop）の判断だけを取り出して確かめる。
学習プロセスは偽物（印のファイルを書くだけ）に差し替える。"""
import json
import os
import sys
import textwrap
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import kaggle_asr as ka  # noqa: E402


def make(tmp_path, runs, left_h=5.0, targs=None, before=()):
    """runs: 学習 1 回ごとに (書く印の一覧, best_val, rc)。印が None = 始まる前に落ちた。戻り値: (状態, 使われた引数の一覧, 保存場所)"""
    src = ka.GPU_ENTRY
    a = src.index('    def train_loop(sdir, targs, dl):')
    b = src.index('    targs_s1 = list(__TRAIN_ARGS__)')
    state = tmp_path / 'state'
    state.mkdir()
    for m in before:
        (state / m).write_text('1')
    calls = []

    def supervise(cmd, wall_ts, hb=None, env=None):
        marks, best, rc = runs[len(calls)]
        calls.append(cmd)
        if marks is None:  # 学習が始まる前に落ちた（印にも保存にも触れない）
            return rc, 'ok'
        for m in ('PAUSED', 'PLATEAU', 'DIVERGED', 'OOM', 'NAN'):  # 本物の学習は始めに印を消す
            p = state / m
            if p.exists():
                p.unlink()
        for m in marks:
            (state / m).write_text('1')
        (state / 'train_state.json').write_text(json.dumps({'best_val': best, 'batch_sec': 240}))
        return rc, 'ok'

    g = {'os': os, 'sys': sys, 'json': json, 'time': time, 'supervise': supervise, 'STATE': str(state), 'W': '/w', 'data': '/d',
         'base': '/b', 'hb': '/tmp/hb', 'env': {}, 'dv': {'n': 1}, 'fl': {}, 'flags': str(state / 'FLAGS.json')}
    exec(textwrap.dedent(src[a:b]), g)
    t = targs or ['--epochs', '5', '--train-layers', '12', '--warmup', '500']
    return g['train_loop'](str(state), t, time.time() + left_h * 3600), calls, state


def layers_of(cmd):
    return cmd[cmd.index('--train-layers') + 1]


@pytest.mark.parametrize('mark', ['DONE', 'PLATEAU'])
def test_switch_to_24_when_line_not_reached(tmp_path, mark):
    # 学習側は、頭打ちのときも最後に DONE を書く。どちらの終わり方でも 20% を切っていなければ全 24 層へ
    st, calls, d = make(tmp_path, [(['DONE'] + ([mark] if mark != 'DONE' else []), 0.24, 0), (['DONE'], 0.21, 0)])
    assert st == 'trained' and [layers_of(c) for c in calls] == ['12', '24']
    assert (d / 'LAYERS').read_text() == '24' and (d / 'DONE').read_text() == 'finished'
    now = {k: calls[1][calls[1].index(k) + 1] for k in ('--epochs', '--lr-enc', '--llrd', '--warmup')}
    assert now == {'--epochs': '6', '--lr-enc': '1e-4', '--llrd': '0.9', '--warmup': '1000'}
    assert all(calls[1].count(k) == 1 for k in now)


def test_no_switch_below_line(tmp_path):
    st, calls, d = make(tmp_path, [(['DONE'], 0.19, 0)])
    assert st == 'trained' and len(calls) == 1 and not (d / 'LAYERS').exists() and (d / 'DONE').exists()


def test_switch_waits_for_next_run_when_no_time(tmp_path):
    st, calls, d = make(tmp_path, [(['DONE', 'PLATEAU'], 0.24, 0)], left_h=0.3)
    # DONE を残すと「学習済み」として判定に進んでしまう → 消して、次の実行で 24 層から始める
    assert st == 'paused' and len(calls) == 1 and (d / 'LAYERS').read_text() == '24' and not (d / 'DONE').exists()


def test_diverged_goes_to_gate_with_best(tmp_path):
    st, calls, d = make(tmp_path, [(['DONE', 'DIVERGED'], 0.254, 0)])
    assert st == 'trained' and len(calls) == 1 and not (d / 'LAYERS').exists() and (d / 'DONE').read_text() == 'diverged'


def test_paused_and_oom(tmp_path):
    st, calls, d = make(tmp_path, [(['OOM'], 0.24, 76), (['PAUSED'], 0.24, 0)])
    assert st == 'paused' and len(calls) == 2


def test_stage3_is_not_switched(tmp_path):
    (tmp_path / 'x').mkdir()
    st, calls, d = make(tmp_path / 'x', [(['DONE'], 0.24, 0)], targs=['--epochs', '2', '--train-layers', '24'])
    assert st == 'trained' and len(calls) == 1


def test_old_pause_mark_does_not_hide_a_crash(tmp_path):
    # 保管場所から来た「保存して止めた」の印が残っていると、学習が 1 歩も進まずに落ちても「一時停止」と数え、
    # Colab では 2 時間ごとの区切りを何度も空回りさせる（12-23 の GPU の試しで見つけた）
    st, calls, d = make(tmp_path, [(None, None, 1), (None, None, 1)], before=('PAUSED',))
    assert st == 'failed' and len(calls) == 2 and not (d / 'PAUSED').exists()
