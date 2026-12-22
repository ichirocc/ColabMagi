"""asr/kaggle_asr.py の GPU 側プログラムのうち、学習の見張り（train_loop）の判断だけを取り出して確かめる。
学習プロセスは偽物（印のファイルを書くだけ）に差し替える。"""
import glob
import json
import os
import sys
import tarfile
import textwrap
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import kaggle_asr as ka, stop_rule  # noqa: E402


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

    g = {'os': os, 'sys': sys, 'glob': glob, 'json': json, 'time': time, 'supervise': supervise, 'STATE': str(state), 'W': '/w', 'data': '/d',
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


def lr_of(cmd):
    return cmd[cmd.index('--lr-enc') + 1]


FULL = ['--epochs', '6', '--train-layers', '24', '--lr-enc', '1e-4', '--llrd', '0.9', '--warmup', '1000']


def test_collapse_with_all_layers_is_retried_once_and_gently(tmp_path):
    # 全 24 層で崩れたら、最良の重みから学習率を小さくして 1 回だけやり直す。もう一度崩れたら最良で判定へ
    st, calls, d = make(tmp_path, [(['DONE', 'DIVERGED'], 0.18, 0), (['DONE', 'DIVERGED'], 0.17, 0)], targs=FULL, before=('best.ckpt', 'last.ckpt', 'layers12_last.ckpt'))
    assert st == 'trained' and [lr_of(c) for c in calls] == ['1e-4', '3e-5']
    assert (d / 'CALM').exists() and (d / 'best.ckpt').exists() and (d / 'DONE').read_text() == 'diverged'
    assert not (d / 'last.ckpt').exists() and not (d / 'layers12_last.ckpt').exists()  # 次の学習は best.ckpt から始まる


def test_gentle_retry_counts_as_newer(tmp_path):
    # やり直すと歩数は 0 から数え直す。保管場所の見張りが「巻き戻り」と見て捨てないこと
    st, calls, d = make(tmp_path, [(['DONE', 'DIVERGED'], 0.18, 0)], targs=FULL, before=('best.ckpt', 'last.ckpt'), left_h=0.3)
    assert st == 'paused' and len(calls) == 1
    g = {'os': os, 'glob': glob, 'json': json}
    a = ka.GPU_ENTRY.index('def progress_all(store_dir):')
    exec(ka.GPU_ENTRY[a:ka.GPU_ENTRY.index('\n\n', a)], g)
    new = g['progress_all'](str(tmp_path))
    old = {'state': {'gs': 3000, 'layers': 24, 'has_ckpt': True}}
    assert ka.ahead(new, old) and not ka.ahead(old, new)


def test_removing_the_judged_state_is_not_a_rollback(tmp_path):
    # 仕上げの段の場所を空けるため、判定が済んだ学習の続き（last.ckpt）を消しても、保管場所の見張りが「巻き戻り」と見て捨てないこと
    d = tmp_path / 'state'
    d.mkdir()
    (d / 'train_state.json').write_text(json.dumps({'gs': 49000, 'layers_changed': {'from': 12, 'to': 24}}))
    for f in ('last.ckpt', 'best.ckpt', 'DONE'):
        (d / f).write_text('49000' if f == 'DONE' else 'x')
    old = ka.progress_all(str(tmp_path))
    (d / 'GATED').write_text('{}')
    (d / 'last.ckpt').unlink()
    new = ka.progress_all(str(tmp_path))
    assert new == old and not ka.ahead(old, new)
    with tarfile.open(tmp_path / 'p.pack', 'w') as t:
        t.add(d, arcname='state')
    assert ka.pack_info(str(tmp_path / 'p.pack'))['progress'] == new  # 展開せずに読んでも同じ
    assert ka.ahead(dict(new, state_s3a={'gs': 400, 'layers': 0, 'has_ckpt': True}), old)


def test_one_crash_after_the_switch_is_not_the_end(tmp_path):
    st, calls, d = make(tmp_path, [(['DONE'], 0.24, 0), (None, None, 1), (['DONE'], 0.15, 0)])
    assert st == 'trained' and [layers_of(c) for c in calls] == ['12', '24', '24']


def test_stop_rule_is_patient_at_the_peak():
    v = stop_rule.verdict
    assert v([0.25, 0.27, 0.29, 0.30], 0.2, 0.25) is None           # 学習率の山での一時的な悪化
    assert v([0.25, 0.27, 0.29, 0.30, 0.30, 0.30], 0.4, 0.25) == 'DIVERGED'  # 山を過ぎても戻らない
    assert v([0.45, 0.60, 0.80], 0.1, 0.25) == 'DIVERGED'           # はっきり崩れた
    flat = [0.20, 0.199, 0.20, 0.201, 0.2, 0.2, 0.199, 0.2, 0.2]
    assert v(flat, 0.5, 0.199) is None and v(flat, 0.7, 0.199) == 'PLATEAU'
    assert v([0.25, 0.22, 0.20, 0.19, 0.18, 0.175, 0.17, 0.165, 0.16], 0.9, 0.16) is None
