"""高精度で訳すモードの、Colab での通しの確かめ（asr/colab_bigtr_live.py）を偽の係で動かす。本物の Colab・GPU には触れない。"""
import json
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


def live(**env):
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'asr/colab_bigtr_live.py'), 'run', '--max-hours', '0.2', '--fake'],
                       capture_output=True, text=True, timeout=120, env={**os.environ, **env})
    assert r.returncode == 0, r.stderr[-800:]
    last = [ln for ln in r.stdout.splitlines() if ln.startswith('RESULT ')][-1]
    return json.loads(last[7:])


def test_no_model_means_nothing_runs():
    out = live(BIGTR_MODEL='')
    assert out == {'model': '', 'ok': False, 'why': 'no_model'}          # モデルは利用者が選ぶ。勝手に選ばない
    assert live(BIGTR_MODEL='no-such')['why'] == 'unknown_model'


def test_whole_path_like_the_app():
    out = live(BIGTR_MODEL='qwen32')
    assert out['ok'] and out['first']['phase'] == 'idle' and out['first']['gpu_gb'] == 24
    assert out['models']['hymt3'][0] is False and out['models']['qwen32'][0] is True
    t = out['tries']
    assert [x['how'] for x in t] == ['system', 'venv'] and t[0]['end']['phase'] == 'ready'
    assert t[0]['translate']['n'] == 24 and t[0]['translate']['errors'] == {} and t[0]['selftest']['ok']
    assert t[0]['status']['model'] == 'qwen32' and out['stop']['bye'] and out['stop']['engine_gone'] and out['stop']['after'] == 'stopped'
    # 動いたあとは、止めてから ▶ の押し直しと同じ形（新しい仲立ち）で、別の置き場の道も 1 回通す
    assert t[1]['end']['phase'] == 'ready' and t[1]['translate']['n'] == 4 and out['stop2']['after'] == 'stopped' and out['ok_any']


def test_load_failure_is_tried_once_more_from_another_place():
    out = live(BIGTR_MODEL='plamo31', BIGTR_FAKE_FAIL='load')
    t = out['tries']
    assert [x['how'] for x in t] == ['system', 'venv'] and t[0]['end']['error_kind'] == 'load' and t[0]['diag']
    assert t[1]['reply']['phase'] == 'load' and t[1]['end']['phase'] == 'ready'                 # 落とし直さず、読み込みからやり直す
    assert out['ok'] is False and out['ok_any'] is True and 'stop2' not in out                    # 出荷している道は失敗、別の置き場では動いた


def test_memory_shortage_is_not_retried():
    out = live(BIGTR_MODEL='plamo31', BIGTR_FAKE_FAIL='oom')
    assert len(out['tries']) == 1 and out['tries'][0]['end']['error_kind'] == 'oom' and not out['ok'] and out['stop']['bye'] and 'venv' not in out


def test_too_big_is_refused_before_anything_starts():
    out = live(BIGTR_MODEL='hymt3')
    assert out['tries'][0]['reply']['error'] == 'too_big' and out['tries'][0]['reply']['gpu_gb'] == 24 and not out['ok']
