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
    assert out['models']['plamo8'][0] is True and out['models']['hymt30'][0] is True and out['models']['qwen32'][0] is True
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
    out = live(BIGTR_MODEL='hymt30', MAGI_VRAM_GB='16.1')
    assert out['tries'][0]['reply']['error'] == 'too_big' and out['tries'][0]['reply']['gpu_gb'] == 16.1 and not out['ok']


def test_smaller_machine_takes_the_smaller_model_the_user_named():
    # L4 が取れず T4（16.1 GB）が来たとき: 選ばれたモデルは載らない。利用者が決めてある小さい方があれば、それで同じ道を通す
    out = live(BIGTR_MODEL='qwen32', BIGTR_MODEL_SMALL='qwen14', MAGI_VRAM_GB='16.1')
    assert out['asked'] == 'qwen32' and out['model'] == 'qwen14' and out['first']['gpu_gb'] == 16.1
    assert out['models']['qwen32'][0] is False and out['models']['qwen14'][0] is True and out['models']['hymt30'][0] is False and out['models']['plamo8'][0] is True
    assert out['ok'] and out['tries'][0]['status']['model'] == 'qwen14' and out['tries'][0]['translate']['n'] == 24 and 'also' not in out
    # 小さい方を決めていなければ、替えない（載らないと断られて終わる）
    out = live(BIGTR_MODEL='qwen32', MAGI_VRAM_GB='16.1')
    assert 'asked' not in out and out['model'] == 'qwen32' and out['tries'][0]['reply']['error'] == 'too_big' and not out['ok']
    # 選ばれたモデルが載る機械では、小さい方を書いてあっても替えない。もう 1 つのモデルも見ない
    out = live(BIGTR_MODEL='qwen32', BIGTR_MODEL_SMALL='qwen14', BIGTR_ALSO='tg12')
    assert 'asked' not in out and out['model'] == 'qwen32' and out['tries'][0]['status']['model'] == 'qwen32' and 'also' not in out
    # 小さい方も載らない・一覧に無いときも替えない
    out = live(BIGTR_MODEL='qwen32', BIGTR_MODEL_SMALL='plamo31', MAGI_VRAM_GB='16.1')
    assert 'asked' not in out and out['tries'][0]['reply']['error'] == 'too_big'
    out = live(BIGTR_MODEL='qwen32', BIGTR_MODEL_SMALL='no-such', MAGI_VRAM_GB='16.1')
    assert 'asked' not in out and out['tries'][0]['reply']['error'] == 'too_big'


def test_on_the_smaller_machine_one_more_model_is_only_loaded_to_see_whether_the_list_is_right():
    # 一覧は大きさだけで「載る」と言う。小さい機械が来た回は、もう 1 つのモデルが本当に読み込めるかも見る（読み込めなければ理由を記録に残す）
    out = live(BIGTR_MODEL='qwen32', BIGTR_MODEL_SMALL='qwen14', BIGTR_ALSO='tg12', MAGI_VRAM_GB='16.1', BIGTR_FAKE_FAIL='load:tg12')
    assert out['ok'] and out['model'] == 'qwen14' and out['stop']['after'] == 'stopped'
    a = out['also']
    assert a['model'] == 'tg12' and a['how'] == 'also' and a['end']['error_kind'] == 'load' and a['diag'] and 'ok' not in a
    assert out['stop_also']['after'] == 'stopped'
    assert [x['how'] for x in out['tries']] == ['system', 'venv'] and out['tries'][1]['status']['model'] == 'qwen14'   # そのあとの別の置き場の道は、通したモデルのまま
    # 読み込めたときは、少しだけ訳して止める
    out = live(BIGTR_MODEL='qwen32', BIGTR_MODEL_SMALL='qwen14', BIGTR_ALSO='tg12', MAGI_VRAM_GB='16.1')
    assert out['also']['ok'] and out['also']['translate']['n'] == 4 and out['also']['status']['model'] == 'tg12' and out['stop_also']['engine_gone']
    # 同じモデル・載らないモデル・一覧に無いモデルは見ない
    for also in ('qwen14', 'plamo31', 'no-such'):
        assert 'also' not in live(BIGTR_MODEL='qwen32', BIGTR_MODEL_SMALL='qwen14', BIGTR_ALSO=also, MAGI_VRAM_GB='16.1')


def test_a_model_that_needs_a_newer_gpu_is_not_offered_on_the_smaller_machine():
    # T4 の世代（7.5）: 一覧の min_cap が 8.0 のモデルは、大きさが足りても「載らない」。もう 1 つのモデルとしても落とし始めない
    out = live(BIGTR_MODEL='qwen32', BIGTR_MODEL_SMALL='qwen14', BIGTR_ALSO='tg12', MAGI_VRAM_GB='16.1', MAGI_GPU_CAP='7.5')
    assert out['models']['tg12'][0] is False and out['models']['qwen14'][0] is True
    assert out['ok'] and out['model'] == 'qwen14' and 'also' not in out
    # 利用者が選んだものがその機械で動かせないときは、何も落とさずに断る
    out = live(BIGTR_MODEL='tg12', MAGI_VRAM_GB='16.1', MAGI_GPU_CAP='7.5')
    r = out['tries'][0]['reply']
    assert not out['ok'] and r['error'] == 'too_big' and r['why'] == 'gpu' and r['gpu_gb'] == 16.1
    # L4 の世代（8.9）では、これまでどおり選べる
    out = live(BIGTR_MODEL='tg12', MAGI_VRAM_GB='24.15', MAGI_GPU_CAP='8.9')
    assert out['ok'] and out['tries'][0]['status']['model'] == 'tg12'


def test_the_speed_check_goes_the_fast_way_and_measures_restarts():
    # 速い道の確かめ: 1 回目は速い道で、そのあと同じ機械で ▶ を押し直した形の読み込みを、条件を替えて測る
    out = live(BIGTR_MODEL='qwen14', BIGTR_PLAN='fast', BIGTR_VARIANTS='again,eager', MAGI_VRAM_GB='16.1')
    assert [t['how'] for t in out['tries']] == ['fast', 'again', 'eager'] and all(t['ok'] for t in out['tries'])
    assert out['ok'] and len(out['stops']) == 2 and all(x['after'] == 'stopped' for x in [out['stop']] + out['stops'])
    assert out['tries'][0]['marks'] and 'venv' not in out and 'also' not in out
    # 1 回目が通らなければ、読み込みの測り直しはしない（別の置き場への入れ直しもしない: はじめからそこに入れている）
    out = live(BIGTR_MODEL='qwen14', BIGTR_PLAN='fast', BIGTR_VARIANTS='again', MAGI_VRAM_GB='16.1', BIGTR_FAKE_FAIL='load')
    assert not out['ok'] and [t['how'] for t in out['tries']] == ['fast'] and out['stops'] == []


def test_a_llama_model_is_not_retried_with_another_vllm():
    # llama.cpp で動かすモデル: 別の置き場に vLLM を入れ直しても何も変わらないので、その道は通さない
    out = live(BIGTR_MODEL='plamo8', MAGI_VRAM_GB='16.1', BIGTR_FAKE_LLAMA='1')
    assert out['ok'] and [t['how'] for t in out['tries']] == ['system'] and 'venv' not in out and 'stop2' not in out
    assert out['tries'][0]['llama'] == {'gpu_mb': 5000} and out['stop']['after'] == 'stopped'
    out = live(BIGTR_MODEL='plamo8', MAGI_VRAM_GB='16.1', BIGTR_FAKE_LLAMA='1', BIGTR_FAKE_FAIL='load')
    assert not out['ok'] and len(out['tries']) == 1 and out['tries'][0]['end']['error_kind'] == 'load' and 'venv' not in out


def test_the_real_ending_asks_for_the_machine_to_be_returned():
    # 本番の終わり方: 止める合図のあと、ノートブックが機械を返す頼みを出す（机上では、受け付けられたことにする）。返事が続く間は「まだ返っていない」
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'asr/colab_bigtr_live.py'), 'end', '--model', 'plamo8', '--wait', '0', '--hold', '6', '--fake'],
                       capture_output=True, text=True, timeout=60, env=dict(os.environ))
    assert r.returncode == 0, r.stderr[-800:]
    out = json.loads([ln for ln in r.stdout.splitlines() if ln.startswith('END ')][-1][4:])
    assert out['end']['phase'] == 'ready' and out['translated'] and out['stop']['bye'] and out['returned'] is False
    last = out['after'][-1]
    assert last[1] == 'stopped' and last[2]['n'] >= 1 and last[2]['last'] == 200 and last[2]['ok'] == last[2]['n']
