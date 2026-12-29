"""相乗りの道具（tools/colab_beside.py・beside_cell.py）と、CPU の文字起こしの、機械なしで確かめられる所。"""
import importlib.util
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONF = json.load(open(f'{ROOT}/tools/colab_beside.json', encoding='utf-8'))


def run_cell(step, conf, capsys):
    s = open(f'{ROOT}/tools/beside_cell.py', encoding='utf-8').read()
    assert s.count("STEP, C = 'check', {}") == 1
    g = {'__name__': 'cell'}
    exec(s.replace("STEP, C = 'check', {}", f'STEP, C = {step!r}, {conf!r}', 1).replace('sleep(sec)', 'sleep(0.05)'), g)
    return json.loads(capsys.readouterr().out.splitlines()[-1][7:]), g


def test_check_cell_answers(capsys):
    got, _ = run_cell('check', CONF, capsys)
    assert got['cpus'] >= 1 and got['MemAvailable'] > 0 and got['train'] is False


def test_launch_script_is_valid_shell(capsys, monkeypatch, tmp_path):
    _, g = run_cell('check', CONF, capsys)
    seen = {}

    class P:
        pid = 1

        def __init__(self, a, **k):
            seen.update(a=a, env=k['env'])
    g['TOP'] = str(tmp_path / 'x')
    monkeypatch.setattr(subprocess, 'Popen', P)
    monkeypatch.setenv('KAGGLE_API_TOKEN', 'x')
    g['launch']()
    monkeypatch.undo()
    assert subprocess.run(['bash', '-n', '-c', seen['a'][-1]]).returncode == 0
    assert 'KAGGLE_API_TOKEN' not in seen['env'] and '--beside /content/magi_runner.pid' in seen['a'][-1]


def test_half_of_physical_cores(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('cpu', f'{ROOT}/asr/drive_parquet_cpu.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for c in range(24):   # 12 コア × 2
        d = tmp_path / f'cpu{c}/topology'
        d.mkdir(parents=True)
        (d / 'thread_siblings_list').write_text(f'{c % 12},{c % 12 + 12}\n')
    monkeypatch.setattr(os, 'sched_getaffinity', lambda _: set(range(24)))
    assert m.half_cores(str(tmp_path)) == [6, 7, 8, 9, 10, 11, 18, 19, 20, 21, 22, 23]


def test_public_log_never_shows_the_link():
    s = open(f'{ROOT}/tools/colab_beside.py', encoding='utf-8').read()
    assert not [ln for ln in s.splitlines() if 'print(' in ln and 'unauthorized_redirect_uri' in ln and "'できました' if" not in ln]
