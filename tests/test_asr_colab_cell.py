"""Colab の中で動くセル（asr/colab_cell.py）と、その条件（asr/COLAB_RUN.json）。本物の Colab・Kaggle には触れない。"""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RUNNER = '''import os, sys, time
top = {top!r}
n = len(open(top + '/calls').read().split()) if os.path.exists(top + '/calls') else 0
open(top + '/calls', 'a').write(sys.argv[3] + ' ')
assert not any(k.startswith('MAGI_') for k in os.environ) and os.environ['KAGGLE_API_TOKEN'] == 'KEY'
print('22:12:27 📈 epoch 0 step 413（全体の 8.5%・1周 1219）loss 0.425', flush=True)
print('ひみつの文', flush=True)
time.sleep(6)
print('学習プロセス終了 rc=0 理由=ok（1 回目）', flush=True)
if n + 1 >= {good}:
    open(top + '/asr_saved', 'w').close()
'''


@pytest.fixture
def go(tmp_path):
    top = tmp_path / 'content'
    repo = tmp_path / 'repo'
    (repo / 'asr').mkdir(parents=True)
    top.mkdir()

    def git(*a):
        return subprocess.run(['git', '-C', str(repo), '-c', 'user.name=t', '-c', 'user.email=t@t', *a], check=True, capture_output=True, text=True).stdout.strip()

    def run(good=1, program='colab_asr.py', **env):
        (repo / 'asr/COLAB_RUN.json').write_text(json.dumps({'program': program}))
        (repo / 'asr' / program).write_text(RUNNER.format(top=str(top), good=good))
        git('init', '-q', '-b', 'b')
        git('add', '-A')
        git('commit', '-qm', 'x')
        sha = git('rev-parse', 'HEAD')
        (repo / 'asr' / program).write_text('raise SystemExit("動かすのは決めたコミット")')   # あとからブランチが進んでも、決めたコミットで動く
        git('commit', '-qam', 'y')
        src = open(os.path.join(ROOT, 'asr/colab_cell.py'), encoding='utf-8').read()
        for a, b in (("SHA = ''", f'SHA = {sha!r}'), ("'https://github.com/ichirocc/ColabMagi.git', 'claude/project-thread-eqbu74'", f"{str(repo)!r}, 'b'"),
                     ("TOP = '/content'", f'TOP = {str(top)!r}'), ('TICK_S, SAY_EVERY = 15, 20', 'TICK_S, SAY_EVERY = 0.5, 3'), ("'-m', 'pip'", "'-c', 'pass'")):
            assert src.count(a) == 1, a
            src = src.replace(a, b)
        r = subprocess.run([sys.executable, '-c', src], capture_output=True, text=True, timeout=60,
                           env={**os.environ, 'KAGGLE_API_TOKEN': 'KEY', 'MAGI_START': '1', 'MAGI_HOURS': '1.64', 'MAGI_STAGES': 'x', **env})
        assert r.returncode == 0, r.stderr
        return r.stdout.splitlines(), (top / 'calls').read_text().split()
    return run


def test_runs_the_fixed_commit_and_says_only_how_far_it_got(go):
    out, calls = go()
    said = [x for x in out if x.startswith('WATCH ')]
    assert said[0] == 'WATCH started' and 'WATCH 学習 8.5% 0 分' in said and said[-2:] == ['WATCH 結果は保管場所へ保存しました', 'WATCH finished']
    assert calls == ['1.64'] and not any('ひみつ' in x for x in said) and 'ひみつの文' in out


def test_runs_the_program_named_in_the_conditions(go):
    out, calls = go(program='colab_ja.py')
    assert calls == ['1.64'] and out[-1] == 'WATCH finished'


def test_goes_on_once_when_the_result_was_not_saved(go):
    out, calls = go(good=2)
    assert calls == ['1.64', '1.64'] and out[-2:] == ['WATCH 結果は保管場所へ保存しました', 'WATCH finished'] and any('もう一度' in x for x in out)
    out, calls = go(good=9)
    assert len(calls) == 4 and out[-2:] == ['WATCH 結果は保存できていません', 'WATCH finished']


def test_hands_over_when_the_watching_time_is_up(go):
    out, calls = go(MAGI_WATCH_S='1')
    assert out[-1] == 'WATCH running' and len(calls) == 1


def test_limits_agreed_with_the_user():
    c = json.load(open(os.path.join(ROOT, 'asr/COLAB_RUN.json'), encoding='utf-8'))
    kinds = {m.split()[1] for m in c['machines']}   # 機械は L4 か T4。1 時間あたりの高い A100 や H100 は使わない
    assert c['max_units'] <= 4.6 and kinds and kinds <= {'L4', 'T4'} and c['action'] in ('usage', 'start', 'stop')
    assert os.path.exists(os.path.join(ROOT, 'asr', c['program']))
