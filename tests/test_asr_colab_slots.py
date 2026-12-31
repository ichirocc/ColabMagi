"""Colab で並べて動かす 1 本ごとの準備（asr/colab_slots.py）と、結果の置き場を分ける所。本物の Colab・Kaggle には触れない。"""
import glob
import json
import os
import subprocess

import pytest

from asr import colab_asr as ca
from asr import colab_slots as cs

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
GOOD = {'branch': 'b', 'program': 'colab_asr.py', 'machines': ['--gpu T4'], 'max_hours': 2, 'key': 'K'}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs(cs.RUNS)

    def git(*a):
        return subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *a], check=True, capture_output=True, text=True).stdout.strip()

    def commit(**files):
        for n, c in files.items():
            with open(f'{cs.RUNS}/{n}.json', 'w') as f:
                json.dump(c, f)
        git('add', '-A')
        git('commit', '-qm', 'x', '--allow-empty')
        return git('rev-parse', 'HEAD')
    git('init', '-q', '-b', 'b')
    return commit


def test_only_what_this_push_changed_for_this_branch(repo):
    old = repo(one=GOOD)
    repo(two=GOOD, other={**GOOD, 'branch': 'c'})          # ほかの枝の条件を取り込んでも、動かさない
    assert cs.changed(old, 'b') == ['two'] and cs.changed(old, 'c') == ['other']
    assert cs.changed('0' * 40, 'b') == ['two']             # 新しい枝（前の commit が無い）
    old = repo()
    os.remove(f'{cs.RUNS}/two.json')
    repo(three=GOOD)                                       # 似た条件を消して足すと、git には名前の変更に見える
    assert cs.changed(old, 'b') == ['three']


@pytest.mark.parametrize('wrong', [{'max_hours': 5}, {'max_units': 2}, {'key': ''}, {'program': 'nothing.py'}])
def test_wrong_conditions_stop_before_colab(repo, wrong):
    repo(one={**GOOD, **wrong})
    with pytest.raises(SystemExit):
        cs.load('one')


def test_name_must_fit_colab_and_kaggle(repo):
    with pytest.raises(SystemExit):
        cs.load('Ne_1')


def test_tool_and_cell_get_this_run(repo, tmp_path):
    repo(one=GOOD)
    os.makedirs('tr/tools')
    with open('tr/tools/colab_remote.py', 'w') as f:
        f.write("NAME, WATCH_S, PAUSE_S = 'magi', 19000, 90\n    if colab_lock.is_held(lock):\nif __name__ == '__main__':\n    main()\n")
    cs.fit('one', 'tr', 'abc', 'my/branch')
    tool, cell = open('tr/tools/colab_remote.py').read(), open('tr/tools/colab_cell.py', encoding='utf-8').read()
    assert "'magi-one', 19000" in tool and 'is_held' not in tool and json.load(open('tr/tools/colab_remote.json'))['action'] == 'start'
    patient, main = tool.index('cli = colab_patient.wrap(DIR, why, 1800.0)'), tool.index("if __name__ == '__main__':")
    assert tool.index('import colab_patient') < patient < main and tool.count('__main__') == 1      # 待ち続けない形に替えてから動き出す
    assert "SHA = 'abc'" in cell and "'asr/colab_runs/one.json', 'one'" in cell and "'my/branch'" in cell and 'eqbu74' not in cell
    compile(cell, 'cell', 'exec')


def test_watching_whether_the_machine_returns_itself(repo, tmp_path, monkeypatch, capsys):
    # プログラムが機械を自分で返す確かめ（条件の hold_s）: 名前が一覧から消えるまで見る。残っていれば、機械の中の記録を読む。ここからは返さない
    repo(one={**GOOD, 'hold_s': 0.3, 'hold_log': '/content/x.log'}, two=GOOD, three={**GOOD, 'hold_s': 0.3})
    os.makedirs('tr/tools')
    with open('tr/tools/colab_remote.py', 'w') as f:
        f.write("""NAME = 'magi-one'
CALLS, ANS = [], []
def cli(*a, keep=''):
    CALLS.append((a, keep))
    return ANS.pop(0) if len(ANS) > 1 else ANS[0]
""")
    import importlib
    import sys
    sys.modules.pop('colab_remote', None)
    monkeypatch.syspath_prepend('tr/tools')
    r = importlib.import_module('colab_remote')
    here, other = (0, '[magi-one] e1 | Hardware: T4\n[?] e2 | Hardware: L4\n'), (0, '[?] e2 | Hardware: L4\n')
    assert cs.hold('two', 'tr', tick=0) == '' and not r.CALLS                                # 条件に無ければ、何もしない
    r.ANS[:] = [here, (1, 'HTTP 503'), here, other]                                          # 一時的に一覧が読めなくても、返ったことにしない
    assert cs.hold('one', 'tr', tick=0) == 'returned' and [c[0][0] for c in r.CALLS] == ['sessions'] * 4 and '自分で返りました' in capsys.readouterr().out
    r.CALLS.clear()
    r.ANS[:] = [other]                                                                       # はじめから無い: 機械が取れなかった回
    assert cs.hold('one', 'tr', tick=0) == 'none' and '見る機械がありません' in capsys.readouterr().out
    r.CALLS.clear()
    r.ANS[:] = [here]                                                                        # 時間が過ぎても残っている: 記録を読む（ほかの手は出さない）
    assert cs.hold('one', 'tr', tick=0.05) == 'stayed' and r.CALLS[-1][0][:4] == ('exec', '-s', 'magi-one', '-f') and r.CALLS[-1][1] == 'hold.log'
    code = open('tr/tools/hold_read.py', encoding='utf-8').read()
    compile(code, 'x', 'exec')
    assert '/content/x.log' in code and all(c[0][0] in ('sessions', 'exec') for c in r.CALLS)
    r.CALLS.clear()
    assert cs.hold('three', 'tr', tick=0.05) == 'stayed' and all(c[0][0] == 'sessions' for c in r.CALLS)
    sys.modules.pop('colab_remote', None)


def test_every_condition_in_the_repo_is_right(monkeypatch):
    monkeypatch.chdir(ROOT)
    for p in glob.glob(f'{cs.RUNS}/*.json'):
        c = cs.load(os.path.basename(p)[:-5])
        assert c['branch'].startswith('claude/') and all('A100' not in m and 'H100' not in m for m in c['machines'])


def test_result_goes_to_its_own_place(tmp_path, monkeypatch):
    store, sent = tmp_path / 'store', []
    (store / 'state_s3t').mkdir(parents=True)
    (store / 'adopted').mkdir()
    (store / 'adopted/model.ckpt').write_text('old')
    monkeypatch.setattr(ca, 'ROOT', str(tmp_path / 'io'))
    monkeypatch.setattr(ca, 'LOG', str(tmp_path / 'log'))
    monkeypatch.setattr(ca, 'SLOT', 'one')
    monkeypatch.setattr(ca, 'TRY_SLUG', 'magi-asr-try-one')
    monkeypatch.setattr(ca.ka, 'S3_ARGS', (('s3t', []),))
    monkeypatch.setattr(ca, 'send', lambda d, slug, note: sent.append((slug, open(f'{d}/best.ckpt').read(), json.load(open(f'{d}/result.json'))['stage'])))
    assert ca.save_try(str(store)) is False and not sent     # 判定が終わっていなければ、送らない
    (store / 'eval_s3t.json').write_text('{}')
    (store / 'adopted/model_trained_s3t.ckpt').write_text('new')
    (store / 'state_s3t/GATED').write_text('{"adopt": false}')
    assert ca.save_try(str(store)) and sent[-1] == ('magi-asr-try-one', 'new', 's3t')
    (store / 'adopted/model.ckpt').write_text('taken')
    (store / 'state_s3t/GATED').write_text('{"adopt": true}')
    assert ca.save_try(str(store)) and sent[-1][1] == 'taken'
    assert ca.write_lock(True) is True and ca.read_lock() == (None, '')    # 札には触れない


def test_back_repeats_until_the_machine_is_returned(tmp_path, monkeypatch):
    import pytest
    from asr import colab_slots as cs
    ses, n = tmp_path / 'sessions.json', []
    monkeypatch.setattr(cs.time, 'sleep', lambda s: None)

    def stop(ok_at, left):
        def run(*a, **k):
            n.append(1)
            if len(n) == ok_at:
                ses.write_text('{}')
            return cs.subprocess.CompletedProcess(a, 0, stdout=f'残っている Colab: {left}\n')
        n.clear()
        ses.write_text('{"magi-x1": {}}')
        monkeypatch.setattr(cs.subprocess, 'run', run)
    stop(3, 2)
    cs.back('x1', 'tr', str(ses))
    assert len(n) == 3
    stop(0, 0)   # 機械がもう無い
    cs.back('x1', 'tr', str(ses))
    assert len(n) == 1
    stop(0, 1)
    with pytest.raises(SystemExit):
        cs.back('x1', 'tr', str(ses))
    assert len(n) == 8
