"""Colab の 1 台で 2 本を動かす asr/colab_pair.py と、その条件の確かめ。学習は、印と環境だけを書く作り物。"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from asr import colab_pair as cp, colab_slots as cs  # noqa: E402

FAKE = '''import json, os, sys, time
e = os.environ
home = e['ASR_HOME']
json.dump({'t': time.time(), 'hours': float(sys.argv[3]), **{k: e.get(k) for k in ('ASR_SLOT', 'ASR_TMP', 'TMPDIR', 'JA_VRAM')}}, open(home + '/seen.json', 'w'))
time.sleep(0.5)
print('📈 epoch 0 step 1', flush=True)
json.dump(time.time(), open(home + '/going', 'w'))
time.sleep(float(e.get('SLEEP', 0.5)))
if e.get('BAD') and not os.path.exists(home + '/again'):
    open(home + '/again', 'w').close()
    sys.exit(1)
open(home + '/asr_saved', 'w').close()
'''


@pytest.fixture
def go(tmp_path, monkeypatch):
    (tmp_path / 'asr').mkdir()
    (tmp_path / 'asr/colab_ja.py').write_text(FAKE)
    monkeypatch.setattr(cp, 'HERE', str(tmp_path / 'asr'))
    monkeypatch.setattr(cp, 'TOP', str(tmp_path / 'top'))
    monkeypatch.setattr(cp, 'TICK_S', .05)
    os.makedirs(tmp_path / 'top')

    def run(hours=1.0, a=None, b=None):
        pair = [{'name': n, 'program': 'colab_ja.py', 'env': e or {}} for n, e in (('a', a), ('b', b))]
        rc = cp.run('t', pair, hours)

        def seen(n):
            p = tmp_path / f'top/pair/{n}'
            return json.loads((p / 'seen.json').read_text()) if (p / 'seen.json').exists() else None
        return rc, seen('a'), seen('b'), (tmp_path / 'top/asr_saved').exists(), tmp_path / 'top/pair'
    return run


def test_two_runs_share_nothing_and_the_second_waits_for_the_first(go):
    rc, a, b, saved, top = go(a={'JA_VRAM': '0.4'})
    assert rc == 0 and saved
    assert (a['ASR_SLOT'], b['ASR_SLOT']) == ('t-a', 't-b') and a['JA_VRAM'] == '0.4' and b['JA_VRAM'] is None
    assert a['ASR_TMP'] == a['TMPDIR'] != b['ASR_TMP'] == b['TMPDIR']
    assert b['t'] >= json.loads((top / 'a/going').read_text()) and b['hours'] <= a['hours']


def test_one_failure_leaves_the_other_and_only_the_failed_one_runs_again(go):
    rc, a, b, saved, _ = go(a={'BAD': '1'})
    assert rc == 1 and not saved
    rc, a2, b2, saved, _ = go(a={'BAD': '1'})
    assert rc == 0 and saved and a2['t'] > a['t'] and b2 == b


def test_stops_what_passes_the_deadline_and_does_not_start_a_late_second(go, monkeypatch):
    monkeypatch.setattr(cp, 'GRACE_S', 0)
    rc, a, b, saved, _ = go(hours=1 / 3600, a={'SLEEP': '60'})
    assert rc == 1 and a and b is None and not saved


def test_the_conditions_are_checked_before_a_machine_is_taken(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs('asr/colab_runs')
    ok = [{'name': 'a', 'program': 'colab_ja.py'}, {'name': 'b', 'program': 'colab_ja.py', 'env': {'JA_VRAM': '0.4'}}]

    def load(pair, program='colab_pair.py'):
        c = {'branch': 'x', 'program': program, 'machines': [''], 'max_hours': 1, 'key': 'k', **({'pair': pair} if pair else {})}
        json.dump(c, open('asr/colab_runs/tt.json', 'w'))
        return cs.load('tt')
    assert load(ok)['pair'] == ok and load(None, 'colab_ja.py')
    for pair, program in ((None, 'colab_pair.py'), (ok, 'colab_ja.py'), (ok[:1], 'colab_pair.py'), ([ok[0], ok[0]], 'colab_pair.py'),
                          ([ok[0], {'name': 'b', 'program': 'colab_asr.py'}], 'colab_pair.py')):
        with pytest.raises(SystemExit):
            load(pair, program)
