"""GitHub から Colab を動かす道具（tools/colab_remote.py・colab_cell.py）。本物の Colab には触れない。"""
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [os.path.join(ROOT, 'tools'), os.path.join(ROOT, 'runner')]
import colab_lock  # noqa: E402
import colab_permit  # noqa: E402
import colab_remote as R  # noqa: E402

FAKE = '''#!/usr/bin/env python3
import os, sys
a = sys.argv[4:]
open(os.environ['CALLS'], 'a').write(' '.join(x if '=' not in x else x.split('=')[0] for x in a) + chr(10))
assert os.environ['GOOGLE_APPLICATION_CREDENTIALS'].endswith('adc.json')
if a[0] == 'new' and '--high-mem' in a:
    print("[colab] Backend returned HTTP 503 while allocating A100 at https://secret-host/"); sys.exit(1)
if a[0] == 'usage':
    print('Current balance: 87.5 compute units\\nUsage rate: %s/hr' % ('4.10' if os.path.exists(os.environ['CALLS'] + '.new') else '2.10'))
if a[0] == 'new':
    open(os.environ['CALLS'] + '.new', 'w').close()
if a[0] == 'exec':
    print('WATCH started'); print('ひみつの訳'); print('WATCH cpo 5 分'); print(os.environ['LAST'])
if a[0] == 'sessions':
    print('[colab] No active sessions found on server.')
'''


def _go(tmp_path, monkeypatch, capsys, argv, cfg=None, last='WATCH finished', held=False):
    (tmp_path / 'bin').mkdir(exist_ok=True)
    (tmp_path / 'bin/colab').write_text(FAKE)
    (tmp_path / 'bin/colab').chmod(0o755)
    for k, v in {'PATH': f"{tmp_path / 'bin'}:{os.environ['PATH']}", 'CALLS': str(tmp_path / 'calls'), 'LAST': last, 'GITHUB_OUTPUT': str(tmp_path / 'out'),
                 'KAGGLE_API_TOKEN': 'KEY', 'KAGGLE_USERNAME': 'me'}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(R, 'DIR', str(tmp_path / 'd'))
    monkeypatch.setattr(R, 'conf', lambda: cfg or {'action': 'start'})
    monkeypatch.setattr(colab_permit, 'main', lambda a: 0)
    monkeypatch.setattr(colab_lock, 'read', lambda strict=False: colab_lock.make('asr-colab', 'asr', held=held))
    os.makedirs(tmp_path / 'd', exist_ok=True)
    rc = R.main(argv)
    return rc, (tmp_path / 'out').read_text().split() if (tmp_path / 'out').exists() else [], capsys.readouterr().out, (tmp_path / 'calls').read_text().splitlines()


def test_start_takes_the_next_machine_and_hides_everything_else(tmp_path, monkeypatch, capsys):
    rc, out, said, calls = _go(tmp_path, monkeypatch, capsys, ['first'])
    assert rc == 0 and out == ['state=finished']
    assert [c.split()[0] for c in calls] == ['usage', 'new', 'new', 'usage', 'exec']
    assert 'WATCH cpo 5 分' in said and 'HTTP 503' in said
    assert not any(x in said for x in ('ひみつ', '87.5', 'secret-host', 'KEY'))
    assert 'ひみつの訳' in (tmp_path / 'd/exec.log').read_text()


def test_stops_before_using_more_units_than_allowed(tmp_path, monkeypatch, capsys):
    cfg = {'action': 'start', 'stages': 'lab', 'machines': ['--gpu L4'], 'max_hours': 9, 'max_units': 13}
    _, out, said, _ = _go(tmp_path, monkeypatch, capsys, ['first'], cfg)   # 1 時間に 2 ユニット（つながったままの 2.1 は数えない）→ 6.5 時間まで
    assert out == ['state=finished'] and '長くて 6.5 時間' in said and '2.1' not in said


def test_waits_until_a_machine_is_free(tmp_path, monkeypatch, capsys):
    slept = []
    monkeypatch.setattr(R.time, 'sleep', slept.append)
    monkeypatch.setattr(R.time, 'time', lambda: 1000.0 + sum(slept))
    cfg = {'action': 'start', 'machines': ['--gpu A100 --high-mem'], 'wait_min': 4}   # 見本の道具は、この機械をいつも断る
    rc, out, said, calls = _go(tmp_path, monkeypatch, capsys, ['first'], cfg)
    assert rc == 1 and out == ['state=none'] and slept == [R.PAUSE_S] * 3 and [c.split()[0] for c in calls] == ['usage'] + ['new'] * 4 and '待ちます' in said
    envs = []
    monkeypatch.setattr(R, 'cli', lambda *a, keep='': envs.extend(a) or (0, 'WATCH finished'))
    monkeypatch.setattr(R, 'output', lambda s: 0)
    R.cell(True, 2.0, 600.0)
    assert f'MAGI_WATCH_S={R.WATCH_S - 600}' in envs


def test_only_checks_the_permit_when_asked_for_usage(tmp_path, monkeypatch, capsys):
    rc, out, said, calls = _go(tmp_path, monkeypatch, capsys, ['first'], {'action': 'usage'})
    assert rc == 0 and out == ['state=none'] and calls == ['usage'] and '✅' in said


def test_does_not_start_while_another_colab_is_running(tmp_path, monkeypatch, capsys):
    rc, out, said, calls = _go(tmp_path, monkeypatch, capsys, ['first'], held=True)
    assert out == ['state=none'] and calls == ['usage'] and '⛔' in said


def test_watch_hands_over_when_time_is_up_and_stop_gives_the_machine_back(tmp_path, monkeypatch, capsys):
    rc, out, said, calls = _go(tmp_path, monkeypatch, capsys, ['watch'], last='WATCH running')
    assert out == ['state=running'] and calls[0].startswith('exec -s magi') and 'KAGGLE_API_TOKEN' not in calls[0]
    rc, out, said, calls = _go(tmp_path, monkeypatch, capsys, ['stop'])
    assert rc == 0 and [c.split()[0] for c in calls[1:]] == ['stop', 'usage', 'sessions'] and '残っている Colab: 0' in said


def test_cell_starts_once_and_reports_only_the_stage(tmp_path):
    run = tmp_path / 'ColabMagi/runner/colab_run.py'
    run.parent.mkdir(parents=True)
    run.write_text("import sys, time\nprint('▶️ ステージ cpo 開始', flush=True); print('ひみつ', flush=True); time.sleep(9)\n")
    with open(os.path.join(ROOT, 'tools/colab_cell.py'), encoding='utf-8') as f:
        src = f.read()
    for a, b in (("subprocess.run(f'rm -rf", "(lambda *a, **k: None)(f'rm -rf"), ('/content', str(tmp_path)), ('time.sleep(15)', 'time.sleep(0.1)')):
        assert a in src
        src = src.replace(a, b)
    (tmp_path / 'cell.py').write_text(src, encoding='utf-8')

    def cell(**env):
        return subprocess.run([sys.executable, str(tmp_path / 'cell.py')], capture_output=True, text=True, timeout=60, env=dict(os.environ, **env)).stdout.splitlines()
    one = cell(MAGI_START='1', MAGI_WATCH_S='0.5')
    assert one[0] == 'WATCH started' and one[-1] == 'WATCH running'
    assert cell(MAGI_START='1', MAGI_WATCH_S='0.1')[0] != 'WATCH started'   # 動いていれば二重には始めない
    two = cell(MAGI_START='0')
    assert two[-1] == 'WATCH finished' and any('WATCH cpo' in x for x in one + two)
    assert 'ひみつ' in two and not any('ひみつ' in x for x in one + two if x.startswith('WATCH'))   # 終わったら記録も送るが、公開される WATCH の行には入れない
    (run.parent / 'colab_next.py').write_text("import sys, time\nprint('➡️ 音声の学習を始めます', sys.argv[1:], flush=True); time.sleep(5)\n")
    asr = cell(MAGI_START='1', MAGI_STAGES='asr')   # 音声だけ
    assert asr[0] == 'WATCH started' and any('WATCH 音声' in x for x in asr) and asr[-1] == 'WATCH finished'
    assert (tmp_path / 'magi_runner.log').read_text().strip().endswith('[]')
    (run.parent / 'colab_lab.py').write_text("import sys, time\nprint('16:20:31 ===== run r1 を始めます', sys.argv[1:], flush=True); time.sleep(5)\n")
    lab = cell(MAGI_START='1', MAGI_STAGES='lab', MAGI_HOURS='2.5')   # 条件の比べ
    assert lab[0] == 'WATCH started' and any('WATCH r1' in x for x in lab) and lab[-1] == 'WATCH finished'
    assert (tmp_path / 'magi_runner.log').read_text().strip().endswith("['--max-hours', '2.5']")
