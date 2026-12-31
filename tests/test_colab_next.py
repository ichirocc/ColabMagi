"""翻訳のあとに、同じ Colab で音声の学習を続ける仕組み（runner/colab_next.py）。"""
import json
import os
import signal
import subprocess
import sys
import textwrap
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'runner'))
import colab_lock  # noqa: E402
import colab_next as N  # noqa: E402

RUNNER = os.path.dirname(os.path.abspath(N.__file__))


def _git(cwd, *a):
    subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@example.com', '-C', str(cwd), *a], check=True, capture_output=True)


def _repo(path, files: dict, branch='main'):
    path.mkdir(parents=True)
    _git(path, 'init', '-q', '-b', branch)
    for k, v in files.items():
        (path / k).parent.mkdir(parents=True, exist_ok=True)
        (path / k).write_text(textwrap.dedent(v), encoding='utf-8')
    _git(path, 'add', '-A')
    _git(path, 'commit', '-qm', 'x')
    return path


def test_pip_is_put_back_to_the_state_before_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(N, 'CONTENT', str(tmp_path))
    now = {'numpy': '2.0', 'transformers': '4.50', 'torch': '2.9'}
    monkeypatch.setattr(N, 'pip_list', lambda: dict(now))
    N.save_pip()
    now.update(transformers='5.1', gguf='0.17')
    N.save_pip()   # 2 回目は上書きしない
    cmds = []
    monkeypatch.setattr(N.subprocess, 'run', lambda cmd, **k: cmds.append(cmd[3:]) or subprocess.CompletedProcess(cmd, 0, '', ''))
    N.undo_pip()
    assert cmds == [['uninstall', '-y', 'gguf'], ['install', '-q', '--no-deps', 'transformers==4.50']]


def test_one_part_that_cannot_be_fetched_does_not_block_the_others(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(N, 'CONTENT', str(tmp_path))
    now = {'numpy': '2.0', 'torch': '2.9.0+cu126', 'peft': '0.17'}
    monkeypatch.setattr(N, 'pip_list', lambda: dict(now))
    N.save_pip()
    now.update(numpy='2.4', torch='2.10', peft='0.19')

    def pip(cmd, **k):   # torch の +cu126 の版は、部品の置き場（PyPI）には無い
        bad = any('+cu126' in x for x in cmd)
        if not bad:
            now.update(x.split('==') for x in cmd if '==' in x)
        return subprocess.CompletedProcess(cmd, int(bad), '', '')
    monkeypatch.setattr(N.subprocess, 'run', pip)
    N.undo_pip()
    assert now == {'numpy': '2.0', 'torch': '2.10', 'peft': '0.17'}
    out = capsys.readouterr().out
    assert 'torch==2.9.0+cu126' in out and '違いは 1 件' in out


def test_hand_over_only_when_it_is_switched_on(monkeypatch):
    went, cfg = [], {'enabled': False}
    monkeypatch.setattr(N, 'swap', lambda argv: went.append(argv))
    monkeypatch.setattr(N, 'refresh', lambda: True)
    monkeypatch.setattr(N, 'conf', lambda: cfg)
    monkeypatch.delenv('MAGI_RETRY', raising=False)
    N.hand_over(0, ['--stages', 'gate'])
    assert went == []
    cfg['enabled'] = True
    N.hand_over(2, [])                       # GPU なし
    N.hand_over(colab_lock.BUSY_RC, [])      # ほかが使用中
    assert went == []
    N.hand_over(1, ['--stages', 'gate'])
    assert went == [['--after', '1', '--stages', 'gate']]
    monkeypatch.setenv('MAGI_RETRY', '1')    # やり直しのあとは、もう続けない
    N.hand_over(0, [])
    assert len(went) == 1


def test_code_is_swapped_for_the_newest_of_the_branch(tmp_path, monkeypatch):
    src = _repo(tmp_path / 'src', {'runner/a.py': 'old\n', 'pipeline/reboot_v2_rules.json': '{"colab": {"then_asr": {"enabled": false}}}'}, 'claude/x')
    subprocess.run(['git', 'clone', '-q', '-b', 'claude/x', str(src), str(tmp_path / 'c')], check=True)
    monkeypatch.setattr(N, 'HERE', str(tmp_path / 'c' / 'runner'))
    assert N.conf() == {'enabled': False}
    (src / 'pipeline/reboot_v2_rules.json').write_text('{"colab": {"then_asr": {"enabled": true}}}')
    _git(src, 'commit', '-qam', 'y')
    assert N.refresh() and N.conf() == {'enabled': True}
    monkeypatch.setattr(N, 'HERE', str(tmp_path / 'none' / 'runner'))
    assert not N.refresh() and N.conf() == {}


ASR = '''
    import os, sys, time
    n = 'n.txt'
    k = int(open(n).read()) if os.path.exists(n) else 0
    open(n, 'w').write(str(k + 1))
    print('引数', sys.argv[1:], '回', k, 'よけいな環境変数', [x for x in os.environ if x.startswith(('MAGI_', 'HF_'))], flush=True)
    if os.environ.get('BUSY') and k == 0:
        sys.exit(6)
    try:
        time.sleep(float(os.environ.get('SLEEP', 0)))
    except KeyboardInterrupt:
        print('音声の後片付け', flush=True)
        sys.exit(130)
    print('音声おわり', flush=True)
'''


def _start(tmp_path, rc, **env):
    src = _repo(tmp_path / 'asr_src', {'asr/colab_asr.py': ASR}, 'asr')
    (tmp_path / 'content').mkdir()
    drv = tmp_path / 'drv.py'
    drv.write_text(textwrap.dedent(f'''
        import sys, time
        sys.path.insert(0, {RUNNER!r})
        import colab_next as N
        N.CONTENT, N.RAM_DISK = {str(tmp_path / "content")!r}, {str(tmp_path / "ram")!r}
        N.conf = lambda: dict(enabled=True, branch='asr', url={str(src)!r}, max_hours=6)
        N.refresh = lambda: True
        N.pip_list = lambda: {{}}
        N.gpu_used_mb = lambda: 0
        _s = time.sleep
        N.time.sleep = lambda s: _s(min(s, 0.2))
        _run = N.subprocess.run
        N.subprocess.run = lambda cmd, **k: _run(cmd, **k) if cmd[0] == 'git' else None
        sys.exit(N.after({rc}, ['--stages', 'gate', '--skip-pip']))
    '''), encoding='utf-8')
    e = dict(os.environ, MAGI_HOLDER='colab-17', HF_HOME='/x', **env)
    e.pop('MAGI_RETRY', None)
    return subprocess.Popen([sys.executable, '-u', str(drv)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=tmp_path, env=e, start_new_session=True)


def test_speech_runs_after_translation(tmp_path):
    p = _start(tmp_path, 0, BUSY='1')   # 1 回目は、下ろしたばかりの札が見えて始まらない → 待ってやり直す
    out = p.communicate(timeout=60)[0]
    assert p.returncode == 0, out
    assert "['run', '--max-hours', '6', '--after', 'colab-17'] 回 0 よけいな環境変数 []" in out
    assert '回 1' in out and '音声おわり' in out and '1 分待って' in out
    assert (tmp_path / 'content/asr_runner.pid').exists() and '音声おわり' in (tmp_path / 'content/asr_runner.log').read_text(encoding='utf-8')
    assert '🔁' not in out


def test_failed_translation_is_tried_again_after_speech(tmp_path):
    p = _start(tmp_path, 1)
    out = p.communicate(timeout=60)[0]
    assert out.index('音声おわり') < out.index('🔁 翻訳を') < out.index('GPU がありません')   # 新しいコードの colab_run.py に入れ替わった
    assert p.returncode == 2


def test_gpu_is_released_only_when_everything_is_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(N, 'CONTENT', str(tmp_path))
    done = lambda: (tmp_path / N.RELEASE).exists()
    N.release(0)
    assert not done()                        # 翻訳の保存が済んでいない
    N.mark(N.SAVED)
    N.release(1)
    assert not done()                        # 翻訳が途中で止まった
    N.release(0)
    assert done()                            # 翻訳だけの回
    N.clear_marks()
    assert not done() and not (tmp_path / N.SAVED).exists()
    N.mark(N.SAVED)
    (tmp_path / 'asr_runner.pid').write_text('1')
    N.release(0)
    assert not done()                        # 続けた音声が保存できていない
    N.mark(N.ASR_SAVED)
    N.release(0)
    assert done()
    nb = json.load(open(os.path.join(os.path.dirname(RUNNER), 'notebooks/magi_colab_run.ipynb'), encoding='utf-8'))
    cell = ''.join(nb['cells'][1]['source'])
    compile(cell, 'cell', 'exec')
    assert f"os.path.exists('/content/{N.RELEASE}')" in cell and cell.index('flush_and_unmount') < cell.index('runtime.unassign()')


def test_stop_button_reaches_speech_and_waits_for_its_clean_up(tmp_path):
    p = _start(tmp_path, 1, SLEEP='60')
    t = time.time()
    while not (tmp_path / 'n.txt').exists() and time.time() - t < 30:
        time.sleep(0.1)
    time.sleep(0.5)
    os.killpg(os.getpgid(p.pid), signal.SIGINT)
    out = p.communicate(timeout=60)[0]
    assert '音声の後片付け' in out and '🔁' not in out and p.returncode != 0


def test_room_is_made_only_when_the_disk_is_short(tmp_path, monkeypatch):
    monkeypatch.setattr(N, 'CONTENT', str(tmp_path))
    monkeypatch.setattr(N, 'RAM_DISK', str(tmp_path / 'ram'))
    monkeypatch.setattr(N, 'gpu_used_mb', lambda: 5)
    free = [100e9]
    monkeypatch.setattr(N.shutil, 'disk_usage', lambda p: type('U', (), {'free': free[0]}))

    def fill():
        for d in ('ram', 'magi_fast_cache', 'magi'):
            (tmp_path / d).mkdir(exist_ok=True)
    fill()
    N.make_room(True)
    assert sorted(os.listdir(tmp_path)) == ['magi', 'magi_fast_cache']   # 空きがあれば、消すのは RAM 上の作業場所だけ
    free[0] = 10e9
    fill()
    N.make_room(False)                                                    # 翻訳が途中で止まったとき、作業フォルダは残す
    assert os.listdir(tmp_path) == ['magi']
    fill()
    N.make_room(True)
    assert os.listdir(tmp_path) == []


def test_speech_alone_ignores_an_old_translation(monkeypatch, capsys):
    monkeypatch.setenv('MAGI_HOLDER', 'colab-1')
    monkeypatch.setattr(N, 'run_asr', lambda cfg: print('音声', cfg['branch'], os.environ.get('MAGI_HOLDER')) or 0)
    assert N.main() == 0
    assert '音声 claude/project-thread-eqbu74 None' in capsys.readouterr().out


def test_waits_for_the_speech_data_until_the_given_time(monkeypatch, capsys):
    """音声の「始めてよい」がまだなら、時刻まで最新の設定を見ながら待つ。切られたとき・間に合わないときは始めない。"""
    clock, seen = [1000.0], []

    def wait(settings, until='1970-01-01T01:00Z'):
        clock[0], seq = 1000.0, list(settings)
        cur = [seq.pop(0)]
        monkeypatch.setattr(N, 'conf', lambda: dict({'wait_until': until, 'branch': 'asr'}, **cur[0]))

        def refresh():
            seen.append(clock[0])
            cur[0] = seq.pop(0) if seq else cur[0]
            return True
        monkeypatch.setattr(N, 'refresh', refresh)
        return N.wait_go(sleep=lambda s: clock.__setitem__(0, clock[0] + s), now=lambda: clock[0])
    on, not_yet, off = dict(enabled=True), dict(enabled=True, go=False), dict(enabled=False, go=False)
    assert wait([on])['branch'] == 'asr' and not seen                       # go を書かなければ、今までどおりすぐ始める
    assert wait([not_yet, not_yet, dict(on, go=True)])['go'] is True and seen == [1120.0, 1240.0]
    assert capsys.readouterr().out.count('準備ができるのを待っています（01:00 UTC まで）') == 1
    assert wait([not_yet, off]) == {} and wait([off]) == {}
    assert wait([not_yet]) == {} and 3600 <= clock[0] < 3600 + 120          # 時間切れ
    assert '間に合わなかった' in capsys.readouterr().out
    assert wait([dict(not_yet, wait_until=None)]) == {}                     # 時刻が無ければ待たない
    monkeypatch.setattr(N, 'conf', lambda: off)
    assert N.after(3, []) == 3
