"""Kaggle が「混み合っている」（429）と断るとき、待ってやり直し、「無い」「だれも使っていない」と取り違えない（12-23 に発生）。"""
import json
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import colab_asr as ca  # noqa: E402
from asr import kaggle_asr as ka  # noqa: E402


@pytest.fixture
def cli(tmp_path, monkeypatch):
    """偽の kaggle コマンド。答え（終了コード, 文）を順に返し、最後の答えを繰り返す。"""
    waits = []
    monkeypatch.setattr(ka.time, 'sleep', waits.append)
    monkeypatch.setenv('PATH', f'{tmp_path}:{os.environ["PATH"]}')

    def answers(*a):
        (tmp_path / 'answers.json').write_text(json.dumps(a))
        (tmp_path / 'kaggle').write_text(f'#!{sys.executable}\nimport json, sys\np = {str(tmp_path / "answers.json")!r}\na = json.load(open(p))\n'
                                         'rc, text = a[0]\njson.dump(a[1:] or a, open(p, "w"))\nprint(text)\nsys.exit(rc)\n')
        (tmp_path / 'kaggle').chmod(0o755)
        return waits
    return answers


BUSY = (1, '429 Client Error: Too Many Requests for url: https://api.kaggle.com/v1/x')


def test_waits_while_busy(cli):
    waits = cli(BUSY, BUSY, BUSY, BUSY, (0, 'ready'))
    assert ka._kaggle('datasets', 'status', 'u/x', tries=1)[0] == 0 and waits == [ka.BUSY_S] * 4


def test_gives_up_in_the_end(cli):
    waits = cli(BUSY)
    rc, out = ka._kaggle('datasets', 'status', 'u/x')
    assert rc == 1 and '429' in out and len(waits) == ka.BUSY_TRIES


def test_other_failures_as_before(cli):
    waits = cli((1, '403 Client Error: Forbidden'))
    assert ka._kaggle('datasets', 'status', 'u/x')[0] == 1 and waits == [15, 30, 45]
    cli((1, '404 Client Error: Not Found'))
    assert ka._kaggle('datasets', 'status', 'u/x')[0] == 404


# 偽の kagglehub。版 5 は作り直しの途中（must が無い）、版 4 が揃っている、版 3 も揃っている（古い）。版 4 は始めの 2 回、混雑で断られる
FAKE = r'''
import json, os
N = os.path.join(os.path.dirname(__file__), 'n.json')
class Resp:
    def __init__(self, code): self.status_code = code
class Err(OSError):
    def __init__(self, code): super().__init__(str(code)); self.response = Resp(code)
def notebook_output_download(h, path=None, output_dir=None):
    v = int(h.split('/')[-1]); log = json.load(open(N)) if os.path.exists(N) else []
    log.append([v, bool(output_dir)]); json.dump(log, open(N, 'w'))
    if v > 4: raise Err(404)
    if v == 4 and len([x for x in log if x[0] == 4]) in (1, 2): raise Err(429)
    if output_dir:
        if os.path.exists(output_dir): raise FileExistsError(output_dir)
        os.makedirs(output_dir + '/.complete')
        if v == 4 and len([x for x in log if x == [4, True]]) == 1: raise ConnectionError('cut')
        open(output_dir + '/rep.json', 'w').write(str(v))
    return 'x'
'''


@pytest.mark.parametrize('numbered', [True, False])
def test_newest_whole_version(tmp_path, numbered):
    pkg = tmp_path / 'lib' / 'kagglehub'; pkg.mkdir(parents=True)
    (pkg / '__init__.py').write_text(FAKE)
    if numbered:
        (pkg / 'clients.py').write_text('import contextlib\nbuild_kaggle_client = contextlib.nullcontext\n')
        (pkg / 'handle.py').write_text('parse_notebook_handle = str\n')
        (pkg / 'http_resolver.py').write_text('def _get_current_version(c, h):\n    return 5\n')
    dst = tmp_path / 'out'; dst.mkdir(); (dst / 'half').write_text('x')
    r = subprocess.run([sys.executable, '-c', ka.OLDER.replace('time.sleep(60)', 'time.sleep(0)'), 'u/nb', str(dst), 'rep.json'], capture_output=True, text=True,
                       env={**os.environ, 'PYTHONPATH': str(tmp_path / 'lib')})
    assert r.returncode == 0 and '前の版（4）' in r.stdout, r.stderr
    assert (dst / 'rep.json').read_text() == '4' and not (dst / 'half').exists()
    asked = json.loads((pkg / 'n.json').read_text())
    assert max(v for v, _ in asked) == (5 if numbered else 40)


def test_unreadable_shared_lock_is_left_alone(tmp_path, monkeypatch):
    """共通の札を読めないだけのとき、「だれも使っていない」と見なして書き換えない。"""
    calls = []

    def kaggle(*a, **k):
        calls.append(a[1])
        if a[1] == 'list':
            return 0, f'u/{ca.SHARED_SLUG},x'
        return (1, BUSY[1]) if a[1] == 'download' else (0, '')
    monkeypatch.setattr(ca.ka, '_kaggle', kaggle)
    monkeypatch.setattr(ca, 'ME', str(tmp_path / 'me')); monkeypatch.setattr(ca, 'LOG', str(tmp_path / 'log'))
    monkeypatch.setenv('KAGGLE_USERNAME', 'u')
    assert ca.write_lock(True, 'start', '', slug=ca.SHARED_SLUG) is False and calls == ['list', 'download']


def test_every_file_is_fetched_once(tmp_path, monkeypatch):
    """分けて同時に取っても、どのファイルも、ちょうど 1 回ずつ取る。"""
    import re
    names = [f'shards/audio_{i:03d}.bin' for i in range(11)] + ['manifests/train_real.jsonl', 'prep_report.json', 'result.json', 'x_01.txt', 'log', 'old.bin']
    for n in names:
        assert sum(bool(re.search(p, n)) for p in ka.SPLIT) == 1, n
    asked = []

    def kaggle(*a, **k):
        asked.append(a[-1])
        open(tmp_path / 'd' / 'prep_report.json', 'w').write('{}')
        return 0, ''
    monkeypatch.setattr(ka, '_kaggle', kaggle)
    monkeypatch.setattr(ka, 'older_output', lambda *a: False)
    monkeypatch.setenv('KAGGLE_USERNAME', 'u')
    assert ka.fetch_output('nb', str(tmp_path / 'd'), 'prep_report.json') == '' and sorted(asked) == sorted(ka.SPLIT)
    monkeypatch.setattr(ka, '_kaggle', lambda *a, **k: (1, 'boom') if a[-1] == ka.SPLIT[2] else (0, ''))
    assert ka.fetch_output('nb', str(tmp_path / 'd'), 'prep_report.json') == 'boom'
