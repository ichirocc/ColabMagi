"""Colab を ▶ なしで動かすための許可（runner/colab_permit.py）。本物の Google・Kaggle には触れない。"""
import json
import os
import sys
import types
import urllib.parse

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'runner'))
pytest.importorskip('cryptography')
import colab_permit as C  # noqa: E402

INFO = {'type': 'authorized_user', 'client_id': 'i', 'client_secret': 's', 'refresh_token': '1//secret'}


def test_permit_can_be_opened_only_with_the_same_kaggle_key():
    b = C.seal(INFO, 'key')
    assert b'secret' not in b and C.unseal(b, 'key') == INFO
    with pytest.raises(Exception):
        C.unseal(b, 'other')


def test_restore_writes_a_private_file_and_masks_the_secrets(tmp_path, monkeypatch, capsys):
    out = tmp_path / 'adc.json'
    monkeypatch.setattr(C, 'exists', lambda: False)
    assert C.main(['restore', str(out)]) == 3 and not out.exists()
    monkeypatch.setattr(C, 'exists', lambda: True)
    monkeypatch.setattr(C, 'fetch', lambda: INFO)
    assert C.main(['restore', str(out)]) == 0
    assert json.loads(out.read_text()) == INFO and out.stat().st_mode & 0o77 == 0
    said = capsys.readouterr().out
    assert '::add-mask::1//secret' in said and said.count('secret') == 1


def _login(monkeypatch, scope, refresh='1//secret'):
    pytest.importorskip('colab_cli')
    from google_auth_oauthlib.flow import InstalledAppFlow
    shown, kept = [], []
    colab = types.ModuleType('google.colab')
    colab.userdata = types.SimpleNamespace(get=lambda k: {'KAGGLE_API_TOKEN': 'key', 'KAGGLE_USERNAME': 'me'}[k])
    import google
    monkeypatch.setitem(sys.modules, 'google.colab', colab)
    monkeypatch.setattr(google, 'colab', colab, raising=False)
    disp = types.ModuleType('IPython.display')
    disp.HTML, disp.display = (lambda x: x), shown.append
    monkeypatch.setitem(sys.modules, 'IPython', types.ModuleType('IPython'))
    monkeypatch.setitem(sys.modules, 'IPython.display', disp)
    monkeypatch.setenv('KAGGLE_API_TOKEN', '')
    monkeypatch.setenv('KAGGLE_USERNAME', '')
    monkeypatch.setattr(C.subprocess, 'check_call', lambda *a, **k: 0)
    monkeypatch.setattr(C, 'usage', lambda info: 'Current balance: 87.50 compute units\nUsage rate: 0.00/hr\nActive assignments: 0')
    monkeypatch.setattr(C, 'store', kept.append)
    monkeypatch.setattr('builtins.input', lambda *_: ' 4/code ')
    asked = {}
    monkeypatch.setattr(InstalledAppFlow, 'fetch_token', lambda self, **k: asked.update(k) or {'scope': scope, 'refresh_token': refresh})
    C.login()
    assert asked == {'code': '4/code'}
    return shown[0], kept


def test_login_asks_only_for_colab_and_keeps_the_permit_sealed(monkeypatch, capsys):
    html, kept = _login(monkeypatch, ' '.join(C.SCOPES))
    q = urllib.parse.parse_qs(urllib.parse.urlparse(html.split('href="')[1].split('"')[0]).query)
    assert q['scope'] == [' '.join(C.SCOPES)] and q['access_type'] == ['offline'] and q['code_challenge']   # コードだけ見られても使えない（PKCE）
    assert not any(x in q['scope'][0] for x in ('drive', 'cloud-platform'))
    info = C.unseal(kept[0], 'key')
    assert info['refresh_token'] == '1//secret' and info['type'] == 'authorized_user'
    said = capsys.readouterr().out
    assert '残りのユニット: 87.50' in said and 'secret' not in said and info['client_secret'] not in said


def test_login_without_the_colab_scope_keeps_nothing(monkeypatch, capsys):
    _, kept = _login(monkeypatch, 'openid')
    assert kept == [] and '❌' in capsys.readouterr().out


def test_a_permit_saved_moments_ago_is_found(monkeypatch):
    """作ったばかりの置き場は、一覧の検索に出ない。直接たずねて見つける。無いときは False。"""
    monkeypatch.setenv('KAGGLE_USERNAME', 'u')
    for status, want in (('ready', True), (RuntimeError('404 - Not Found'), False)):
        def kaggle(*a):
            if a[1] == 'list':
                return 'No datasets found\n'
            assert a == ('datasets', 'status', 'u/magi-colab-permit')
            if isinstance(status, Exception):
                raise status
            return status
        monkeypatch.setattr(C, '_kaggle', kaggle)
        assert C.exists() is want
