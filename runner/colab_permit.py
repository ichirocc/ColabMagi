"""Colab を ▶ なしで（GitHub から、Google 公式の google-colab-cli で）動かすための、Google の許可。

許可を出すのは利用者だけ。利用者が自分の Colab で notebooks/colab_permit.ipynb を 1 回動かし、Google の画面で許可する。
- 求めるのは Colab を動かす許可だけ（openid・メールアドレス・colaboratory）。Google ドライブや Google Cloud の中身には触れない。
- もらった許可は Kaggle の鍵で暗号化して、利用者自身の非公開データセット magi-colab-permit に置く。画面にも記録にも出さない。
- やめるとき: python runner/colab_permit.py revoke（または https://myaccount.google.com/connections で削除）。置いてある許可も使えなくなる。

  python runner/colab_permit.py restore <書き出す先>   # Actions 用: 許可を取り出して GOOGLE_APPLICATION_CREDENTIALS の形で置く
  python runner/colab_permit.py revoke                 # Google に取り消しを伝え、置いてある許可も消す
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request

CLI = 'google-colab-cli==0.8.1'
SCOPES = ['openid', 'https://www.googleapis.com/auth/userinfo.email', 'https://www.googleapis.com/auth/colaboratory']
SLUG, FILE = 'magi-colab-permit', 'permit.bin'


def _fernet(token: str):
    from cryptography.fernet import Fernet
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(b'magi-colab-permit:' + token.encode()).digest()))


def seal(info: dict, token: str) -> bytes:
    return _fernet(token).encrypt(json.dumps(info).encode())


def unseal(blob: bytes, token: str) -> dict:
    return json.loads(_fernet(token).decrypt(blob))


def _kaggle(*a: str) -> str:
    r = subprocess.run(['kaggle', *a], capture_output=True, text=True, timeout=240)
    if r.returncode:
        raise RuntimeError(f'kaggle {a[0]} {a[1]}: {(r.stdout + r.stderr)[-300:]}')
    return r.stdout


def _dataset() -> str:
    return f"{os.environ['KAGGLE_USERNAME']}/{SLUG}"


def exists() -> bool:
    out = _kaggle('datasets', 'list', '--mine', '--search', SLUG, '--csv')
    if any(ln.split(',')[0].strip().endswith('/' + SLUG) for ln in out.splitlines()):
        return True
    try:   # 作ったばかりのものは、しばらく一覧の検索に出ない。直接たずねる
        return 'ready' in _kaggle('datasets', 'status', _dataset()).lower()
    except RuntimeError:
        return False


def store(blob: bytes) -> None:
    """自分の非公開データセットに置く（あれば入れ替え。古い版は残さない）。"""
    d = tempfile.mkdtemp()
    try:
        with open(os.path.join(d, FILE), 'wb') as f:
            f.write(blob)
        with open(os.path.join(d, 'dataset-metadata.json'), 'w') as f:
            json.dump({'title': SLUG, 'id': _dataset(), 'licenses': [{'name': 'other'}]}, f)
        if exists():
            _kaggle('datasets', 'version', '-p', d, '-m', 'permit', '-q', '-d')
        else:
            _kaggle('datasets', 'create', '-p', d, '-q')   # --public を付けない = 非公開
    finally:
        shutil.rmtree(d, ignore_errors=True)


def fetch() -> dict:
    d = tempfile.mkdtemp()
    try:
        _kaggle('datasets', 'download', _dataset(), '-p', d, '--unzip', '-o', '-q')
        with open(os.path.join(d, FILE), 'rb') as f:
            return unseal(f.read(), os.environ['KAGGLE_API_TOKEN'])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def usage(info: dict) -> str:
    """許可が使えるかを確かめる。残りのコンピューティング ユニットなどを返す（読むだけ）。"""
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, 'adc.json')
        with open(os.open(p, os.O_WRONLY | os.O_CREAT, 0o600), 'w') as f:
            json.dump(info, f)
        r = subprocess.run([sys.executable, '-c', 'from colab_cli.cli import main; main()', '--auth=adc', '--config', os.path.join(d, 's.json'), 'usage'],
                           capture_output=True, text=True, timeout=120, env=dict(os.environ, GOOGLE_APPLICATION_CREDENTIALS=p))
        if r.returncode:
            raise RuntimeError((r.stderr or r.stdout)[-300:])
        return r.stdout.strip()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def login() -> None:
    """利用者の Colab のセルの中で動く。Google の画面で許可 → 出てきたコードを貼る → 暗号化して保存。"""
    from google.colab import userdata
    from IPython.display import HTML, display
    os.environ['KAGGLE_API_TOKEN'], os.environ['KAGGLE_USERNAME'] = userdata.get('KAGGLE_API_TOKEN'), userdata.get('KAGGLE_USERNAME')
    print('準備しています（1 分ほど）…', flush=True)
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', CLI, 'kaggle', 'cryptography'])   # Colab 標準の kaggle は古く、新しい形の鍵を読めない
    import importlib
    importlib.invalidate_caches()
    from importlib import resources
    from google_auth_oauthlib.flow import InstalledAppFlow
    cfg = json.loads(resources.files('colab_cli').joinpath('oauth_config.json').read_text())
    flow = InstalledAppFlow.from_client_config(cfg, SCOPES)
    flow.redirect_uri = 'https://sdk.cloud.google.com/applicationdefaultauthcode.html'   # 公式の道具と同じ、コードを表示するだけのページ
    url, _ = flow.authorization_url(prompt='consent', token_usage='remote', access_type='offline')
    display(HTML(f'<a href="{url}" target="_blank" style="display:inline-block;font-size:20px;padding:14px 18px;border:2px solid #1a73e8;border-radius:8px">'
                 '1. ここを押して、Google の画面で許可する</a><div style="font-size:16px;margin:10px 0">2. 表示されたコードをコピーして、下の枠に貼り、Enter を押す</div>'))
    code = input('コード: ').strip()
    flow.oauth2session.scope = None   # 許可された範囲をそのまま受け取る（公式の道具と同じ）
    got = flow.fetch_token(code=code)
    granted = got.get('scope') or []
    granted = granted.split() if isinstance(granted, str) else list(granted)
    if SCOPES[-1] not in granted or not got.get('refresh_token'):
        print('❌ Colab の許可が入っていません。Google の画面でチェックを入れて、もう一度このセルを実行してください')
        return
    c = cfg['installed']
    info = {'type': 'authorized_user', 'client_id': c['client_id'], 'client_secret': c['client_secret'], 'refresh_token': got['refresh_token']}
    store(seal(info, os.environ['KAGGLE_API_TOKEN']))   # 確認より先に保存する（確認でつまずいても、許可をやり直さなくてよい）
    print('✅ 終わりました。暗号化して、あなたの Kaggle の非公開の置き場に保存しました。このページは閉じてかまいません')
    try:
        print(usage(info).replace('Current balance', '残りのユニット').replace('Usage rate', 'いまの使用').replace('Active assignments', '動いている Colab').replace('compute units', ''))
    except Exception as e:   # noqa: BLE001 — 残りの表示は、おまけ
        print(f'ℹ️ 残りのユニットは読めませんでした（許可は保存できています）: {type(e).__name__}')


def revoke() -> None:
    info = fetch()
    urllib.request.urlopen(urllib.request.Request('https://oauth2.googleapis.com/revoke', urllib.parse.urlencode({'token': info['refresh_token']}).encode()), timeout=60).read()
    _kaggle('datasets', 'delete', _dataset(), '--yes')
    print('✅ Google の許可を取り消し、置いてあった許可も消しました')


def main(argv: list) -> int:
    if argv[:1] == ['restore']:
        if not exists():
            print('ℹ️ Google の許可はまだありません（notebooks/colab_permit.ipynb を利用者が動かすと入ります）')
            return 3
        info = fetch()
        for k in ('refresh_token', 'client_secret'):
            print(f'::add-mask::{info[k]}')
        with open(os.open(argv[1], os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
            json.dump(info, f)
        print('✅ 許可を取り出しました')
        return 0
    if argv[:1] == ['revoke']:
        revoke()
        return 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
