"""ご本人の Google ドライブの非公開ファイルを、Colab（▶ なしで動かすもの）へ渡す。

ドライブを読む許可は、ご本人のブラウザの Colab の中だけで使い、どこにも保存しない（Colab 標準の auth.authenticate_user）。
ファイルは Kaggle の鍵から作った鍵で暗号化し（AES-256-GCM）、ご本人の非公開データセット magi-private-drop に置く。
公開のリポジトリ・Actions・ログには、名前と大きさのほかは出さない。

  ブラウザの Colab:  private_drop.send('<ドライブのファイル ID>', '<置く名前>')   # notebooks/private_drop.ipynb
  ▶ なしの Colab:    python runner/private_drop.py get <置く名前> <書き出す先>
  消すとき:          python runner/private_drop.py delete
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

SLUG = 'magi-private-drop'
AAD = b'magi-private-drop'


def _key(token: str) -> bytes:
    return hashlib.sha256(b'magi-private-drop:' + token.encode()).digest()


def seal(data: bytes, token: str) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    nonce = os.urandom(12)
    return nonce + AESGCM(_key(token)).encrypt(nonce, data, AAD)


def unseal(blob: bytes, token: str) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    return AESGCM(_key(token)).decrypt(blob[:12], blob[12:], AAD)


def _name(name: str) -> str:
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,40}', name):
        raise SystemExit(f'置く名前 {name} は使えません（小文字・数字・-・_ で 41 字まで）')
    return name + '.bin'


def _kaggle(*a: str) -> str:
    r = subprocess.run(['kaggle', *a], capture_output=True, text=True, timeout=1800)
    if r.returncode:
        raise RuntimeError(f'kaggle {a[0]} {a[1]}: {(r.stdout + r.stderr)[-300:]}')
    return r.stdout


def _dataset() -> str:
    return f"{os.environ['KAGGLE_USERNAME']}/{SLUG}"


def _download(d: str) -> None:
    try:
        _kaggle('datasets', 'download', _dataset(), '-p', d, '--unzip', '-o', '-q')
    except RuntimeError as e:
        if not any(x in str(e).lower() for x in ('404', '403', 'not found', 'forbidden')):   # まだ無い置き場は 403 で返る
            raise


def put(name: str, data: bytes) -> None:
    """非公開データセットに 1 つ足す（同じ名前は入れ替え。ほかのファイルは残す）。"""
    d = tempfile.mkdtemp()
    try:
        _download(d)
        with open(os.path.join(d, _name(name)), 'wb') as f:
            f.write(seal(data, os.environ['KAGGLE_API_TOKEN']))
        with open(os.path.join(d, 'dataset-metadata.json'), 'w') as f:
            json.dump({'title': SLUG, 'id': _dataset(), 'licenses': [{'name': 'other'}]}, f)
        if len(os.listdir(d)) > 2:
            _kaggle('datasets', 'version', '-p', d, '-m', name, '-q', '-d')
        else:
            _kaggle('datasets', 'create', '-p', d, '-q')   # --public を付けない = 非公開
    finally:
        shutil.rmtree(d, ignore_errors=True)


def get(name: str, out: str) -> None:
    d = tempfile.mkdtemp()
    try:
        _kaggle('datasets', 'download', _dataset(), '-p', d, '--unzip', '-o', '-q')
        with open(os.path.join(d, _name(name)), 'rb') as f:
            data = unseal(f.read(), os.environ['KAGGLE_API_TOKEN'])
        with open(os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'wb') as f:
            f.write(data)
        print(f'✅ {name} を取り出しました（{len(data) / 2**20:.0f} MB, sha256 {hashlib.sha256(data).hexdigest()[:12]}）')
    finally:
        shutil.rmtree(d, ignore_errors=True)


def send(file_id: str, name: str) -> None:
    """ご本人のブラウザの Colab のセルで動く。ドライブから読み、暗号化して非公開データセットへ置く。"""
    from google.colab import auth, userdata
    os.environ['KAGGLE_API_TOKEN'], os.environ['KAGGLE_USERNAME'] = userdata.get('KAGGLE_API_TOKEN'), userdata.get('KAGGLE_USERNAME')
    _name(name)
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'kaggle', 'cryptography'])   # Colab 標準の kaggle は古く、新しい形の鍵を読めない
    auth.authenticate_user()   # 許可はこの Colab の中だけ。保存しない
    import io
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload
    drive = build('drive', 'v3')
    meta = drive.files().get(fileId=file_id, fields='name,size', supportsAllDrives=True).execute()
    print(f'読み込みます: {meta["name"]}（{int(meta.get("size", 0)) / 2**20:.0f} MB）', flush=True)
    buf = io.BytesIO()
    dl = MediaIoBaseDownload(buf, drive.files().get_media(fileId=file_id, supportsAllDrives=True), chunksize=64 * 2**20)
    done = False
    while not done:
        st, done = dl.next_chunk()
        print(f'  {int(st.progress() * 100)}%', flush=True)
    data = buf.getvalue()
    print('暗号化して Kaggle の非公開の置き場へ送ります（数分）…', flush=True)
    put(name, data)
    print(f'✅ 終わりました（{name}, sha256 {hashlib.sha256(data).hexdigest()[:12]}）。このページは閉じてかまいません')


def main(argv: list) -> int:
    if argv[:1] == ['get'] and len(argv) == 3:
        get(argv[1], argv[2])
        return 0
    if argv[:1] == ['delete']:
        _kaggle('datasets', 'delete', _dataset(), '--yes')
        print('✅ 置き場を消しました')
        return 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
