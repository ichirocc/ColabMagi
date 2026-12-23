"""（依頼する側で使う）Colab のログの写しや magi-store の報告ファイルを、暗号化したファイル渡しで受け取る。

  python tools/fetch_client.py --out /tmp/fetch/1                       # Colab の札とログの写しだけ（速い）
  python tools/fetch_client.py --out /tmp/fetch/2 --files "logs/ stat_eval distill_"   # magi-store からも取り出す

流れ: 鍵の組を手元で作る → 公開鍵だけを kaggle-status.yml（fetch_key）に渡して起動 → Actions が非公開の置き場から
ファイルを取り、その公開鍵で暗号化してブランチ log-drop-<鍵の指紋> に置く（数分で自動的に消える） → 手元で取得して復号。
秘密鍵は手元から出さない。公開リポジトリと Actions のログに本文は出ない。gh と git（origin = このリポジトリ）が使えること。
"""
from __future__ import annotations

import argparse
import base64
import io
import os
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fetch_drop import branch_for  # noqa: E402

REPO_DIR = os.path.dirname(HERE)


def _run(*cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(list(cmd), capture_output=True, text=True, cwd=REPO_DIR, check=check)


def main() -> int:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from drop_decrypt import decrypt
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--files', default='', help='magi-store から取り出すファイル名（スペース区切り・部分一致）。@list は一覧だけ')
    ap.add_argument('--repo', default='ichirocc/ColabMagi')
    ap.add_argument('--ref', default='claude/project-thread-uqmpqm')
    ap.add_argument('--wait-min', type=float, default=12.0)
    a = ap.parse_args()
    priv = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    pub_der = priv.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    priv_pem = priv.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    # DER の URL 用 base64（= なし）。PEM の base64 を入力にすると Actions の実行が始まらなかった（tools/fetch_drop.py の説明）
    key_b64 = base64.urlsafe_b64encode(pub_der).decode('ascii').rstrip('=')
    branch = branch_for(key_b64)
    r = _run('gh', 'api', '-X', 'POST', f'repos/{a.repo}/actions/workflows/kaggle-status.yml/dispatches', '-f', f'ref={a.ref}',
             '-f', f'inputs[fetch_key]={key_b64}', '-f', f'inputs[fetch_files]={a.files}', check=False)
    if r.returncode != 0:
        print(f'起動できませんでした: {r.stdout[-300:]} {r.stderr[-300:]}')
        return 1
    print(f'起動しました。ブランチ {branch} を待ちます', flush=True)
    t0, blob = time.time(), None
    while time.time() - t0 < a.wait_min * 60:
        time.sleep(15)
        if _run('git', 'fetch', '-q', '--depth', '1', 'origin', branch, check=False).returncode != 0:
            continue
        got = subprocess.run(['git', 'show', 'FETCH_HEAD:drop.bin'], capture_output=True, cwd=REPO_DIR)
        if got.returncode == 0 and got.stdout:
            blob = got.stdout
            break
    if blob is None:
        print(f'{a.wait_min:g} 分待っても届きませんでした（Actions の実行結果を確認してください）')
        return 2
    os.makedirs(a.out, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(decrypt(blob, priv_pem))) as t:
        for m in t.getmembers():
            if m.name.startswith('/') or '..' in m.name.split('/') or not (m.isfile() or m.isdir()):
                raise SystemExit(f'不正なパス: {m.name}')
        t.extractall(a.out, filter='data')
        names = sorted(m.name for m in t.getmembers() if m.isfile())
    print(f'受け取りました（{time.time() - t0:.0f} 秒）: {a.out}')
    for n in names:
        print(f'  {n}\t{os.path.getsize(os.path.join(a.out, n))} バイト')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
