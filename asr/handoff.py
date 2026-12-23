"""ファイルの受け渡し（暗号化）。このリポジトリは公開なので、ログ・認識結果・学習用の原稿は暗号化した塊としてだけ通す。

  Kaggle → Claude: Claude がその場で作った公開鍵を Actions に渡す → Actions がログ・認識結果をまとめて暗号化し、
                   ブランチ asr-drop に drop/<名前>.bin として置く → Claude が秘密鍵で開く（秘密鍵は Claude の手元だけ）
  Claude → Kaggle: Actions が実行ごとに鍵を作り、公開鍵を asr-drop に drop/<名前>.pub として置く → Claude が暗号化して
                   自分のブランチに asr/drop/<名前>.bin として置く → Actions が開いて保管場所（private データセット）へ入れる

方式: RSA-4096 OAEP(SHA-256) で使い捨ての AES-256-GCM 鍵を包む。塊 = MAGIC + 包んだ鍵の長さ(2バイト) + 包んだ鍵 + nonce(12) + 暗号文。

  python handoff.py keygen PRIV.pem PUB.pem
  python handoff.py pack   DIR  OUT.bin --pub PUB.pem | --pub-b64 文字列     （DIR を tar.gz にして暗号化）
  python handoff.py unpack IN.bin DIR  --priv PRIV.pem                        （開いて DIR に展開）
"""
from __future__ import annotations

import argparse
import base64
import io
import os
import sys
import tarfile

MAGIC = b'MAGIDROP1\n'


def keygen(priv_path: str, pub_path: str) -> None:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    key = rsa.generate_private_key(public_exponent=65537, key_size=4096)
    old = os.umask(0o077)
    try:
        with open(priv_path, 'wb') as f:
            f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                      serialization.NoEncryption()))
    finally:
        os.umask(old)
    with open(pub_path, 'wb') as f:
        f.write(key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo))


def _oaep():
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    return padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None)


def encrypt(pub_pem: bytes, data: bytes) -> bytes:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    pub = serialization.load_pem_public_key(pub_pem)
    key, nonce = AESGCM.generate_key(bit_length=256), os.urandom(12)
    wrapped = pub.encrypt(key, _oaep())
    return MAGIC + len(wrapped).to_bytes(2, 'big') + wrapped + nonce + AESGCM(key).encrypt(nonce, data, MAGIC)


def decrypt(priv_pem: bytes, blob: bytes) -> bytes:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    if not blob.startswith(MAGIC):
        raise ValueError('受け渡しの塊ではありません')
    priv = serialization.load_pem_private_key(priv_pem, password=None)
    p = len(MAGIC)
    n = int.from_bytes(blob[p:p + 2], 'big')
    wrapped, nonce, ct = blob[p + 2:p + 2 + n], blob[p + 2 + n:p + 14 + n], blob[p + 14 + n:]
    return AESGCM(priv.decrypt(wrapped, _oaep())).decrypt(nonce, ct, MAGIC)


def tar_dir(src: str) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as t:
        t.add(src, arcname='.')
    return buf.getvalue()


def untar_to(data: bytes, dst: str) -> list[str]:
    """安全に展開する（外へ出る名前・リンク・特殊ファイルは受け付けない）。展開したファイル名を返す。"""
    os.makedirs(dst, exist_ok=True)
    root = os.path.realpath(dst)
    names = []
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as t:
        for m in t:
            if not (m.isfile() or m.isdir()):
                raise ValueError(f'受け付けない種類: {m.name}')
            target = os.path.realpath(os.path.join(root, m.name))
            if target != root and not target.startswith(root + os.sep):
                raise ValueError(f'外へ出る名前: {m.name}')
            if m.isdir():
                os.makedirs(target, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, 'wb') as f:
                f.write(t.extractfile(m).read())
            names.append(os.path.relpath(target, root))
    return sorted(names)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    k = sub.add_parser('keygen'); k.add_argument('priv'); k.add_argument('pub')
    p = sub.add_parser('pack'); p.add_argument('src'); p.add_argument('out')
    p.add_argument('--pub', default=''); p.add_argument('--pub-b64', default='')
    u = sub.add_parser('unpack'); u.add_argument('src'); u.add_argument('dst'); u.add_argument('--priv', required=True)
    a = ap.parse_args()
    if a.cmd == 'keygen':
        keygen(a.priv, a.pub)
        print('公開鍵（base64・1 行）:', base64.b64encode(open(a.pub, 'rb').read()).decode())
    elif a.cmd == 'pack':
        pem = open(a.pub, 'rb').read() if a.pub else base64.b64decode(a.pub_b64)
        blob = encrypt(pem, tar_dir(a.src))
        with open(a.out, 'wb') as f:
            f.write(blob)
        print(f'暗号化しました: {a.out}（{len(blob)} バイト）')
    else:
        names = untar_to(decrypt(open(a.priv, 'rb').read(), open(a.src, 'rb').read()), a.dst)
        print(f'展開しました: {len(names)} ファイル → {a.dst}')
        for n in names[:200]:
            print(' ', n)


if __name__ == '__main__':
    sys.exit(main())
