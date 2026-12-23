"""暗号化して届けた Drive のファイルを Actions の中だけで復号する（kaggle-status.yml の upload_drop から使う）。
鍵の組はその実行の中で作り、秘密鍵はランナーの外に出さない（実行が終われば消える）。公開リポジトリに置くのは暗号文だけ。
形式: [2バイト: 包んだ鍵の長さ][RSA-OAEP(SHA-256) で包んだ 32 バイト鍵][12 バイト nonce][AES-256-GCM 暗号文(tar)]"""
import io
import sys
import tarfile

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def decrypt(blob: bytes, priv_pem: bytes) -> bytes:
    n = int.from_bytes(blob[:2], 'big')
    wrapped, nonce, ct = blob[2:2 + n], blob[2 + n:14 + n], blob[14 + n:]
    priv = serialization.load_pem_private_key(priv_pem, password=None)
    key = priv.decrypt(wrapped, padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))
    return AESGCM(key).decrypt(nonce, ct, b'magi-drop')


def encrypt(data: bytes, pub_pem: bytes) -> bytes:
    import os
    pub = serialization.load_pem_public_key(pub_pem)
    key, nonce = AESGCM.generate_key(256), os.urandom(12)
    wrapped = pub.encrypt(key, padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))
    return len(wrapped).to_bytes(2, 'big') + wrapped + nonce + AESGCM(key).encrypt(nonce, data, b'magi-drop')


if __name__ == '__main__':  # python tools/drop_decrypt.py <暗号文> <秘密鍵PEM> <展開先>
    blob, priv, dest = open(sys.argv[1], 'rb').read(), open(sys.argv[2], 'rb').read(), sys.argv[3]
    with tarfile.open(fileobj=io.BytesIO(decrypt(blob, priv))) as t:
        for m in t.getmembers():
            if m.name.startswith('/') or '..' in m.name.split('/') or not (m.isfile() or m.isdir()):
                raise SystemExit(f'不正なパス: {m.name}')
        t.extractall(dest, filter='fully_trusted')
    print('復号・展開OK:', sorted(m.name for m in tarfile.open(fileobj=io.BytesIO(decrypt(blob, priv))).getmembers() if m.isfile()))
