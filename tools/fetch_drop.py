"""非公開の置き場（Colab のログの写し・magi-store の報告ファイル）を、依頼者の公開鍵で暗号化して取り出す。
kaggle-status.yml の fetch_key から使う（Actions の中で動く）。upload_drop の逆向き。

- 公開リポジトリと Actions のログに出るのは、暗号文と「ファイル名・サイズ」だけ。本文は出さない。
- 復号できるのは、対になる秘密鍵を持つ依頼者だけ（鍵の組は依頼のたびに作り、秘密鍵は依頼者の手元から出さない）。
- 暗号の形式は tools/drop_decrypt.py と同じ（RSA-OAEP で包んだ鍵 + AES-256-GCM）。

  FETCH_KEY   : 公開鍵（DER を URL 用 base64 にした 1 行・末尾の = なし）
                PEM をそのまま base64 にした値は使わない: その値を入力に入れると Actions の実行が「待機中」のまま
                始まらなかった（2026-12-21 に確認。原因は GitHub 側で不明）
  FETCH_FILES : magi-store から取り出すファイル名（スペース区切り・部分一致）。空なら Colab の札とログの写しだけ
  python tools/fetch_drop.py <出力する暗号文のパス>
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import shutil
import sys
import tarfile
import tempfile
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'runner'))
import colab_lock  # noqa: E402
import store  # noqa: E402

MAX_TOTAL = 62_000_000  # 暗号文はブランチに一時的に載せるので、大きくしすぎない（学習の実験の重み 1 つ = 59 MB が入る大きさ。GitHub の 1 ファイルの上限は 100 MB）
LISTING = '_listing.tsv'


def branch_for(key_b64: str) -> str:
    """受け渡し用ブランチの名前（公開鍵から決まるので、依頼者は実行 ID を知らなくても取りに行ける）。"""
    return 'log-drop-' + hashlib.sha256(key_b64.strip().encode('ascii')).hexdigest()[:16]


def key_to_pem(key_b64: str) -> bytes:
    """入力の公開鍵（DER の URL 用 base64）を PEM にする。公開鍵として読めなければ止める。"""
    from cryptography.hazmat.primitives import serialization
    k = key_b64.strip()
    try:
        der = base64.urlsafe_b64decode(k + '=' * (-len(k) % 4))
        pub = serialization.load_der_public_key(der)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f'FETCH_KEY を公開鍵として読めません（DER を URL 用 base64 にした値にしてください）: {type(e).__name__}') from None
    return pub.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)


def pick_members(members: list, patterns: list, max_total: int = MAX_TOTAL):
    """tar の中から、名前が patterns のどれかを含むファイルを選ぶ（新しい順に、合計が上限を超えない範囲で）。"""
    hit = [m for m in members if m.isfile() and any(p in m.name for p in patterns)]
    take, skipped, total = [], [], 0
    for m in sorted(hit, key=lambda m: -m.mtime):
        if total + m.size > max_total:
            skipped.append(m)
            continue
        take.append(m)
        total += m.size
    return take, skipped


def collect(patterns: list, tmp: str) -> list:
    """(tar の中での名前, 実ファイル) の一覧。"""
    items = []
    cdir = os.path.join(tmp, 'colab')
    os.makedirs(cdir, exist_ok=True)
    try:
        there = colab_lock._wait_ready()
    except colab_lock.LockUnreadable as e:
        print(f'ℹ️ {e}')
        there = True
    if there:
        for fn in (colab_lock.LOCK_FILE, colab_lock.LOG_FILE):
            try:
                p = colab_lock._download(fn, cdir)
            except RuntimeError as e:
                print(f'ℹ️ {fn} は取れませんでした: {str(e)[:120]}')
                continue
            if p:
                items.append((f'colab/{fn}', p))
    else:
        print('ℹ️ Colab の札のデータセットはまだありません')
    if patterns:
        side = os.path.join(tmp, 'st')
        os.makedirs(side, exist_ok=True)
        try:
            store.wait_ready(max_s=300)
        except RuntimeError as e:
            print(f'ℹ️ {e}（1 つ前の版を読むことがあります）')
        store._kaggle('datasets', 'download', store._dataset(), '-f', store.PACK, '-p', side, '-o', '-q')
        pack = os.path.join(side, store.PACK)
        if not os.path.isfile(pack):
            for z in [f for f in os.listdir(side) if f.endswith('.zip')]:
                with zipfile.ZipFile(os.path.join(side, z)) as zf:
                    zf.extractall(side)
                os.remove(os.path.join(side, z))
        out = os.path.join(tmp, 'store')
        os.makedirs(out, exist_ok=True)
        with tarfile.open(pack) as t:
            members = t.getmembers()
            with open(os.path.join(out, LISTING), 'w', encoding='utf-8') as f:  # 保管場所の全ファイルの一覧（名前・サイズ・更新時刻）
                for m in sorted(members, key=lambda m: m.name):
                    if m.isfile():
                        f.write(f"{m.name}\t{m.size}\t{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(m.mtime))}\n")
            items.append((f'store/{LISTING}', os.path.join(out, LISTING)))
            take, skipped = pick_members(members, [p for p in patterns if p != '@list'])
            for m in take:
                dst = os.path.join(out, m.name)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with t.extractfile(m) as src, open(dst, 'wb') as d:
                    shutil.copyfileobj(src, d)
                os.utime(dst, (m.mtime, m.mtime))
                items.append((f'store/{m.name}', dst))
            for m in skipped:
                print(f'ℹ️ 大きいので省きました: {m.name}（{m.size} バイト）')
        os.remove(pack)
    return items


def pack_items(items: list) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as t:
        for arc, p in items:
            t.add(p, arcname=arc)
    return buf.getvalue()


def main() -> int:
    from drop_decrypt import encrypt
    out = sys.argv[1]
    key_b64 = (os.environ.get('FETCH_KEY') or '').strip()
    pub = key_to_pem(key_b64)
    patterns = (os.environ.get('FETCH_FILES') or '').split()
    tmp = tempfile.mkdtemp(prefix='magi_fetch_')
    try:
        items = collect(patterns, tmp)
        data = pack_items(items)
        blob = encrypt(data, pub)
        with open(out, 'wb') as f:
            f.write(blob)
        print(f'📦 {len(items)} ファイル・暗号文 {len(blob)} バイト（本文は表示しません）')
        for arc, p in items:
            print(f'  {arc}\t{os.path.getsize(p)} バイト')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
