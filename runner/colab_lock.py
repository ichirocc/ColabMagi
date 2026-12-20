"""Kaggle（Actions から起動）と Colab（手で起動）が同じ保管場所 magi-store を同時に書き換えないための札。

札は Kaggle の小さな非公開データセット <ユーザー>/magi-colab-lock の lock.json。Colab は開始時に札を立て、
動いている間は期限を延ばし続け、終了時に下ろす。Actions（kaggle-gpu.yml）は起動前に札を見て、立っていれば起動しない。
Colab が突然切れても、期限（90 分。動いている間は 20 分ごとに延長）を過ぎれば札は無効になる。

  python runner/colab_lock.py check     # 0=空き / 6=Colab が使用中
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import store  # noqa: E402

LOCK_SLUG = 'magi-colab-lock'
LOCK_FILE = 'lock.json'
TTL_S = 90 * 60
BEAT_S = 20 * 60  # Colab は動いている間この間隔で期限を延ばす
BUSY_RC = 6


def _ds() -> str:
    return store._dataset().rsplit('/', 1)[0] + '/' + LOCK_SLUG


def is_held(lock: dict | None, now: float | None = None) -> bool:
    """札が有効か（立っていて、期限内）。"""
    now = time.time() if now is None else now
    return bool(lock) and bool(lock.get('held')) and float(lock.get('until') or 0) > now


def make(holder: str, stages: str, now: float | None = None, ttl_s: int = TTL_S, held: bool = True) -> dict:
    now = time.time() if now is None else now
    return {'held': held, 'holder': holder, 'stages': stages, 'since': int(now), 'until': int(now + ttl_s) if held else 0,
            'until_utc': time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime(now + ttl_s)) if held else ''}


def read() -> dict | None:
    """いまの札。データセットがまだ無い・読めないときは None（札なし）。"""
    for _ in range(6):  # 書かれた直後の版は処理中で読めないことがある → 少し待つ（データセットが無ければすぐ抜ける）
        try:
            st = store._kaggle('datasets', 'status', _ds()).lower()
        except RuntimeError:
            return None
        if 'ready' in st or 'error' in st:
            break
        time.sleep(10)
    d = tempfile.mkdtemp(prefix='magi_lock_')
    try:
        try:
            store._kaggle('datasets', 'download', _ds(), '-f', LOCK_FILE, '-p', d, '-o', '-q')
        except RuntimeError:
            return None
        for z in [f for f in os.listdir(d) if f.endswith('.zip')]:
            with zipfile.ZipFile(os.path.join(d, z)) as zf:
                zf.extractall(d)
        p = os.path.join(d, LOCK_FILE)
        if not os.path.isfile(p):
            return None
        try:
            return json.load(open(p, encoding='utf-8'))
        except ValueError:
            return None
    finally:
        shutil.rmtree(d, ignore_errors=True)


def write(lock: dict) -> bool:
    """札を書く（新しいバージョン。データセットが無ければ非公開で作る）。失敗しても学習は止めない。"""
    d = tempfile.mkdtemp(prefix='magi_lock_')
    try:
        json.dump(lock, open(os.path.join(d, LOCK_FILE), 'w', encoding='utf-8'), ensure_ascii=False)
        json.dump({'title': LOCK_SLUG, 'id': _ds(), 'licenses': [{'name': 'other'}]},
                  open(os.path.join(d, 'dataset-metadata.json'), 'w', encoding='utf-8'))
        try:
            store._kaggle('datasets', 'version', '-p', d, '-m', ('colab 使用中' if lock.get('held') else 'colab 終了'), '-q')
            return True
        except RuntimeError:
            try:
                store._kaggle('datasets', 'create', '-p', d, '-q')
                return True
            except RuntimeError as e:
                print(f'⚠️ 札を書けませんでした（学習は続けます）: {str(e)[:300]}')
                return False
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'check'
    if cmd != 'check':
        raise SystemExit('使い方: colab_lock.py check')
    lock = read()
    if is_held(lock):
        print(f"⛔ Colab が保管場所を使用中です（{lock.get('stages')}・期限 {lock.get('until_utc')}）")
        return BUSY_RC
    print('✅ Colab は使っていません')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
