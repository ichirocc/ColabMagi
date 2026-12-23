"""Kaggle（Actions から起動）と Colab（手で起動）が同じ保管場所 magi-store を同時に書き換えないための札。

札は Kaggle の小さな非公開データセット <ユーザー>/magi-colab-lock の lock.json。Colab は開始時に札を立て、
動いている間は期限を延ばし続け、終了時に下ろす。Actions（kaggle-gpu.yml）は起動前に札を見て、立っていれば起動しない。
Colab が突然切れても、期限（90 分。動いている間は 10 分ごとに延長）を過ぎれば札は無効になる。

同じデータセットに、実行ログの写し colab_log.txt も 10 分ごとに置く（ファイル渡し）。Colab の画面を見られない側が
進み具合を定期的に読めるようにするため。進捗バーの途中経過は落として小さくしてある。
読む側は kaggle-status.yml の fetch_key（暗号化して取り出す）を使う。

  python runner/colab_lock.py check     # 0=空き / 6=Colab が使用中（または札が読めず安全側で止める）
  python runner/colab_lock.py show      # 札の状態を 1〜2 行で表示（ログ本文は出さない）
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import store  # noqa: E402

LOCK_SLUG = 'magi-colab-lock'
LOCK_FILE = 'lock.json'
LOG_FILE = 'colab_log.txt'
TTL_S = 90 * 60
STALE_S = 35 * 60
UPLOAD_TTL_S = 20 * 60     # データ取り込みの札（upload-*）の最長時間
UPLOAD_SETTLE_S = 45
BEAT_S = 10 * 60  # Colab は動いている間この間隔で期限を延ばし、ログの写しを置く
BUSY_RC = 6
LOG_MAX_BYTES = 1_500_000
LOG_HEAD_BYTES = 200_000
CLI_TIMEOUT_S = 240  # 札の読み書きで kaggle コマンドが固まっても、延長の繰り返しを止めない
BUSY_WAIT_S = 300  # Kaggle が混雑（429 など）で断る間、状態を読み直し続ける時間
BUSY_POLL_S = 30
BUSY_TRIES = 6
REASK_S = 10

_WRITE = threading.Lock()  # 定期の延長と終了時の書き込みが重ならないように
_BUSY = re.compile(r'\b(?:429|50[0234])\b|too many requests|timed? ?out|connection|秒で終わりません', re.I)
_BAR = re.compile(r'^(.*?)\s*\d{1,3}%\|[^|]*\|')  # tqdm の進捗バー（「見出し:  12%|█▏   | 3/25 [..]」）


class LockUnreadable(RuntimeError):
    """札のデータセットはあるのに中身を読めない（空きとは言えない）。"""


def _ds() -> str:
    return store._dataset().rsplit('/', 1)[0] + '/' + LOCK_SLUG


def _k(*args: str) -> str:
    return store._kaggle(*args, timeout=CLI_TIMEOUT_S)


def is_held(lock: dict | None, now: float | None = None) -> bool:
    """札が有効か（立っていて、期限内）。"""
    now = time.time() if now is None else now
    if not (bool(lock) and bool(lock.get('held')) and float(lock.get('until') or 0) > now):
        return False
    # 札は 10 分ごとに書き直される。3 回分（35 分）更新が無ければ Colab は切れたとみなし、期限を待たずに空きとする
    w = float(lock.get('written') or 0)
    return not (w and now - w > STALE_S)


def is_asr(lock: dict | None) -> bool:
    """音声スレッドの Colab の札か（holder が asr で始まる。2026-12-21 に共通の札を使う取り決め）。"""
    return bool(lock) and str(lock.get('holder') or '').startswith('asr')


def is_upload(lock: dict | None) -> bool:
    """データ取り込み（Actions の upload_drop）が短時間だけ立てる札か（holder が upload で始まる）。"""
    return bool(lock) and str(lock.get('holder') or '').startswith('upload')


def wait_free(max_s: float, poll_s: float = 30.0, sleep=time.sleep, reader=None) -> bool:
    """翻訳の Colab の札が下りるまで待つ（音声の札は保管場所を使わないので空きと同じ）。max_s 以内に空けば True。
    札を読めないときは使用中として待ち続ける。"""
    reader = reader or (lambda: read(strict=True))
    t_end = time.time() + max_s
    while True:
        try:
            lock = reader()
            if not is_held(lock) or is_asr(lock):
                return True
        except LockUnreadable:
            pass
        if time.time() >= t_end:
            return False
        sleep(poll_s)


def make(holder: str, stages: str, now: float | None = None, ttl_s: int = TTL_S, held: bool = True) -> dict:
    now = time.time() if now is None else now
    return {'held': held, 'holder': holder, 'stages': stages, 'since': int(now), 'until': int(now + ttl_s) if held else 0,
            'until_utc': time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime(now + ttl_s)) if held else ''}


def compact_log(text: str, max_bytes: int = LOG_MAX_BYTES) -> str:
    """ログを小さくする: 同じ進捗バーは最後の 1 行だけ残す。それでも大きければ先頭と末尾を残して中を省く。"""
    out, last = [], None
    for ln in text.replace('\r', '\n').split('\n'):
        m = _BAR.match(ln)
        if not m:
            if not ln.strip() and last is not None:
                continue  # バーの更新の間に挟まる空行
            out.append(ln)
            last = None
            continue
        key = m.group(1).strip()
        if last == key and out:
            out[-1] = ln
        else:
            out.append(ln)
        last = key
    b = '\n'.join(out).encode('utf-8')
    if len(b) > max_bytes:
        head = min(LOG_HEAD_BYTES, max_bytes // 4)
        cut = len(b) - max_bytes
        b = b[:head] + f'\n…（中略 {cut} バイト）…\n'.encode('utf-8') + b[head + cut:]
    return b.decode('utf-8', 'ignore')


def _is_busy(e: Exception) -> bool:
    """Kaggle の一時的な断り（混雑 429・5xx・通信切れ・時間切れ）か。データセットが無いのとは違うので、待ってやり直す。"""
    return bool(_BUSY.search(str(e)))


def _wait_ready(max_s: int = 120, busy_s: int = BUSY_WAIT_S) -> bool:
    """直前に書いた版の処理が終わるのを待つ。データセットが無いときは False。
    混雑で断られている間は busy_s まで待ってやり直し、それでも読めなければ LockUnreadable
    （False を返すと「札なし＝空き」と読まれ、Colab の使用中に保管場所を書き換えてしまう。2026-12-23 に 429 で発生）。"""
    t0, refused = time.time(), False
    while True:
        try:
            st = _k('datasets', 'status', _ds()).lower()
        except RuntimeError as e:
            if not _is_busy(e):
                if refused:
                    return False
                refused = True  # 在るのに 1 回だけ断られることがある（2026-12-23 の Colab）。もう一度聞いてから「無い」とする
                time.sleep(REASK_S)
                continue
            if time.time() - t0 > busy_s:
                raise LockUnreadable(f'Kaggle が混み合っています: {str(e)[:160]}') from None
            time.sleep(BUSY_POLL_S)
            continue
        if 'ready' in st or 'error' in st or not st.strip() or time.time() - t0 > max_s:
            return True
        time.sleep(10)


def _download(name: str, d: str) -> str | None:
    """札のデータセットからファイルを 1 つ取る。無ければ None。"""
    _k('datasets', 'download', _ds(), '-f', name, '-p', d, '-o', '-q')
    for z in [f for f in os.listdir(d) if f.endswith('.zip')]:
        with zipfile.ZipFile(os.path.join(d, z)) as zf:
            zf.extractall(d)
        os.remove(os.path.join(d, z))
    p = os.path.join(d, name)
    return p if os.path.isfile(p) else None


def read(strict: bool = False) -> dict | None:
    """いまの札。データセットがまだ無いときは None（札なし）。
    strict=True: データセットはあるのに札を読めないとき LockUnreadable（「空き」と決めつけない）。"""
    try:
        if not _wait_ready():  # 書かれた直後の版は処理中で読めないことがある → 少し待つ（データセットが無ければすぐ抜ける）
            return None
    except LockUnreadable:
        if strict:
            raise
        return None
    err = ''
    for i in range(3):
        d = tempfile.mkdtemp(prefix='magi_lock_')
        try:
            p = _download(LOCK_FILE, d)
            if p:
                return json.load(open(p, encoding='utf-8'))
            err = f'{LOCK_FILE} がありません'
        except (RuntimeError, ValueError, OSError) as e:
            err = f'{type(e).__name__}: {str(e)[:200]}'
        finally:
            shutil.rmtree(d, ignore_errors=True)
        if i < 2:
            time.sleep(10)
    if strict:
        raise LockUnreadable(err)
    return None


def write(lock: dict, log_path: str | None = None) -> bool:
    """札を書く（新しいバージョン。データセットが無ければ非公開で作る）。log_path があれば実行ログの写しも一緒に置く。
    失敗しても学習は止めない。"""
    with _WRITE:
        d = tempfile.mkdtemp(prefix='magi_lock_')
        try:
            lock = dict(lock, written=int(time.time()))
            if log_path and os.path.isfile(log_path):
                try:
                    raw = open(log_path, encoding='utf-8', errors='replace').read()
                    txt = compact_log(raw)
                    with open(os.path.join(d, LOG_FILE), 'w', encoding='utf-8') as f:
                        f.write(txt)
                    lock.update(log_lines=txt.count('\n') + 1, log_bytes=len(txt.encode('utf-8')),
                                log_updated=int(os.path.getmtime(log_path)))
                except OSError as e:
                    print(f'⚠️ ログの写しを省略: {e}')
            json.dump(lock, open(os.path.join(d, LOCK_FILE), 'w', encoding='utf-8'), ensure_ascii=False)
            json.dump({'title': LOCK_SLUG, 'id': _ds(), 'licenses': [{'name': 'other'}]},
                      open(os.path.join(d, 'dataset-metadata.json'), 'w', encoding='utf-8'))
            try:
                exists = _wait_ready()  # 直前の版が処理中だと新しい版を受け付けないことがある
            except LockUnreadable:
                exists = True  # 混雑で状態が読めないだけ。作り直さず、新しい版として書いてみる
            new_version = ('datasets', 'version', '-p', d, '-m', ('colab 使用中' if lock.get('held') else 'colab 終了'), '-q')
            try:
                if not exists:
                    raise RuntimeError('データセットがまだありません')
                for i in range(BUSY_TRIES):
                    try:
                        _k(*new_version)
                        return True
                    except RuntimeError as e:
                        if not _is_busy(e) or i == BUSY_TRIES - 1:
                            raise
                        time.sleep(BUSY_POLL_S)
            except RuntimeError as e1:
                if _is_busy(e1):
                    print(f'⚠️ Kaggle が混み合っていて、札を書けませんでした（学習は続けます）: {str(e1)[:200]}')
                    return False
                try:
                    try:
                        _k('datasets', 'create', '-p', d, '-q')
                    except RuntimeError as e2:
                        if 'already in use' not in str(e2):
                            raise
                        _k(*new_version)  # 作れないのは、もう在るから。新しい版として書く
                    return True
                except RuntimeError as e2:
                    print(f'⚠️ 札を書けませんでした（学習は続けます）: {str(e1)[:200]} / {str(e2)[:200]}')
                    return False
        finally:
            shutil.rmtree(d, ignore_errors=True)


def describe(lock: dict | None, now: float | None = None) -> str:
    """札の状態（ログ本文は含めない。公開の実行記録に出してよい項目だけ）。"""
    now = time.time() if now is None else now
    if not lock:
        return '札: なし（Colab は一度も使っていない、または読めない）'

    def _t(ts) -> str:
        return time.strftime('%m-%d %H:%MZ', time.gmtime(float(ts))) if ts else '-'
    head = '札: 使用中' if is_held(lock, now) else ('札: 期限切れ（Colab が途中で切れた可能性）' if lock.get('held') else '札: なし（終了済み）')
    s = (f"{head} / 依頼 {lock.get('stages') or '-'} / いま {lock.get('stage_now') or '-'} / 済み {','.join(lock.get('done') or []) or '-'}"
         f" / 期限 {lock.get('until_utc') or '-'} / 札の更新 {_t(lock.get('written') or lock.get('since'))}")
    if lock.get('log_bytes'):
        idle = int((float(lock.get('written') or now) - float(lock.get('log_updated') or 0)) / 60)
        s += f"\nログ: {lock.get('log_lines')} 行・{lock.get('log_bytes')} バイト / 最後の出力 {_t(lock.get('log_updated'))}（札の更新時点で {idle} 分前）"
    return s


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'check'
    if cmd == 'show':
        try:
            print(describe(read(strict=True)))
        except LockUnreadable as e:
            print(f'札: 読めません（{e}）')
        return 0
    if cmd == 'wait-free':
        # upload_drop 用: Colab が終わる（止められる）まで待ってから取り込む。引数 = 待つ上限（分）
        mins = float(sys.argv[2]) if len(sys.argv) > 2 else 300
        if not wait_free(mins * 60):
            print(f'⛔ {mins:.0f} 分待っても Colab の札が下りませんでした')
            return BUSY_RC
        print('✅ Colab は使っていません')
        return 0
    if cmd in ('take', 'drop'):
        # upload_drop 用: 取り込みの間だけ短い札を立てる（Colab の開始はこの札が下りるまで待つ）
        holder = sys.argv[2] if len(sys.argv) > 2 else 'upload'
        try:
            cur = read(strict=True)
        except LockUnreadable:
            cur = None
        if cmd == 'drop':
            if not cur or cur.get('holder') == holder:  # 自分の札だけを下ろす（音声の札を消さない）
                write(make(holder, 'upload', held=False))
            return 0
        if is_held(cur) and is_asr(cur):
            # 音声の Colab の札が立っている間は、翻訳の Colab は始まらない → 上書きせずにそのまま取り込める
            print(f"ℹ️ 音声の Colab の札があるので、そのまま取り込みます（{cur.get('holder')}・期限 {cur.get('until_utc')}）")
            return 0
        write(make(holder, 'upload', ttl_s=UPLOAD_TTL_S))
        time.sleep(UPLOAD_SETTLE_S)  # 同じ瞬間に Colab が始まっていないか、少し置いて読み直す
        try:
            cur = read(strict=True)
        except LockUnreadable:
            cur = None
        if not cur or cur.get('holder') != holder:
            print(f"⛔ 札を取れませんでした（いまの札: {(cur or {}).get('holder')}）")
            return BUSY_RC
        print(f'🔒 取り込みの札を立てました（{holder}・最長 {UPLOAD_TTL_S // 60} 分）')
        return 0
    if cmd != 'check':
        raise SystemExit('使い方: colab_lock.py check|show|wait-free [分]|take <名前>|drop <名前>')
    try:
        lock = read(strict=True)
    except LockUnreadable as e:
        print(f'⛔ Colab の札を読めません（{e}）。同時に書き換えないよう、安全側で起動しません。少し待ってやり直してください')
        return BUSY_RC
    if is_held(lock) and is_asr(lock):
        # 音声の Colab は magi-store も翻訳の Kaggle も使わない → Kaggle の翻訳・取り込みは止めない（止めるのは翻訳の Colab の開始だけ）
        print(f"ℹ️ 音声の Colab が動作中です（期限 {lock.get('until_utc')}）。保管場所は使っていないので続けます")
        return 0
    if is_held(lock):
        print(f"⛔ Colab が保管場所を使用中です（{lock.get('stages')}・期限 {lock.get('until_utc')}）")
        return BUSY_RC
    print('✅ Colab は使っていません')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
