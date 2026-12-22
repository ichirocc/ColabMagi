"""Colab の途中保存を個人の Google ドライブにも写す（2026-12-21 ユーザー選択「ドライブの写しも足す」）。

正本は Kaggle の保管場所（magi-store）のまま。ドライブは「より新しい途中経過」を速く・細かく残すための写し:
- 写すのは round_ckpt/（学習の途中保存）と tr_memo/（訳の控え）だけ。学習データや本番ファイルは写さない
- 2 つの置き場（round_ckpt.a と round_ckpt.b）に交互に、同じ名前のファイルへ上書きし、最後に MANIFEST.json（各ファイルの大きさと
  SHA-256）を書く。ドライブは裏で送信するので、切れた瞬間のファイルは欠けていることがある → 再開時は MANIFEST と照合し、合うものだけ使う。
  消す・名前を変えて入れ替えると、古い中身がごみ箱に 30 日残って空きを使い続けるので、しない（2026-12-22 音声の担当の指摘）
- 途中保存がどのラウンド・データ・設定のものかは、pipeline の _RoundCkpt の指紋が見分ける（合わなければ使われない）
- ドライブが使えない・失敗したときは何もしない（学習は止めない）
"""
import hashlib
import json
import os
import shutil
import time

ENV = 'MAGI_DRIVE_DIR'
CKPT, MEMO = 'round_ckpt', 'tr_memo'
MANIFEST = 'MANIFEST.json'
MIN_FREE_GB = 2.0
SLOTS = ('.a', '.b')
OLD = ('', '.old', '.new')   # 2026-12-22 までの入れ替え方式の置き場


def drive_dir() -> str:
    d = (os.environ.get(ENV) or '').strip()
    return d if d and os.path.isdir(os.path.dirname(d.rstrip('/')) or '/') else ''


def _sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _files(d: str) -> list:
    return sorted(fn for fn in os.listdir(d) if os.path.isfile(os.path.join(d, fn)) and fn != MANIFEST and not fn.endswith('.tmp'))


def _manifest(d: str) -> dict:
    try:
        with open(os.path.join(d, MANIFEST), encoding='utf-8') as f:
            man = json.load(f)
        return man if man.get('files') else {}
    except (OSError, ValueError, AttributeError):
        return {}


def _empty(d: str, keep=()) -> None:
    """使わない写しを空にする: 目録を先に無効にし、中身を 0 バイトで上書きする（消さないので、ごみ箱に残らない）。keep はこのあと上書きするもの。"""
    if os.path.isdir(d):
        with open(os.path.join(d, MANIFEST), 'w', encoding='utf-8') as f:
            f.write('{}')
        for fn in _files(d):
            if fn not in keep and os.path.getsize(os.path.join(d, fn)):
                open(os.path.join(d, fn), 'wb').close()


def _free_gb(d: str) -> float:
    try:
        return shutil.disk_usage(d).free / 1e9
    except OSError:
        return 1e9


def mirror(work: str, name: str, root: str = None) -> bool:
    """work/<name>/ を ドライブの <root>/<name>.a か .b の、古いほうへ上書きする。もう 1 つには 1 回前の写しが残る。"""
    root = root or drive_dir()
    src = os.path.join(work, name)
    if not root or not os.path.isdir(src):
        return False
    try:
        os.makedirs(root, exist_ok=True)
        if _free_gb(root) < MIN_FREE_GB:
            print(f'⚠️ [ドライブ] 空きが {MIN_FREE_GB:g}GB 未満なので写しを省略', flush=True)
            return False
        dst = min((os.path.join(root, name + s) for s in SLOTS), key=lambda d: _manifest(d).get('at', 0))
        os.makedirs(dst, exist_ok=True)
        _empty(dst, _files(src))
        man = {}
        for fn in _files(src):
            shutil.copyfile(os.path.join(src, fn), os.path.join(dst, fn))
            man[fn] = [os.path.getsize(os.path.join(src, fn)), _sha(os.path.join(src, fn))]
        with open(os.path.join(dst, MANIFEST), 'w', encoding='utf-8') as f:
            json.dump({'files': man, 'at': time.time()}, f)
        return True
    except Exception as e:  # noqa: BLE001  ドライブの不調で学習を止めない
        print(f'⚠️ [ドライブ] 写しを省略（処理は続けます）: {type(e).__name__}: {str(e)[:160]}', flush=True)
        return False


def _verified(d: str) -> list:
    """目録と中身が合う写しなら、そのファイル名。欠け・壊れがあれば []。"""
    files = _manifest(d).get('files') or {}
    try:
        for fn, (size, sha) in files.items():
            p = os.path.join(d, fn)
            if os.path.getsize(p) != size or _sha(p) != sha:
                return []
        return sorted(files)
    except Exception:  # noqa: BLE001
        return []


def _saved_at(d: str) -> str:
    try:
        with open(os.path.join(d, 'state.json'), encoding='utf-8') as f:
            return str(json.load(f).get('saved_at') or '')
    except Exception:  # noqa: BLE001
        return ''


def restore_ckpt(work: str, root: str = None) -> bool:
    """ドライブの途中保存が、保管場所から取り出したものより新しく、欠けていなければ、作業フォルダーへ入れる。"""
    root = root or drive_dir()
    if not root:
        return False
    try:
        dst = os.path.join(work, CKPT)
        w_at = _saved_at(dst)
        for cand in sorted((os.path.join(root, CKPT + s) for s in SLOTS + OLD), key=_saved_at, reverse=True):   # 新しい順。欠けていれば次
            d_at = _saved_at(cand)
            if not d_at or (w_at and d_at <= w_at):
                return False
            files = _verified(cand)
            if not files:
                continue
            shutil.rmtree(dst, ignore_errors=True)
            os.makedirs(dst)
            for fn in files:
                shutil.copyfile(os.path.join(cand, fn), os.path.join(dst, fn))
            print(f"⏯️ [ドライブ] ドライブの途中保存の方が新しいので、そちらから続けます（ドライブ {d_at} / 保管場所 {w_at or 'なし'}）", flush=True)
            return True
    except Exception as e:  # noqa: BLE001
        print(f'⚠️ [ドライブ] 途中保存を読めません（保管場所のものを使います）: {type(e).__name__}: {str(e)[:160]}', flush=True)
    return False


def restore_memo(work: str, root: str = None) -> int:
    """ドライブの訳の控えのうち、作業フォルダーに無い行を足す（鍵は重みと原文の指紋なので、混ぜても安全）。"""
    root = root or drive_dir()
    srcs = [os.path.join(root, MEMO + s, 'memo.jsonl') for s in SLOTS + OLD] if root else []
    srcs = [p for p in srcs if os.path.isfile(p) and os.path.getsize(p)]
    if not srcs:
        return 0
    try:
        dst = os.path.join(work, MEMO, 'memo.jsonl')
        have = set()
        if os.path.isfile(dst):
            with open(dst, encoding='utf-8') as f:
                for ln in f:
                    try:
                        have.add(json.loads(ln)[0])
                    except Exception:  # noqa: BLE001
                        continue
        add = []
        for src in srcs:
            with open(src, encoding='utf-8', errors='replace') as f:
                for ln in f:
                    try:
                        k, v = json.loads(ln)
                    except Exception:  # noqa: BLE001  書きかけの行
                        continue
                    if isinstance(k, str) and isinstance(v, str) and k not in have:
                        have.add(k)
                        add.append(json.dumps([k, v], ensure_ascii=False))
        if add:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, 'a', encoding='utf-8') as f:
                f.write('\n'.join(add) + '\n')
            print(f'⏯️ [ドライブ] ドライブにあった訳の控え {len(add)} 件を足しました', flush=True)
        return len(add)
    except Exception as e:  # noqa: BLE001
        print(f'⚠️ [ドライブ] 訳の控えを読めません: {type(e).__name__}: {str(e)[:160]}', flush=True)
        return 0


def clear(name: str, root: str = None) -> None:
    """ステージが最後まで終わった → ドライブの写しも空にする（古い途中経過を次に持ち越さない）。"""
    root = root or drive_dir()
    for suf in (SLOTS + OLD) if root else ():
        try:
            _empty(os.path.join(root, name + suf))
        except OSError as e:
            print(f'⚠️ [ドライブ] 古い写しを片付けられません: {str(e)[:160]}', flush=True)
