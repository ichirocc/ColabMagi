"""Colab の途中保存を個人の Google ドライブにも写す（2026-12-21 ユーザー選択「ドライブの写しも足す」）。

正本は Kaggle の保管場所（magi-store）のまま。ドライブは「より新しい途中経過」を速く・細かく残すための写し:
- 写すのは round_ckpt/（学習の途中保存）と tr_memo/（訳の控え）だけ。学習データや本番ファイルは写さない
- 写しは別名のフォルダーに書いてから入れ替え、最後に MANIFEST.json（各ファイルの大きさと SHA-256）を置く。
  ドライブは裏で送信するので、切れた瞬間のファイルは欠けていることがある → 再開時は MANIFEST と照合し、合うものだけ使う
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


def _free_gb(d: str) -> float:
    try:
        return shutil.disk_usage(d).free / 1e9
    except OSError:
        return 1e9


def mirror(work: str, name: str, root: str = None) -> bool:
    """work/<name>/ を ドライブの <root>/<name>/ へ写す。写し終えてから入れ替える。"""
    root = root or drive_dir()
    src = os.path.join(work, name)
    if not root or not os.path.isdir(src):
        return False
    try:
        os.makedirs(root, exist_ok=True)
        if _free_gb(root) < MIN_FREE_GB:
            print(f'⚠️ [ドライブ] 空きが {MIN_FREE_GB:g}GB 未満なので写しを省略', flush=True)
            return False
        new, dst, old = os.path.join(root, name + '.new'), os.path.join(root, name), os.path.join(root, name + '.old')
        shutil.rmtree(new, ignore_errors=True)
        os.makedirs(new)
        man = {}
        for fn in _files(src):
            shutil.copyfile(os.path.join(src, fn), os.path.join(new, fn))
            man[fn] = [os.path.getsize(os.path.join(src, fn)), _sha(os.path.join(src, fn))]
        with open(os.path.join(new, MANIFEST), 'w', encoding='utf-8') as f:
            json.dump({'files': man, 'at': int(time.time())}, f)
        shutil.rmtree(old, ignore_errors=True)
        if os.path.isdir(dst):
            os.rename(dst, old)
        os.rename(new, dst)
        shutil.rmtree(old, ignore_errors=True)
        return True
    except Exception as e:  # noqa: BLE001  ドライブの不調で学習を止めない
        print(f'⚠️ [ドライブ] 写しを省略（処理は続けます）: {type(e).__name__}: {str(e)[:160]}', flush=True)
        return False


def _verified(d: str):
    """MANIFEST と中身が合うフォルダーなら MANIFEST を返す。欠け・壊れがあれば None。"""
    try:
        with open(os.path.join(d, MANIFEST), encoding='utf-8') as f:
            man = json.load(f)
        for fn, (size, sha) in man['files'].items():
            p = os.path.join(d, fn)
            if not os.path.isfile(p) or os.path.getsize(p) != size or _sha(p) != sha:
                return None
        return man
    except Exception:  # noqa: BLE001
        return None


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
        for cand in (os.path.join(root, CKPT), os.path.join(root, CKPT + '.old')):  # 入れ替えの最中に切れたときは古い方
            if not os.path.isdir(cand) or _verified(cand) is None:
                continue
            dst = os.path.join(work, CKPT)
            d_at, w_at = _saved_at(cand), _saved_at(dst)
            if not d_at or (w_at and d_at <= w_at):
                return False
            shutil.rmtree(dst, ignore_errors=True)
            os.makedirs(dst)
            for fn in _files(cand):
                shutil.copyfile(os.path.join(cand, fn), os.path.join(dst, fn))
            print(f"⏯️ [ドライブ] ドライブの途中保存の方が新しいので、そちらから続けます（ドライブ {d_at} / 保管場所 {w_at or 'なし'}）", flush=True)
            return True
    except Exception as e:  # noqa: BLE001
        print(f'⚠️ [ドライブ] 途中保存を読めません（保管場所のものを使います）: {type(e).__name__}: {str(e)[:160]}', flush=True)
    return False


def restore_memo(work: str, root: str = None) -> int:
    """ドライブの訳の控えのうち、作業フォルダーに無い行を足す（鍵は重みと原文の指紋なので、混ぜても安全）。"""
    root = root or drive_dir()
    src = os.path.join(root, MEMO, 'memo.jsonl') if root else ''
    if not src or not os.path.isfile(src):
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
        with open(src, encoding='utf-8') as f:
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
    """ステージが最後まで終わった → ドライブの写しも消す（古い途中経過を次に持ち越さない）。"""
    root = root or drive_dir()
    if not root:
        return
    for suf in ('', '.new', '.old'):
        shutil.rmtree(os.path.join(root, name + suf), ignore_errors=True)
