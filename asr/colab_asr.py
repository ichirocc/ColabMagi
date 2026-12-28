"""ネパール語 ASR の学習を Colab の GPU で動かす（Kaggle と共立させる）。notebooks/asr_colab_run.ipynb から呼ぶ。

考え方:
  ・中身は Kaggle の GPU ノートブックと同じプログラム（kaggle_asr.GPU_ENTRY）をそのまま動かす。Kaggle の /kaggle/input と
    /kaggle/working にあたるフォルダを ROOT の下に作るので、学習・OOM 時のやり直し・合否判定・書き出しは同じ道を通る。
  ・保管場所は Kaggle の magi-asr-store のまま（正本は 1 つ。元モデルがネパール語のモデルなら magi-asr-store-indic。kaggle_asr.STORE_SLUG）。
    Colab は始めに取り込み、終わりに新しい版として戻す。
    戻すときは Kaggle 側と同じ検査（今の保管場所の続きとして作った結果だけを保存）を通す。
  ・Google ドライブ（マイドライブ/MagiASR）には途中経過を約 10 分ごとに写す。Colab は突然切れるので、次に同じセルを
    実行したとき、ドライブの途中経過が「今の保管場所の続き」なら、そこから再開する（切れても失うのは最大 15 分ぶん）。
  ・ドライブが無くても、同じ Colab の中に残っている途中経過（前の回が戻せないまま終わったもの）からは再開する。
  ・準備（保管場所と学習データの取り込み）と、保管場所へ戻す所は、失敗したら理由を記録して 3 回まで試す。理由は札に載るので、
    画面を見ていなくても、あとから分かる（asr-status.yml が表示する）。
  ・同時に動かさない: Kaggle の ASR ノートブックが動いていれば Colab は始めない。Colab が動いている間は札
    （非公開データセット magi-asr-colab-lock）を立て、Actions（asr-ne.yml）はそれを見て Kaggle を起動しない。
  ・別の Colab で音声がもう動いていれば始めない（ドライブの印 alive.json。動いている間は 1 分ごとに書き直す）。
  ・翻訳の Colab が終わったあと、同じ Colab で続けて始めることもできる（翻訳側の runner/colab_run.py が --after を付けて呼ぶ）。
  ・Kaggle の GPU 枠（週 30 時間・共有台帳）は使わない。

  python asr/colab_asr.py run --max-hours 3       # Colab で実行
  python asr/colab_asr.py run --max-hours 6 --after colab-1797920099   # 翻訳（その holder）が終わった同じ Colab で続けて実行
  python asr/colab_asr.py lock-check              # Actions 用: 0=空き / 6=Colab が使用中
  python asr/colab_asr.py lock-show               # 札と Colab のログの末尾を表示
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from asr import kaggle_asr as ka  # noqa: E402

LOCK_SLUG = 'magi-asr-colab-lock'
# 並べて動かすときの、1 本ごとの名前（asr/colab_runs/<名前>.json。asr-colab-slots.yml）。空なら、これまでどおり 1 本だけ動かす。
# 名前があるときは、保管場所は読むだけにし、学んだ重みは、その 1 本だけのデータセット TRY_SLUG に置く。同じ所を書き換えるものが無いので、札は立てず、見もしない
SLOT = os.environ.get('ASR_SLOT', '')
TRY_SLUG = f'magi-asr-try-{SLOT}'
TTL_S = 90 * 60      # 札の期限（動いている間は延ばし続ける）
STALE_S = 35 * 60    # これだけ更新が無ければ、Colab は切れたとみなす
BEAT_S = 10 * 60
FIRST_BEAT_S = 3 * 60  # 最初の記録は 3 分後に載せる（始まり方を早く確かめられるように）。そのあとは BEAT_S ごと
TICK_S = 60          # 裏の見回りの間隔（ドライブの印は毎回、札と写しは時間が来たら）
BEAT_END_S = 10 * 60 # 終わるとき、裏の見回りの最後の仕事（札を書く・ドライブへ写す）を待つ上限
MIRROR_S = 10 * 60   # ドライブへ途中経過を写す間隔（学習側の保存は約 5 分ごと）
BUSY_RC = 6
CLI_S = 180          # 札の読み書きで kaggle コマンドを待つ上限（固まると、裏の見回りが止まってドライブへも写せなくなる）
DRIVE_DIR = '/content/drive/MyDrive/MagiASR'
# Kaggle の /kaggle の代わり。本物の Colab の /kaggle/input は、Colab 自身が Kaggle のデータを見せるためのマウント（kagglehub が使う）で、
# 公開イメージには無い。そこに書こうとして、12-22 の最初の実行は 33 秒で止まった（理由は推定）→ 自分専用のフォルダを使う
ROOT = '/content/asr_io'
KIN, KOUT = f'{ROOT}/input', f'{ROOT}/working'
TAG = ka.STORE_SLUG[len('magi-asr-store'):]  # 保管場所ごとの目印（'' か '-indic'）。元モデルを替えても、手元とドライブの途中経過が混ざらないように
LEFT = f'/content/asr_left{TAG}'   # 前の回が保管場所へ戻せないまま終わったときの途中経過（この Colab が生きている間だけ残る）
KERNEL, OVERLAY = '/content/asr_k', '/content/overlay'                  # 学習の実行プログラム / 途中経過を重ねた保管場所
STORE_NOW, STORE_NEW = '/content/store_now', '/content/store_new'       # 戻すときの、今の保管場所 / 新しい版
HOME = os.environ.get('ASR_HOME', '/content')   # 1 台で 2 本を動かすとき（asr/colab_pair.py）は、1 本ごとに分ける
LOG = f'{HOME}/asr_colab.log'
SAVED = f'{HOME}/asr_saved'  # 結果を保管場所へ戻し終えて、この Colab に用がなくなった印。ノートブックはこれを見て GPU を返す
FETCHED = '.asr_fetched'  # 学習データが最後まで届いた印（.complete は、前の版を取る kagglehub が取り込みの途中で作るフォルダの名前）
LEG_H = 2.0          # ドライブに写せないときに、保管場所へ戻す間隔
REBUILD_MIN = 60     # 学習データの作り直しを待つ長さ（待つ間も GPU の枠は減る）
MARKS = ('PAUSED', 'DONE', 'OOM', 'NAN', 'PLATEAU', 'DIVERGED')  # 学習側が残す印（再開すると消える）
LEG_MIN_H = 1.2      # 残りがこれより短ければ、次の区切りは始めない（準備と、最後の判定のための時間が要る）
T0 = time.time()


def log(*a):
    line = ' '.join(str(x) for x in (time.strftime('%H:%M:%S'), *a))
    print(line, flush=True)
    try:  # 札に載せる記録にも残す（画面にしか出ないと、早く止まった理由があとから分からない）
        with open(LOG, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
    except OSError:
        pass


def reason(e: BaseException) -> str:
    """止まった理由を 1 行に（何が・どこで）。"""
    at = [f'{os.path.basename(x.filename)}:{x.lineno} {x.name}' for x in traceback.extract_tb(e.__traceback__)[-3:]]
    return f'{repr(e)[:300]} @ ' + ' < '.join(reversed(at))


def again(what: str, step, tries: int = 3, wait_s: float = 60):
    """step() を動かす。失敗したら理由を記録し、少し待ってやり直す（通信の途切れなどで、取った GPU を手放さないように）。"""
    for i in range(tries):
        try:
            return step()
        except (Exception, SystemExit) as e:  # ⏹（KeyboardInterrupt）は、やり直さずに外へ
            log(f'🛑 {what}で止まりました（{i + 1}/{tries} 回目）:', reason(e))
            if i + 1 == tries:
                raise
        time.sleep(wait_s)


def gpu_name() -> str:
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ''
    except OSError:
        return ''


# ------------------------------------------------------------------ 札（同時に動かさない）

def is_held(lock: dict | None, now: float | None = None) -> bool:
    now = time.time() if now is None else now
    if not (lock and lock.get('held') and float(lock.get('until') or 0) > now):
        return False
    w = float(lock.get('written') or 0)
    return not (w and now - w > STALE_S)


LAST_PUSH = f'/content/asr_last_push{TAG}.json'  # この Colab が最後に保管場所へ戻した世代
SHARED_SLUG = 'magi-colab-lock'  # 翻訳と共通の札（無料の Colab は GPU を同時に 1 つしか使えない → 翻訳と音声で順番に使う）
AFTER = ''           # 同じ Colab で先に終わった翻訳の holder。札を下ろした版が Kaggle で見えるまで時間がかかるので、立って見えても終わったものとする


def others(lock: dict | None) -> str:
    """共通の札をいま持っている、音声ではない相手（翻訳 colab-*・データの取り込み upload-*）。いなければ ''。"""
    h = str((lock or {}).get('holder') or '')
    return h if is_held(lock) and not h.startswith('asr') and h != AFTER else ''


# ---- 別の Colab で音声が動いていないか（同じ保管場所とドライブの途中経過を、2 つの Colab が同時に書かないように）

ME = '/content/asr_runtime_id'       # この Colab の番号。Colab が作り直されると変わる
ALIVE = f'{DRIVE_DIR}/alive.json'    # 動いている間、1 分ごとに書き直す印
ALIVE_S = 6 * 60     # ドライブの印がこれだけ更新されなければ、その Colab は切れている
BEAT_LOST_S = BEAT_S + 4 * 60        # ドライブを使えないときは、Kaggle の札（10 分ごと）で同じように見る


def runtime_id() -> str:
    if not os.path.exists(ME):
        open(ME, 'w').write(os.urandom(4).hex())
    return open(ME).read().strip()


def mark_alive() -> None:
    try:
        with open(ALIVE, 'w') as f:
            json.dump({'runtime': runtime_id(), 't': int(time.time())}, f)
    except OSError:
        pass  # ドライブが無い・容量切れ。学習には関係しない


def alive_mark() -> dict:
    try:
        d = json.load(open(ALIVE))
        return {'runtime': str(d['runtime']), 't': float(d['t'])}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def lock_mark() -> dict:
    try:
        lock, _ = read_lock()
    except (RuntimeError, ValueError, OSError):
        return {}
    return {'runtime': str(lock['runtime']), 't': float(lock.get('written') or 0)} if is_held(lock) and lock.get('runtime') else {}


def other_colab(poll_s: float = 20) -> bool:
    """別の Colab で音声が動いているか。印が新しいだけでは、切れた直後かもしれない → 書き直されるかを見て決める。"""
    dead = 0.0
    for mark, lost, poll in ((alive_mark, ALIVE_S, poll_s), (lock_mark, BEAT_LOST_S, 3 * poll_s)):
        first = mark()
        # ドライブの印が止まっていれば、その頃までの Kaggle の札も同じ Colab のもの → 待たない（切れたらすぐ再開できるように）
        if not first or first['runtime'] == runtime_id() or first['t'] < dead + 180:
            continue
        if time.time() - first['t'] < lost:
            log(f'⏳ 別の Colab で音声が動いていないか確かめています（最長 {lost // 60} 分）')
        while time.time() - first['t'] < lost:
            now = mark()
            if now.get('runtime') not in (None, runtime_id()) and now['t'] > first['t']:
                return True
            time.sleep(poll)
        dead = first['t']
    return False


def lock_exists(slug: str = LOCK_SLUG) -> bool:
    """札のデータセットがあるか。無いデータセットに status を聞くと Kaggle は 404 ではなく 403 を返すことがある
    （12-21 に Actions で確認）ので、自分のデータセットの一覧で確かめる。一覧を取れなければ例外。"""
    rc, out = ka._kaggle('datasets', 'list', '--mine', '--search', slug, '--csv', timeout=CLI_S)
    if rc != 0:
        raise RuntimeError(f'データセットの一覧を取れません: {out[-200:]}')
    return any(ln.split(',')[0].strip().endswith('/' + slug) for ln in out.splitlines())


def read_lock(slug: str = LOCK_SLUG) -> tuple[dict | None, str]:
    """(札, ログの末尾)。札のデータセットが無ければ (None, '')。あるのに読めなければ例外（空きとは言えない）。"""
    if SLOT:
        return None, ''
    ds = f'{ka._user()}/{slug}'
    if not lock_exists(slug):
        return None, ''
    d = tempfile.mkdtemp(prefix='asrlock_')
    rc, out = ka._kaggle('datasets', 'download', ds, '-p', d, '--unzip', '-o', '-q', timeout=CLI_S)
    if rc != 0 or not os.path.exists(f'{d}/lock.json'):
        raise RuntimeError(f'札を読めません: {out[-300:]}')
    lock = json.load(open(f'{d}/lock.json'))
    tail = open(f'{d}/colab_log.txt', encoding='utf-8', errors='replace').read() if os.path.exists(f'{d}/colab_log.txt') else ''
    shutil.rmtree(d, ignore_errors=True)
    return lock, tail


def key_lines(text: str, n: int = 200) -> str:
    """ログの要点（進み具合・警告・結果）。文字起こしの中身（正解文・認識文）は載せない。"""
    marks = ('VRAM', '📈', '🔎', '⭐', '⚠️', '🛑', '💥', '🧊', '⏸️', '⏯️', '✅', '↩️', '📦', '❌', '🔧', '🔁', '⏹️', '📐', '🧠', '▶️', '📥', '⏳', '🎯', 'RESULT',
             '学習プロセス', '固定', 'Traceback', 'Error', '学習データ', 'バッチ:', '保管場所', 'ドライブ', '出発点', '層ごと')
    text = re.sub(r'(https?://[^\s?\'"]+)\?[^\s\'"]+', r'\1?…', text)  # 期限付きの URL は鍵と同じ。公開の記録（asr-status.yml）に出さない
    out = [ln[:400] for ln in text.replace('\r', '\n').split('\n')
           if any(m in ln for m in marks) and 'wer:3' not in ln and 'nemo_logging' not in ln]
    return '\n'.join(out[-n:])


_W = threading.Lock()


def write_lock(held: bool, note: str = '', log_path: str = '', slug: str = LOCK_SLUG) -> bool:
    """札を書く。共通の札をほかの持ち主（翻訳・データの取り込み）が立てている間は書き換えず、False を返す。"""
    if SLOT:
        return True
    with _W:
        d = tempfile.mkdtemp(prefix='asrlockw_')
        now = time.time()
        # 項目は翻訳側の札（runner/colab_lock.py）と同じ名前にそろえる（共通の札を互いに読めるように）
        lock = {'held': held, 'holder': 'asr-colab', 'stages': 'asr', 'note': note, 'written': int(now), 'since': int(T0), 'runtime': runtime_id(),
                'until': int(now + TTL_S) if held else 0,
                'until_utc': time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime(now + TTL_S)) if held else '',
                'written_utc': time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime(now))}
        json.dump(lock, open(f'{d}/lock.json', 'w'))
        txt = ''
        if log_path and os.path.exists(log_path):
            with open(log_path, 'rb') as f:
                f.seek(max(0, os.path.getsize(log_path) - 2_000_000))
                txt = key_lines(f.read().decode('utf-8', 'replace'))
        ds = f'{ka._user()}/{slug}'
        try:
            exists = lock_exists(slug)
        except RuntimeError as e:
            shutil.rmtree(d, ignore_errors=True)
            log('⚠️ 札を書けませんでした:', repr(e)[:200])
            return False
        if slug == LOCK_SLUG:
            open(f'{d}/colab_log.txt', 'w', encoding='utf-8').write(txt)
        elif exists:
            # 共通の札には翻訳側のログの写しが一緒に置いてある。新しい版に入れないと消えるので、そのまま引き継ぐ
            k = tempfile.mkdtemp(prefix='asrlockk_')
            rc, out = ka._kaggle('datasets', 'download', ds, '-p', k, '--unzip', '-o', '-q', timeout=CLI_S)
            if rc != 0:  # 読めないだけで、だれも使っていないとは言えない（Kaggle が混み合っているときなど）
                shutil.rmtree(k, ignore_errors=True)
                shutil.rmtree(d, ignore_errors=True)
                log('⚠️ 共通の札を読めないので、書き換えません:', out[-200:])
                return False
            try:
                who = others(json.load(open(f'{k}/lock.json')))
            except (OSError, ValueError):
                who = ''
            if who:
                shutil.rmtree(k, ignore_errors=True)
                shutil.rmtree(d, ignore_errors=True)
                log(f'ℹ️ 共通の札は {who} が使っているので書き換えません')
                return False
            for f in os.listdir(k):
                if f not in ('lock.json', 'dataset-metadata.json') and os.path.isfile(os.path.join(k, f)):
                    shutil.copyfile(os.path.join(k, f), os.path.join(d, f))
            shutil.rmtree(k, ignore_errors=True)
        json.dump({'title': slug, 'id': ds, 'licenses': [{'name': 'other'}]}, open(f'{d}/dataset-metadata.json', 'w'))
        if not exists:
            rc, out = ka._kaggle('datasets', 'create', '-p', d, '-q', timeout=CLI_S)
        else:
            rc, out = ka._kaggle('datasets', 'version', '-p', d, '-m', 'lock', '-q', '-d', timeout=CLI_S)
        shutil.rmtree(d, ignore_errors=True)
        if rc != 0:
            log('⚠️ 札を書けませんでした:', out[-200:])
        return rc == 0


def wait_rebuild(slug: str, what: str) -> None:
    """学習データを作り直している途中なら、終わるまで待つ（最長 REBUILD_MIN 分。それを過ぎたら、揃っている前の版で始める）。"""
    for i in range(REBUILD_MIN // 2 + 1):
        rc, out = ka._kaggle('kernels', 'status', f'{ka._user()}/{slug}')
        if rc != 0 or not any(w in out.lower() for w in ('running', 'queued')):
            return
        if i == REBUILD_MIN // 2:
            break
        if not i:
            log(f'⏳ {what}は作り直しの途中です。終わるまで待ちます（最長 {REBUILD_MIN} 分。それを過ぎたら前の版で始めます）')
        time.sleep(120)
    log(f'⏳ {what}の作り直しが終わらないので、揃っている前の版で始めます')


def kaggle_asr_running() -> bool | None:
    """Kaggle の ASR の GPU ノートブックが動いているか。確かめられなければ None。"""
    rc, out = ka._kaggle('kernels', 'status', f'{ka._user()}/{ka.GPU_SLUG}')
    if rc == 404:
        return False
    if rc != 0:
        return None
    return any(w in out.lower() for w in ('running', 'queued'))


# ------------------------------------------------------------------ ドライブ（途中経過の写し）

# ドライブでは、同じ名前のファイルに上書きする。消す・入れ替えると古い中身がゴミ箱に残り、空きを使い続ける（1 回 2.5〜5GB を 10 分ごとに）。
# 上書きなら、新しい中身が送り終わるまでドライブ側には前の中身が残る。再開用の重み last.ckpt だけは、書いている途中で切れても
# もう 1 つが残るよう、2 つの置き場（last.ckpt と last.ckpt.b）に交互に書く。

def whole(path: str) -> bool:
    """重みが最後まで書けているか（書きかけには、末尾の目次が無い）。"""
    import zipfile
    return os.path.exists(path) and zipfile.is_zipfile(path)


def newest(path: str) -> str:
    """2 つの置き場のうち、最後まで書けている新しいほう。無ければ ''。"""
    ok = [p for p in (path, path + '.b') if whole(p)]
    return max(ok, key=os.path.getmtime) if ok else ''


def empty(folder: str) -> None:
    """使わない途中経過を片付ける: 大きいファイルは中身だけを空にする（空きが戻り、読んでも使われない）。小さいファイルは消す。"""
    for root, _, files in os.walk(folder):
        for f in files:
            p = os.path.join(root, f)
            try:
                if f.endswith(('.ckpt', '.ckpt.b')) or os.path.getsize(p) > 1e6:
                    open(p, 'wb').close()
                else:
                    os.remove(p)
            except OSError as e:
                log(f'⚠️ ドライブの古い途中経過を片付けられません（{f}）:', repr(e)[:150])


def has_work(store: str) -> bool:
    """どれかの段（state = 土台 / state_s3a・state_s3b = 仕上げ）に、続きから使える重みか、済んだ仕上げの段があるか。"""
    return any(newest(os.path.join(d, 'last.ckpt')) for d in glob.glob(os.path.join(store, 'state*'))) or bool(
        glob.glob(os.path.join(store, 'state_s3*', 'GATED')))


def lineage_ok(drive_store: str, cur: dict | None) -> bool:
    """ドライブの途中経過が「今の保管場所の続き」か（LINEAGE.json = その途中経過が出発点にした保管場所の世代と進み具合）。"""
    p = os.path.join(drive_store, 'LINEAGE.json')
    if not os.path.exists(p) or not has_work(drive_store):
        return False
    try:
        lin = json.load(open(p))
    except ValueError:
        return False
    if cur is None:
        return int(lin.get('gen', 0)) == 0 and not ka._prog_key(lin.get('progress'))
    return int(lin.get('gen', -1)) == int(cur['gen']) and ka._prog_key(lin.get('progress')) == ka._prog_key(cur['progress'])


# 写しに要るドライブの大きさ（今ある写しを含む）: (last の置き場 1 つ, 2 つ)。1 つぶんにも足りなければ写さず、LEG_H ごとに保管場所へ戻す。
#   日本語のモデルから: 上 12 層で last 約 2.5GB ＋ best 約 1.3GB、全 24 層ではその約 2 倍。夜の間に 24 層へ切り替わることがあるので、24 層で決める
#   もとからネパール語のモデル（119.6M・全 17 層）: last 約 1.9GB（重み・更新の記録 2 つ・平均）＋ best と採用モデル 約 0.5GB ずつ ＋ スマホ用
# 写すたびにも空きを確かめる（使い切るとメールや写真にも響く）
DRIVE_ONE_GB, DRIVE_TWO_GB = (4.5, 6.5) if ka.NATIVE else (8, 13)
DRIVE_KEEP_GB = 1.5  # 写した後もこれだけは残す
LOCAL_KEEP_GB = 20   # ドライブへ送るものは Colab のディスクにも一度たまる。学習の保存に要る分を残す


_M = threading.Lock()


def mirror_to_drive(store_out: str, drive_store: str, seen: dict, two: bool = True) -> int:
    """保管場所の中身（state/ adopted/ など）のうち、前回から変わったファイルだけをドライブへ写す。写した数を返す。
    two: 再開用の重みを 2 つの置き場に交互に書く（ドライブに余裕があるとき）。
    学習側は別名で書いてから入れ替えるので、ここで開いた重みは必ず書き終わったもの。
    裏の見回りと、区切りの終わりの写しが重なったら、先のものが終わるのを待つ（同じファイルに 2 つの写しが同時に書かないように）。"""
    with _M:
        return _mirror(store_out, drive_store, seen, two)


def _mirror(store_out: str, drive_store: str, seen: dict, two: bool) -> int:
    n = 0
    names = []
    # 要らなくなったものを先に空にする: 層を増やす前の出発点。学習側に続きの保存ができて消えたときだけ
    if os.path.exists(os.path.join(store_out, 'state', 'last.ckpt')) and os.path.isdir(os.path.join(drive_store, 'state')):
        for f in os.listdir(os.path.join(drive_store, 'state')):
            old = os.path.join(drive_store, 'state', f)
            if f.startswith('layers') and f.endswith('_last.ckpt') and not os.path.exists(os.path.join(store_out, 'state', f)) and os.path.getsize(old):
                open(old, 'wb').close()
                seen.pop(f'state/{f}', None)
    for root, _, files in os.walk(store_out):
        for f in files:
            if f.endswith(('.tmp', '.part')):
                continue
            names.append(os.path.relpath(os.path.join(root, f), store_out))
    # 小さいファイル（進み具合の記録）を後に写す: 記録が指す重みは必ず先に写し終わっている。重みを写せなかったフォルダの記録は写さない
    # （採用モデルを写せなかったときは、どの記録も写さない。「この段は済んだ」だけが残ると、その段の成果が消える）
    behind = set()
    for rel in sorted(names, key=lambda r: (not r.endswith('.ckpt'), r)):
        src, dst = os.path.join(store_out, rel), os.path.join(drive_store, rel)
        folder = os.path.dirname(rel)
        if (folder in behind or 'adopted' in behind) and not rel.endswith('.ckpt'):
            continue
        try:
            sig = (os.path.getsize(src), int(os.path.getmtime(src)))
        except OSError:
            continue
        if seen.get(rel) == sig:
            continue
        if rel.endswith('.ckpt') and not whole(src):  # 保管場所の塊を開いている途中
            behind.add(folder)
            continue
        try:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if sig[0] > 50e6:
                free = shutil.disk_usage(drive_store).free - DRIVE_KEEP_GB * 1e9
                size = lambda p: os.path.getsize(p) if os.path.exists(p) else 0  # noqa: E731
                if two and os.path.basename(rel) == 'last.ckpt' and newest(dst) == dst:
                    dst += '.b'
                if free < sig[0] - size(dst):
                    log(f'⚠️ ドライブの空きが足りないので写しません（{rel} {sig[0] / 1e9:.1f}GB・空き {free / 1e9 + DRIVE_KEEP_GB:.1f}GB）')
                    behind.add(folder)
                    continue
                if shutil.disk_usage(store_out).free < sig[0] + LOCAL_KEEP_GB * 1e9:
                    log(f'⚠️ Colab のディスクの空きが少ないので写しません（{rel}）')
                    behind.add(folder)
                    continue
            shutil.copyfile(src, dst)
            seen[rel] = sig
            n += 1
        except OSError as e:
            behind.add(folder)
            log(f'⚠️ ドライブへ写せませんでした（{rel}）:', repr(e)[:150])
    # 一時停止・完了の印は消えることがある（再開時）→ 消えたものはドライブからも消す
    for mark in MARKS:
        d = os.path.join(drive_store, 'state', mark)
        if os.path.exists(d) and not os.path.exists(os.path.join(store_out, 'state', mark)):
            os.remove(d)
            seen.pop(f'state/{mark}', None)
    return n


# ------------------------------------------------------------------ 実行

def check_recordings() -> subprocess.Popen | None:
    """ドライブの録音で日本語のモデルの誤りを調べる（asr/ja_rec.py）。CPU だけ・優先度は最低で裏で動き、失敗しても学習には関係しない。
    始めたら、そのプロセスを返す（終わる前に GPU を返さないように）。"""
    out, env = f'{DRIVE_DIR}/ja_rec.txt', '/content/ja_rec_env'
    if not os.path.isdir('/content/drive/MyDrive'):
        return None
    if os.path.exists(out) and 'アプリの判定' in open(out, encoding='utf-8').readline():    # 前の版の結果には、この列だけを足す
        return None
    # 学習の環境（NeMo など）と混ざらないよう、別の置き場に入れる
    cmd = (f'{sys.executable} -m pip install -q --target {env} faster-whisper onnxruntime sherpa-onnx kaldi-native-fbank soundfile scipy onnx && '
           f'PYTHONPATH={env}:{os.path.dirname(HERE)} {sys.executable} -m asr.ja_rec --src /content/drive/MyDrive --out {out} --work /content/ja_rec')
    p = subprocess.Popen(['nice', '-n', '19', 'bash', '-c', cmd], stdout=open('/content/ja_rec.log', 'wb'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    log('🎧 ドライブの録音で日本語の聞き取りの誤りを調べます（裏で。結果はドライブの MagiASR/ja_rec.txt だけに書きます）')
    return p


def send(folder: str, slug: str, note: str) -> None:
    """folder の中身を、非公開のデータセット slug の新しい版として置く（無ければ作る。何も付けなければ非公開）。"""
    json.dump({'title': slug, 'id': f'{ka._user()}/{slug}', 'licenses': [{'name': 'other'}]}, open(f'{folder}/dataset-metadata.json', 'w'))
    how = ('version', '-p', folder, '-m', note) if lock_exists(slug) else ('create', '-p', folder)
    rc, out = ka._kaggle('datasets', *how, '-q', timeout=1800)
    if rc:
        raise RuntimeError(f'{slug} へ送れません: {out[-300:]}')


def save_try(store_out: str) -> bool:
    """並べて動かした 1 本の結果（学んだ重みと、その判定）を、その 1 本だけの置き場へ。判定まで終わっていなければ False。"""
    (name, _), = ka.S3_ARGS
    done = f'{store_out}/state_{name}/GATED'
    if not os.path.exists(done):
        log(f'🛑 {name} の判定が終わっていないので、置き場へは送りません（途中経過はこの Colab に残っています）')
        return False
    ck = f'{store_out}/adopted/model_trained_{name}.ckpt'
    if json.load(open(done))['adopt']:
        ck = f'{store_out}/adopted/model.ckpt'
    d = f'{ROOT}/try'
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    os.link(ck, f'{d}/best.ckpt')
    shutil.copyfile(f'{store_out}/eval_{name}.json', f'{d}/eval.json')
    json.dump({'slot': SLOT, 'stage': name, 'decision': json.load(open(done))}, open(f'{d}/result.json', 'w'), ensure_ascii=False)
    send(d, TRY_SLUG, name)
    shutil.rmtree(d)
    log(f'✅ 保管場所へ戻しました: {TRY_SLUG}（{name}）')
    return True


def run(max_hours: float, sha: str, use_drive: bool = True, after: str = '') -> int:
    global AFTER
    AFTER = after
    t0 = time.time()
    if os.path.exists(SAVED):
        os.remove(SAVED)
    ka._user()  # Kaggle の設定が無ければ、ここで止まる
    gpu = gpu_name()
    log(f'▶️ 音声の学習 {sha[:7]} / GPU: {gpu or "なし"} / ディスクの空き {shutil.disk_usage("/").free / 1e9:.0f}GB')
    if not gpu:
        log('🛑 GPU がないので始めません（ランタイムのタイプを L4 か A100 に変えてから実行してください）')
        return 1
    # 1) 同時に動かさない
    def ask():
        r = False if SLOT else kaggle_asr_running()
        if r is None:
            raise RuntimeError('Kaggle 側の状態を確かめられません')
        return r, read_lock(SHARED_SLUG)[0]
    try:
        r, sh_lock = again('始める前の確認', ask)
    except Exception as e:  # noqa: BLE001
        log('🛑 Kaggle 側の状態か共通の札を確かめられないので始めません（少し待ってもう一度実行してください）:', repr(e)[:200])
        return 1
    if r:
        log('🛑 Kaggle で ASR の学習が動いています。同じ保管場所を同時に書き換えないよう、Colab では始めません')
        return BUSY_RC
    # 翻訳の Colab が動いていれば始めない（無料の Colab は GPU を同時に 1 つまで。共通の札で順番に使う）
    if others(sh_lock) and not others(sh_lock).startswith('upload'):  # データの取り込み（数分）は GPU を使わないので待たない
        log(f"🛑 翻訳の Colab が使用中です（{sh_lock.get('holder')}・期限 {sh_lock.get('until_utc')}）。終わってから実行してください")
        return BUSY_RC
    if other_colab():
        log('🛑 別の Colab で音声の学習がもう動いています。二重には始めません（このノートブックは閉じてかまいません）')
        return BUSY_RC
    mark_alive()
    for i in range(4):  # 直前の版が処理中だと書けない → 少し待ってやり直す
        if write_lock(True, 'start', ''):
            break
        if i == 3:
            log('🛑 札を立てられないので始めません')
            return 1
        time.sleep(TICK_S / 2)
    shared = write_lock(True, 'start', '', slug=SHARED_SLUG)
    stop = threading.Event()
    drive_store = os.path.join(DRIVE_DIR, 'store' + TAG) if use_drive and os.path.isdir('/content/drive/MyDrive') else ''
    store_out = f'{KOUT}/store'
    seen: dict = {}
    state = {'entry_started': False, 'two': True, 'moved': False}

    def beat():
        last_m, late, ok = time.time(), 0, shared
        while not stop.wait(TICK_S):
            now = time.time()
            mark_alive()
            due = now - beat.last >= BEAT_S
            if due:
                beat.last = now
                write_lock(True, 'running', LOG)
            late = 0 if ok else late + 1
            if stop.is_set():  # 札を書いているあいだに終わりが来た。このあとに「使用中」と書くと、終わったあとも翻訳が始められない
                return
            if due or (not ok and late <= 20):  # 書けなかった（直前の版の処理中・データの取り込み中）ときは 1 分ごとにやり直す
                ok = write_lock(True, 'running', '', slug=SHARED_SLUG)  # 共通の札にはログを載せない
            if drive_store and state['entry_started'] and now - last_m >= MIRROR_S:
                last_m = now
                n = mirror_to_drive(store_out, drive_store, seen, state['two'])
                if n:
                    log(f'💾 ドライブへ途中経過を写しました（{n} ファイル）')
    beat.last = time.time() - BEAT_S + FIRST_BEAT_S
    th = threading.Thread(target=beat, daemon=True)
    th.start()
    rec = None
    if use_drive:
        try:
            rec = check_recordings()
        except Exception as e:  # noqa: BLE001
            log('録音の調べは始められませんでした（学習は続けます）:', repr(e)[:200])

    def fetch(dst: str, min_gen: int | None) -> str:
        """今の保管場所の塊。無ければ ''（もとからネパール語のモデルの、最初の 1 回だけ。無いことは、自分のデータセットの一覧で確かめる。
        作った直後は一覧に出てこないことがあるので、自分が戻した世代が分かっているとき（min_gen ≧ 1）は、一覧を見ずに取りに行く）。"""
        if ka.NATIVE and not min_gen and not lock_exists(ka.STORE_SLUG):
            return ''
        return ka.fetch_store(dst, min_gen=min_gen)

    def prepare() -> tuple[dict, dict]:
        """保管場所と学習データを取り込む。(今の保管場所の様子, 学習プログラムに渡す塊の様子) を返す。失敗しても、もう一度呼べば続きから進む。"""
        nonlocal drive_store
        # 前の回が保管場所へ戻せないまま終わっていたら、その途中経過を取っておく（下で、今の保管場所の続きかを確かめてから使う）
        if os.path.exists(f'{KOUT}/LINEAGE.json') and has_work(store_out):
            shutil.rmtree(LEFT, ignore_errors=True)
            shutil.move(store_out, LEFT)
            shutil.copyfile(f'{KOUT}/LINEAGE.json', f'{LEFT}/LINEAGE.json')
        # 2) 保管場所（正本は Kaggle）を取り込む
        for d in glob.glob(f'{KIN}/magi-asr-store*'):  # 学習データ（約 10GB）は同じ Colab の中では取り直さない
            shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(KOUT, ignore_errors=True)
        os.makedirs(f'{KIN}/{ka.STORE_SLUG}', exist_ok=True)
        os.makedirs(KOUT, exist_ok=True)
        # 自分（この Colab・ドライブ）が最後に戻した世代より古い版が届いたら取り直す（保存直後は前の版が届くことがある）
        min_gen = None
        for fp in (LAST_PUSH, os.path.join(drive_store, 'LINEAGE.json') if drive_store else ''):
            try:
                g = int(json.load(open(fp))['gen']) if fp and os.path.exists(fp) else None
            except Exception:  # noqa: BLE001
                g = None
            if g is not None:
                min_gen = g if min_gen is None else max(min_gen, g)
        pack = fetch(f'{KIN}/{ka.STORE_SLUG}', min_gen)
        if not pack and not ka.NATIVE:
            raise RuntimeError('保管場所がありません（最初の学習は Kaggle 側で始める）')
        if not pack:  # 空の保管場所（世代 0）から始める。学習前のモデルを測るところから（kaggle_asr.GPU_ENTRY）
            log(f'🆕 保管場所 {ka.STORE_SLUG} はまだ無いので、新しく作ります')
            shutil.rmtree(OVERLAY, ignore_errors=True)
            os.makedirs(OVERLAY)
            open(f'{OVERLAY}/STORE_GEN', 'w').write('0')
            pack = f'{KIN}/{ka.STORE_SLUG}/asr_store.pack'
            ka.write_pack(OVERLAY, pack)
            shutil.rmtree(OVERLAY, ignore_errors=True)
        cur = ka.pack_info(pack)
        log('保管場所:', json.dumps(cur, ensure_ascii=False))
        # 3) ドライブか、この Colab に残っている途中経過が今の保管場所の続きなら、そこから再開する
        overlay, best = '', cur['progress']
        if drive_store:
            free = shutil.disk_usage('/content/drive/MyDrive').free
            log(f'ドライブ: {DRIVE_DIR}（空き {free / 1e9:.1f}GB）')
            have = sum(os.path.getsize(os.path.join(root, f)) for root, _, files in os.walk(drive_store) for f in files)
            room = (free + have) / 1e9 - DRIVE_KEEP_GB
            state['two'] = room >= DRIVE_TWO_GB
            if lineage_ok(drive_store, cur):
                if ka.ahead(ka.progress_all(drive_store), best):
                    overlay, best = drive_store, ka.progress_all(drive_store)
            elif os.path.isdir(drive_store):
                log('ℹ️ ドライブの途中経過は今の保管場所の続きではないので使いません（保管場所から始めます）')
                empty(drive_store)
            if room < DRIVE_ONE_GB:
                log(f'⚠️ ドライブの空きが足りないので、途中経過の写しは行いません（要るのは約 {DRIVE_ONE_GB}GB）')
                drive_store = ''
        if lineage_ok(LEFT, cur):
            if ka.ahead(ka.progress_all(LEFT), best):
                overlay, best = LEFT, ka.progress_all(LEFT)
        else:
            shutil.rmtree(LEFT, ignore_errors=True)
        if drive_store:
            os.makedirs(drive_store, exist_ok=True)
            if overlay != drive_store:
                json.dump({'gen': cur['gen'], 'progress': cur['progress']}, open(f'{drive_store}/LINEAGE.json', 'w'))
        if overlay:
            log(f'⏯️ {"この Colab に残っていた" if overlay == LEFT else "ドライブの"}途中経過から再開します:', json.dumps(best, ensure_ascii=False))
            # 途中経過を「保管場所の塊」として渡す（世代番号は今の保管場所のまま）
            import tarfile
            tmp = OVERLAY
            shutil.rmtree(tmp, ignore_errors=True)
            with tarfile.open(pack) as t:
                t.extractall(tmp, filter='fully_trusted')
            for old in glob.glob(f'{tmp}/state*/*'):  # 途中経過の側に無い印は、前の区切りの古いもの（残すと、進み具合を古い歩数で数える）
                now = os.path.join(overlay, os.path.relpath(old, tmp))
                if os.path.basename(old) in MARKS and not (os.path.exists(now) and os.path.getsize(now)):
                    os.remove(old)
            for root, _, files in os.walk(overlay):
                for f in files:
                    src = os.path.join(root, f)
                    if f.endswith('.ckpt'):
                        src = newest(src)
                    if not src or not os.path.getsize(src) or f == 'LINEAGE.json' or f.endswith(('.ckpt.b', '.tmp', '.part')):
                        continue
                    rel = os.path.relpath(os.path.join(root, f), overlay)
                    os.makedirs(os.path.dirname(os.path.join(tmp, rel)), exist_ok=True)
                    shutil.copyfile(src, os.path.join(tmp, rel))
            open(f'{tmp}/STORE_GEN', 'w').write(str(cur['gen']))
            os.remove(pack)
            with tarfile.open(pack, 'w') as t:
                t.add(tmp, arcname='.')
            shutil.rmtree(tmp, ignore_errors=True)
        # 4) 学習データ（Kaggle のデータ準備ノートブックの出力）を Colab のディスクへ。最後まで届いた印（FETCHED）が無ければ続きから取る
        #    （prep_report.json は音声より先に届くので、それだけでは揃ったと言えない）
        for slug, what, must in ((ka.DATA_SLUG, '学習データ（約 10GB）', 'prep_report.json'),
                                 (ka.EXTRA_SLUG, '長い録音を切り分けたデータと、数を言う声（約 1GB）', 'extra_report.json'),
                                 (ka.LEARN_SLUG, '本物の話し声', 'talk_report.json'),
                                 (ka.RL_SLUG, 'Stage 3 用データ（約 2GB）', 'rl_report.json')):
            d, tq = f'{KIN}/{slug}', time.time()
            if os.path.exists(f'{d}/{FETCHED}'):
                continue
            wait_rebuild(slug, what)
            log(f'📥 {what}を取り込みます')
            why = ka.fetch_output(slug, d, must)
            if not why:
                open(f'{d}/{FETCHED}', 'w').close()
                rep = json.load(open(f'{d}/{must}'))  # どの版で学んだかを、記録に残す（作り直しの前か後か）
                log(f'📥 取り込み完了（{time.time() - tq:.0f} 秒・作成 {rep.get("finished", "?")} UTC）', json.dumps(rep.get('counts') or {}, ensure_ascii=False)[:300])
            elif slug == ka.DATA_SLUG or ka.NATIVE:  # もとからネパール語のモデルは、Stage 3 から始める（どのデータも要る）
                raise RuntimeError(f'{what}を取り込めませんでした: {why}')
            else:  # Stage 3 用データが無ければ Stage 1 の判定までで終わり、切り分けたデータが無ければ今までのデータだけで学ぶ
                log(f'ℹ️ {what}は取り込めませんでした（無しで進めます）:', why[-200:])
                shutil.rmtree(d, ignore_errors=True)
        log('Stage 1 の状態:', best.get('state', {}).get('status') or '途中', '/ Stage 3 用データ:', 'あり' if os.path.exists(f'{KIN}/{ka.RL_SLUG}/{FETCHED}') else 'なし')
        return cur, ka.pack_info(pack) if overlay else cur

    def save(cur: dict) -> bool:
        """保管場所へ戻す。戻せたら True。戻してはいけない・戻す物が無いときは False。通信などの失敗は例外（もう一度呼べばやり直す）。"""
        if SLOT:
            return save_try(store_out)
        now_pack = fetch(STORE_NOW, int(cur['gen']))
        new = ka.pack_info(now_pack) if now_pack else None
        if not (new and new['gen'] == int(cur['gen']) + 1 and ka._prog_key(new['progress']) == ka._prog_key(ka.progress_all(store_out))):
            res = ka.collect(KOUT, STORE_NEW, current_pack=now_pack or '', run_id='colab')
            if res.get('store_refused'):
                log('🛑 保管場所は置き換えません:', res['store_refused'], '（途中経過はドライブに残っています）' if drive_store else '')
                return False
            if not res.get('store_ready'):
                log('🛑 保存できる成果がありません（保管場所はそのまま）')
                return False
            how = ('version', '-p', STORE_NEW, '-m', 'asr colab', '-q', '-d') if now_pack else ('create', '-p', STORE_NEW, '-q')  # 作ると非公開になる
            rcv, out = ka._kaggle('datasets', *how, tries=5)
            if rcv != 0:
                raise RuntimeError(f'保管場所へ戻せませんでした（途中経過はこの Colab に残っています）: {out[-300:]}')
            if ka.store_state() != 'ready':
                log('⚠️ 保管場所の新しい版がまだ処理中です')
            new = ka.pack_info(f'{STORE_NEW}/asr_store.pack')
        # （上の if に入らないのは、前の試みで「失敗」と返ってきたのに実は届いていたとき）
        json.dump({'gen': new['gen']}, open(LAST_PUSH, 'w'))
        for d in (STORE_NOW, STORE_NEW, LEFT):  # 1 つ 5〜10GB
            shutil.rmtree(d, ignore_errors=True)
        os.remove(f'{KOUT}/LINEAGE.json')  # 戻し終わった（次の区切りで「残っていた途中経過」と数えない）
        if drive_store:  # 次に切れたときの出発点は、いま戻した版
            json.dump({'gen': new['gen'], 'progress': new['progress']}, open(f'{drive_store}/LINEAGE.json', 'w'))
        log('✅ 保管場所へ戻しました:', json.dumps(new, ensure_ascii=False), f'/ 経過 {(time.time() - t0) / 3600:.2f} 時間')
        return True

    def leg(hours: float) -> tuple[int, bool]:
        """1 区切り: 保管場所を取り込み、学習し、保管場所へ戻す。(終了コード, 続ける意味があるか) を返す。"""
        state['entry_started'] = False
        t_leg = time.time()
        cur, given = again('始める準備', prepare)
        hours -= (time.time() - t_leg) / 3600
        # 5) Kaggle と同じプログラムを動かす。ドライブに写せないときは短く区切り、そのたびに保管場所へ戻す（切れたときに失う時間を減らす）
        if not drive_store and hours > LEG_H and not SLOT:
            hours = LEG_H
            log(f'ℹ️ ドライブに写せないので、{LEG_H:g} 時間ごとに区切って保管場所へ戻します')
        ka.gpu_kernel(KERNEL, sha, with_store=True, budget_h=hours, root=ROOT)
        json.dump({'gen': cur['gen'], 'progress': cur['progress']}, open(f'{KOUT}/LINEAGE.json', 'w'))  # この区切りの出発点（途中で切れたときの確認用）
        state['entry_started'] = True
        with open(LOG, 'ab') as lf:
            p = subprocess.Popen([sys.executable, '-u', f'{KERNEL}/entry.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            for line in p.stdout:
                lf.write(line)
                lf.flush()
                s = line.decode('utf-8', 'replace')
                if 'wer:3' not in s:  # 検証のたびに出る正解文・認識文の羅列は画面に出さない（ログには残す）
                    sys.stdout.write(s)
                    sys.stdout.flush()
            p.wait()

        def read(f: str) -> dict:
            try:
                return json.load(open(f))
            except (OSError, ValueError):
                return {}
        res, began = read(f'{KOUT}/result.json'), read(f'{store_out}/PREV.json')
        log(f'学習プログラム終了 rc={p.returncode} 結果={res.get("status") or "途中で止まりました"}', str(res.get('error') or '')[:300])
        if began.get('gen') != cur['gen'] or ka._prog_key(began.get('progress')) != ka._prog_key(given['progress']):
            # 塊を開いている途中で止まった（ディスク不足など）。欠けた中身で保管場所を上書きしない
            log('🛑 学習プログラムが保管場所を読み終える前に止まりました（保管場所はそのまま）')
            os.remove(f'{KOUT}/LINEAGE.json')
            return 1, True
        if drive_store:
            mirror_to_drive(store_out, drive_store, seen, state['two'])
        # 6) 保管場所へ戻す。出発点は「この Colab が始めた時点の保管場所」（途中経過から再開したときも同じ）
        json.dump({'gen': cur['gen'], 'progress': cur['progress']}, open(f'{store_out}/PREV.json', 'w'))
        open(f'{store_out}/STORE_GEN', 'w').write(str(int(cur['gen']) + 1))
        shutil.copyfile(LOG, f'{KOUT}/colab.log')
        state['moved'] = ka.ahead(ka.progress_all(store_out), given['progress'])
        if not again('保管場所へ戻すところ', lambda: save(cur)):
            return 1, False
        if not res.get('ok'):
            log('🛑 学習は途中で止まりました（そこまでの分は保管場所へ戻しました）')
            return 1, True
        # 学習が最後まで進んでも、時間が足りず合否判定がまだなら、続きがある
        return 0, res.get('status') == 'paused' or (res.get('status') == 'trained' and not os.path.exists(f'{store_out}/state/GATED'))

    rc, why, fails = 1, '', 0
    try:
        while True:
            state['moved'] = False
            rc, more = leg(max_hours - (time.time() - t0) / 3600)
            left = max_hours - (time.time() - t0) / 3600
            fails = 0 if rc == 0 or state['moved'] else fails + 1
            if not more or fails >= 2 or left < LEG_MIN_H:
                if rc == 0:
                    log('次: ' + ('同じセルをもう一度実行すると続きから進みます' if more else '学習は最後まで進みました'))
                return rc
            if rc:  # 学習プログラムが自分で止まった: 少し待って続きから（1 歩も進まずに 2 回続けて止まったら終わる）
                time.sleep(2 * TICK_S)
            log(f'🔁 続けて次の区切りを始めます（残り {left:.1f} 時間）')
    except KeyboardInterrupt:
        rc = 130
        log('⏹️ 止められました。次回は' + ('ドライブの最後の写し' if drive_store else 'この Colab に残っている途中経過（Colab が消えていれば、保管場所の最後の版）') + 'から再開します')
        if drive_store and state['entry_started']:
            mirror_to_drive(store_out, drive_store, seen, state['two'])
        return rc
    except (Exception, SystemExit) as e:
        rc, why = 1, ' ' + key_lines('🛑 ' + reason(e))[2:200]
        traceback.print_exc(file=sys.stdout)
        log('🛑 止まりました:', reason(e))
        return rc
    finally:
        stop.set()
        th.join(BEAT_END_S)  # 裏の見回りが書き終わってから札を下ろす（あとから「使用中」や動いている印が書き直されないように）
        if alive_mark().get('runtime') == runtime_id():
            os.remove(ALIVE)
        write_lock(False, f'end rc={rc}{why}', LOG)
        write_lock(False, f'end rc={rc}{why}', '', slug=SHARED_SLUG)
        if rc == 0:
            if rec is not None and rec.poll() is None:
                log('🎧 録音の調べが終わるのを待ちます（最長 30 分）')
                try:
                    rec.wait(30 * 60)
                except subprocess.TimeoutExpired:
                    pass
            open(SAVED, 'w').close()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    a1 = sub.add_parser('run')
    a1.add_argument('--max-hours', type=float, default=3.0)
    a1.add_argument('--sha', default='')
    a1.add_argument('--no-drive', action='store_true')
    a1.add_argument('--after', default='', help='同じ Colab で先に終わった翻訳の holder（colab-…）')
    sub.add_parser('lock-check')
    sub.add_parser('lock-show')
    a = ap.parse_args()
    if a.cmd == 'run':
        sha = a.sha or subprocess.check_output(['git', '-C', os.path.dirname(HERE), 'rev-parse', 'HEAD'], text=True).strip()
        sys.exit(run(a.max_hours, sha, use_drive=not a.no_drive, after=a.after))
    try:
        lock, tail = read_lock()
    except Exception as e:  # noqa: BLE001
        print('🛑 札を読めません（安全側で「使用中」とします）:', repr(e)[:200])
        sys.exit(BUSY_RC)
    held = is_held(lock)
    print('札:', json.dumps(lock, ensure_ascii=False) if lock else '（無し）', '→', '使用中' if held else '空き')
    if a.cmd == 'lock-show':  # 翻訳と共通の札も見せる（音声の札だけ見て「Colab が空き」と誤読しないように。12-21 の誤案内）
        try:
            sh, _ = read_lock(SHARED_SLUG)
            print('共通の札（翻訳と音声で 1 つの Colab）:', '（無し）' if not sh else
                  f"holder={sh.get('holder')} written={sh.get('written')} until={sh.get('until')}",
                  '→', '使用中' if is_held(sh) else '空き')
        except Exception as e:  # noqa: BLE001
            print('共通の札を読めません:', repr(e)[:200])
    if a.cmd == 'lock-show' and tail:
        print('--- Colab のログ（要点）---')
        print(tail)
    sys.exit(BUSY_RC if (held and a.cmd == 'lock-check') else 0)


if __name__ == '__main__':
    main()
