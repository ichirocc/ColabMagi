"""ネパール語 ASR の学習を Colab の GPU で動かす（Kaggle と共立させる）。notebooks/asr_colab_run.ipynb から呼ぶ。

考え方:
  ・中身は Kaggle の GPU ノートブックと同じプログラム（kaggle_asr.GPU_ENTRY）をそのまま動かす。Colab 上に Kaggle と同じ
    フォルダ（/kaggle/input, /kaggle/working）を作るので、学習・OOM 時のやり直し・合否判定・書き出しは同じ道を通る。
  ・保管場所は Kaggle の magi-asr-store のまま（正本は 1 つ）。Colab は始めに取り込み、終わりに新しい版として戻す。
    戻すときは Kaggle 側と同じ検査（今の保管場所の続きとして作った結果だけを保存）を通す。
  ・Google ドライブ（マイドライブ/MagiASR）には途中経過を約 10 分ごとに写す。Colab は突然切れるので、次に同じセルを
    実行したとき、ドライブの途中経過が「今の保管場所の続き」なら、そこから再開する（切れても失うのは最大 15 分ぶん）。
  ・同時に動かさない: Kaggle の ASR ノートブックが動いていれば Colab は始めない。Colab が動いている間は札
    （非公開データセット magi-asr-colab-lock）を立て、Actions（asr-ne.yml）はそれを見て Kaggle を起動しない。
  ・Kaggle の GPU 枠（週 30 時間・共有台帳）は使わない。

  python asr/colab_asr.py run --max-hours 3       # Colab で実行
  python asr/colab_asr.py lock-check              # Actions 用: 0=空き / 6=Colab が使用中
  python asr/colab_asr.py lock-show               # 札と Colab のログの末尾を表示
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from asr import kaggle_asr as ka  # noqa: E402

LOCK_SLUG = 'magi-asr-colab-lock'
TTL_S = 90 * 60      # 札の期限（動いている間は延ばし続ける）
STALE_S = 35 * 60    # これだけ更新が無ければ、Colab は切れたとみなす
BEAT_S = 10 * 60
MIRROR_S = 10 * 60   # ドライブへ途中経過を写す間隔（学習側の保存は約 5 分ごと）
BUSY_RC = 6
DRIVE_DIR = '/content/drive/MyDrive/MagiASR'
KIN, KOUT = '/kaggle/input', '/kaggle/working'
LOG = '/content/asr_colab.log'
T0 = time.time()


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ------------------------------------------------------------------ 札（同時に動かさない）

def is_held(lock: dict | None, now: float | None = None) -> bool:
    now = time.time() if now is None else now
    if not (lock and lock.get('held') and float(lock.get('until') or 0) > now):
        return False
    w = float(lock.get('written') or 0)
    return not (w and now - w > STALE_S)


LAST_PUSH = '/content/asr_last_push.json'  # この Colab が最後に保管場所へ戻した世代
SHARED_SLUG = 'magi-colab-lock'  # 翻訳と共通の札（無料の Colab は GPU を同時に 1 つしか使えない → 翻訳と音声で順番に使う）


def lock_exists(slug: str = LOCK_SLUG) -> bool:
    """札のデータセットがあるか。無いデータセットに status を聞くと Kaggle は 404 ではなく 403 を返すことがある
    （12-21 に Actions で確認）ので、自分のデータセットの一覧で確かめる。一覧を取れなければ例外。"""
    rc, out = ka._kaggle('datasets', 'list', '--mine', '--search', slug, '--csv')
    if rc != 0:
        raise RuntimeError(f'データセットの一覧を取れません: {out[-200:]}')
    return any(ln.split(',')[0].strip().endswith('/' + slug) for ln in out.splitlines())


def read_lock(slug: str = LOCK_SLUG) -> tuple[dict | None, str]:
    """(札, ログの末尾)。札のデータセットが無ければ (None, '')。あるのに読めなければ例外（空きとは言えない）。"""
    ds = f'{ka._user()}/{slug}'
    if not lock_exists(slug):
        return None, ''
    d = tempfile.mkdtemp(prefix='asrlock_')
    rc, out = ka._kaggle('datasets', 'download', ds, '-p', d, '--unzip', '-o', '-q')
    if rc != 0 or not os.path.exists(f'{d}/lock.json'):
        raise RuntimeError(f'札を読めません: {out[-300:]}')
    lock = json.load(open(f'{d}/lock.json'))
    tail = open(f'{d}/colab_log.txt', encoding='utf-8', errors='replace').read() if os.path.exists(f'{d}/colab_log.txt') else ''
    shutil.rmtree(d, ignore_errors=True)
    return lock, tail


def key_lines(text: str, n: int = 200) -> str:
    """ログの要点（進み具合・警告・結果）。文字起こしの中身（正解文・認識文）は載せない。"""
    marks = ('VRAM', '📈', '🔎', '⭐', '⚠️', '🛑', '💥', '🧊', '⏸️', '⏯️', '✅', '↩️', '📦', '❌', '🔧', '🔁', '⏹️', '📐', '🧠', 'RESULT',
             '学習プロセス', '固定', 'Traceback', 'Error', '学習データ', 'バッチ:', '保管場所', 'ドライブ', '出発点', '層ごと')
    out = [ln[:300] for ln in text.replace('\r', '\n').split('\n')
           if any(m in ln for m in marks) and 'wer:3' not in ln and 'nemo_logging' not in ln]
    return '\n'.join(out[-n:])


_W = threading.Lock()


def write_lock(held: bool, note: str = '', log_path: str = '', slug: str = LOCK_SLUG) -> bool:
    with _W:
        d = tempfile.mkdtemp(prefix='asrlockw_')
        now = time.time()
        # 項目は翻訳側の札（runner/colab_lock.py）と同じ名前にそろえる（共通の札を互いに読めるように）
        lock = {'held': held, 'holder': 'asr-colab', 'stages': 'asr', 'note': note, 'written': int(now), 'since': int(T0),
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
        if slug == LOCK_SLUG:
            open(f'{d}/colab_log.txt', 'w', encoding='utf-8').write(txt)
        else:
            # 共通の札には翻訳側のログの写しが一緒に置いてある。新しい版に入れないと消えるので、そのまま引き継ぐ
            k = tempfile.mkdtemp(prefix='asrlockk_')
            ka._kaggle('datasets', 'download', ds, '-p', k, '--unzip', '-o', '-q', tries=1)
            for f in os.listdir(k):
                if f not in ('lock.json', 'dataset-metadata.json') and os.path.isfile(os.path.join(k, f)):
                    shutil.copyfile(os.path.join(k, f), os.path.join(d, f))
            shutil.rmtree(k, ignore_errors=True)
        json.dump({'title': slug, 'id': ds, 'licenses': [{'name': 'other'}]}, open(f'{d}/dataset-metadata.json', 'w'))
        try:
            exists = lock_exists(slug)
        except RuntimeError as e:
            shutil.rmtree(d, ignore_errors=True)
            log('⚠️ 札を書けませんでした:', repr(e)[:200])
            return False
        if not exists:
            rc, out = ka._kaggle('datasets', 'create', '-p', d, '-q')
        else:
            rc, out = ka._kaggle('datasets', 'version', '-p', d, '-m', 'lock', '-q', '-d')
        shutil.rmtree(d, ignore_errors=True)
        if rc != 0:
            log('⚠️ 札を書けませんでした:', out[-200:])
        return rc == 0


def kaggle_asr_running() -> bool | None:
    """Kaggle の ASR の GPU ノートブックが動いているか。確かめられなければ None。"""
    rc, out = ka._kaggle('kernels', 'status', f'{ka._user()}/{ka.GPU_SLUG}')
    if rc == 404:
        return False
    if rc != 0:
        return None
    return any(w in out.lower() for w in ('running', 'queued'))


# ------------------------------------------------------------------ ドライブ（途中経過の写し）

def lineage_ok(drive_store: str, cur: dict | None) -> bool:
    """ドライブの途中経過が「今の保管場所の続き」か（LINEAGE.json = その途中経過が出発点にした保管場所の世代と進み具合）。"""
    p = os.path.join(drive_store, 'LINEAGE.json')
    ck = os.path.join(drive_store, 'state', 'last.ckpt')
    if not os.path.exists(p) or not os.path.exists(ck):
        return False
    import zipfile
    if not zipfile.is_zipfile(ck):  # 写している途中で切れた重み（末尾の目次が無い）は使わない
        return False
    try:
        lin = json.load(open(p))
    except ValueError:
        return False
    if cur is None:
        return int(lin.get('gen', 0)) == 0 and not ka._prog_key(lin.get('progress'))
    return int(lin.get('gen', -1)) == int(cur['gen']) and ka._prog_key(lin.get('progress')) == ka._prog_key(cur['progress'])


# 途中経過の写しを始めるのに要るドライブの空き: 上 12 層で last 約 2.5GB ＋ best 約 1.3GB ＋ 入れ替え中の 1 つ 約 2.5GB。
# 全 24 層ではこの約 2 倍になる → 足りなくなる前に止めるよう、写すたびにも空きを確かめる（使い切るとメールや写真にも響く）
DRIVE_NEED_GB = 8
DRIVE_KEEP_GB = 1.5  # 写した後もこれだけは残す


def copy_atomic(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + '.part'
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    except OSError:
        if os.path.exists(tmp):  # 容量切れなどの書きかけを残すと、空きがさらに減る
            os.remove(tmp)
        raise


def mirror_to_drive(store_out: str, drive_store: str, seen: dict) -> int:
    """保管場所の中身（state/ adopted/ など）のうち、前回から変わったファイルだけをドライブへ写す。写した数を返す。
    重みは大きい（上 12 層で約 2.5GB、全 24 層で約 5GB）。書きかけを読まれないよう、別名で写してから入れ替える。
    学習側も別名で書いてから入れ替えるので、ここで開いた重みは必ず書き終わったもの。"""
    n = 0
    names = []
    # 要らなくなったものを先に消す（空きを作る）: 層を増やす前の出発点。学習側に続きの保存ができて消えたときだけ
    if os.path.exists(os.path.join(store_out, 'state', 'last.ckpt')) and os.path.isdir(os.path.join(drive_store, 'state')):
        for f in os.listdir(os.path.join(drive_store, 'state')):
            if f.startswith('layers') and f.endswith('_last.ckpt') and not os.path.exists(os.path.join(store_out, 'state', f)):
                os.remove(os.path.join(drive_store, 'state', f))
                seen.pop(f'state/{f}', None)
    for root, _, files in os.walk(store_out):
        for f in files:
            if f.endswith(('.tmp', '.part')):
                continue
            names.append(os.path.relpath(os.path.join(root, f), store_out))
    # 小さいファイル（進み具合の記録）を後に写す: 記録が指す重みは必ず先に写し終わっている
    for rel in sorted(names, key=lambda r: (not r.endswith('.ckpt'), r)):
        src = os.path.join(store_out, rel)
        try:
            sig = (os.path.getsize(src), int(os.path.getmtime(src)))
        except OSError:
            continue
        if seen.get(rel) == sig:
            continue
        if sig[0] > 50e6:
            os.makedirs(drive_store, exist_ok=True)
            free = shutil.disk_usage(drive_store).free
            if free < sig[0] + DRIVE_KEEP_GB * 1e9:
                log(f'⚠️ ドライブの空きが足りないので写しません（{rel} {sig[0] / 1e9:.1f}GB・空き {free / 1e9:.1f}GB）')
                continue
        try:
            copy_atomic(src, os.path.join(drive_store, rel))
            seen[rel] = sig
            n += 1
        except OSError as e:
            log(f'⚠️ ドライブへ写せませんでした（{rel}）:', repr(e)[:150])
    # 一時停止・完了の印は消えることがある（再開時）→ 消えたものはドライブからも消す
    for mark in ('PAUSED', 'DONE', 'OOM', 'NAN', 'PLATEAU', 'DIVERGED'):
        d = os.path.join(drive_store, 'state', mark)
        if os.path.exists(d) and not os.path.exists(os.path.join(store_out, 'state', mark)):
            os.remove(d)
            seen.pop(f'state/{mark}', None)
    return n


# ------------------------------------------------------------------ 実行

def check_recordings() -> None:
    """ドライブの録音で日本語のモデルの誤りを調べる（asr/ja_rec.py）。CPU だけ・優先度は最低で裏で動き、失敗しても学習には関係しない。"""
    out, env = f'{DRIVE_DIR}/ja_rec.txt', '/content/ja_rec_env'
    if not os.path.isdir('/content/drive/MyDrive') or os.path.exists(out):
        return
    # 学習の環境（NeMo など）と混ざらないよう、別の置き場に入れる
    cmd = (f'{sys.executable} -m pip install -q --target {env} faster-whisper onnxruntime sherpa-onnx kaldi-native-fbank soundfile scipy onnx && '
           f'PYTHONPATH={env}:{os.path.dirname(HERE)} {sys.executable} -m asr.ja_rec --src /content/drive/MyDrive --out {out} --work /content/ja_rec')
    subprocess.Popen(['nice', '-n', '19', 'bash', '-c', cmd], stdout=open('/content/ja_rec.log', 'wb'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                     start_new_session=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    log('🎧 ドライブの録音で日本語の聞き取りの誤りを調べます（裏で。結果はドライブの MagiASR/ja_rec.txt だけに書きます）')


def run(max_hours: float, sha: str, use_drive: bool = True) -> int:
    t0 = time.time()
    user = ka._user()
    # 1) 同時に動かさない
    r = kaggle_asr_running()
    if r is None:
        log('🛑 Kaggle 側の状態を確かめられないので始めません（少し待ってもう一度実行してください）')
        return 1
    if r:
        log('🛑 Kaggle で ASR の学習が動いています。同じ保管場所を同時に書き換えないよう、Colab では始めません')
        return BUSY_RC
    # 翻訳の Colab が動いていれば始めない（無料の Colab は GPU を同時に 1 つまで。共通の札で順番に使う）
    try:
        sh_lock, _ = read_lock(SHARED_SLUG)
    except Exception as e:  # noqa: BLE001
        log('🛑 共通の札を読めないので始めません（少し待ってもう一度実行してください）:', repr(e)[:200])
        return 1
    if is_held(sh_lock) and not str(sh_lock.get('holder', '')).startswith('asr'):
        log(f"🛑 翻訳の Colab が使用中です（{sh_lock.get('holder')}・期限 {sh_lock.get('until_utc')}）。終わってから実行してください")
        return BUSY_RC
    if not write_lock(True, 'start', ''):
        log('🛑 札を立てられないので始めません')
        return 1
    write_lock(True, 'start', '', slug=SHARED_SLUG)
    stop = threading.Event()
    drive_store = os.path.join(DRIVE_DIR, 'store') if use_drive and os.path.isdir('/content/drive/MyDrive') else ''
    store_out = f'{KOUT}/store'
    seen: dict = {}
    state = {'entry_started': False}

    def beat():
        last_m = time.time()
        while not stop.wait(60):
            now = time.time()
            if now - beat.last >= BEAT_S:
                beat.last = now
                write_lock(True, 'running', LOG)
                write_lock(True, 'running', '', slug=SHARED_SLUG)  # 共通の札にはログを載せない
            if drive_store and state['entry_started'] and now - last_m >= MIRROR_S:
                last_m = now
                n = mirror_to_drive(store_out, drive_store, seen)
                if n:
                    log(f'💾 ドライブへ途中経過を写しました（{n} ファイル）')
    beat.last = time.time()
    th = threading.Thread(target=beat, daemon=True)
    th.start()
    if use_drive:
        try:
            check_recordings()
        except Exception as e:  # noqa: BLE001
            log('録音の調べは始められませんでした（学習は続けます）:', repr(e)[:200])
    rc = 1
    try:
        # 2) 保管場所（正本は Kaggle）を取り込む
        shutil.rmtree(f'{KIN}/{ka.STORE_SLUG}', ignore_errors=True)  # 学習データ（約 10GB）は同じ Colab の中では取り直さない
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
        pack = ka.fetch_store(f'{KIN}/{ka.STORE_SLUG}', min_gen=min_gen)
        cur = ka.pack_info(pack) if pack else None
        log('保管場所:', json.dumps(cur, ensure_ascii=False) if cur else '（まだ無い）')
        if not pack:
            log('🛑 保管場所がありません。最初の学習は Kaggle 側で始めてください')
            return 1
        # 3) ドライブの途中経過が今の保管場所の続きなら、そこから再開する
        overlay = ''
        if drive_store:
            free = shutil.disk_usage('/content/drive/MyDrive').free
            log(f'ドライブ: {DRIVE_DIR}（空き {free / 1e9:.1f}GB）')
            if lineage_ok(drive_store, cur):
                d_gs = ka.progress_all(drive_store).get('state', {}).get('gs', -1)
                s_gs = cur['progress'].get('state', {}).get('gs', -1)
                if d_gs > s_gs:
                    overlay = drive_store
                    log(f'⏯️ ドライブの途中経過から再開します（global_step {d_gs}。保管場所は {s_gs}）')
            elif os.path.isdir(drive_store):
                log('ℹ️ ドライブの途中経過は今の保管場所の続きではないので使いません（保管場所から始めます）')
                shutil.rmtree(drive_store, ignore_errors=True)
            need_d = DRIVE_NEED_GB * 1e9
            if free < need_d and not overlay:
                log(f'⚠️ ドライブの空きが {DRIVE_NEED_GB}GB 未満なので、途中経過の写しは行いません（切れたら保管場所からやり直し）')
                drive_store = ''
        if drive_store:
            os.makedirs(drive_store, exist_ok=True)
            if not overlay:
                json.dump({'gen': cur['gen'], 'progress': cur['progress']}, open(f'{drive_store}/LINEAGE.json', 'w'))
        if overlay:
            # ドライブの途中経過を「保管場所の塊」として渡す（世代番号は今の保管場所のまま）
            import tarfile
            tmp = '/content/overlay'
            shutil.rmtree(tmp, ignore_errors=True)
            with tarfile.open(pack) as t:
                t.extractall(tmp, filter='fully_trusted')
            for root, _, files in os.walk(overlay):
                for f in files:
                    if f == 'LINEAGE.json' or f.endswith('.part'):
                        continue
                    rel = os.path.relpath(os.path.join(root, f), overlay)
                    os.makedirs(os.path.dirname(os.path.join(tmp, rel)), exist_ok=True)
                    shutil.copyfile(os.path.join(root, f), os.path.join(tmp, rel))
            open(f'{tmp}/STORE_GEN', 'w').write(str(cur['gen']))
            os.remove(pack)
            with tarfile.open(pack, 'w') as t:
                t.add(tmp, arcname='.')
            shutil.rmtree(tmp, ignore_errors=True)
        # 4) 学習データ（Kaggle のデータ準備ノートブックの出力）を Colab のディスクへ
        data = f'{KIN}/{ka.DATA_SLUG}'
        if not os.path.exists(f'{data}/prep_report.json'):
            log('📥 学習データを取り込みます（約 10GB。10〜20 分）')
            tq = time.time()
            rcq, out = ka._kaggle('kernels', 'output', f'{user}/{ka.DATA_SLUG}', '-p', data, tries=2)
            if rcq != 0 or not os.path.exists(f'{data}/prep_report.json'):
                log('🛑 学習データを取り込めませんでした:', out[-400:])
                return 1
            log(f'📥 取り込み完了（{time.time() - tq:.0f} 秒）')
        # Stage 1 が終わっていれば Stage 3 用データ（約 2GB）も取り込む（無ければ Stage 1 の判定までで終わる）
        rl = f'{KIN}/{ka.RL_SLUG}'
        s1 = (ka.progress_all(overlay) if overlay else cur['progress']).get('state', {})
        if not os.path.exists(f'{rl}/rl_report.json'):
            rcq, out = ka._kaggle('kernels', 'output', f'{user}/{ka.RL_SLUG}', '-p', rl, tries=2)
            if rcq != 0 or not os.path.exists(f'{rl}/rl_report.json'):
                log('ℹ️ Stage 3 用データは取り込めませんでした（Stage 1 だけ進めます）:', out[-200:])
                shutil.rmtree(rl, ignore_errors=True)
        log('Stage 1 の状態:', s1.get('status') or '途中', '/ Stage 3 用データ:', 'あり' if os.path.exists(f'{rl}/rl_report.json') else 'なし')
        # 5) Kaggle と同じプログラムを動かす
        ka.gpu_kernel('/content/asr_k', sha, with_store=True, budget_h=max_hours)
        state['entry_started'] = True
        with open(LOG, 'ab') as lf:
            p = subprocess.Popen([sys.executable, '-u', '/content/asr_k/entry.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            for line in p.stdout:
                lf.write(line)
                lf.flush()
                s = line.decode('utf-8', 'replace')
                if 'wer:3' not in s:  # 検証のたびに出る正解文・認識文の羅列は画面に出さない（ログには残す）
                    sys.stdout.write(s)
                    sys.stdout.flush()
            p.wait()
        log(f'学習プログラム終了 rc={p.returncode}')
        if drive_store:
            mirror_to_drive(store_out, drive_store, seen)
        # 6) 保管場所へ戻す。出発点は「この Colab が始めた時点の保管場所」（ドライブから再開したときも同じ）
        if os.path.exists(f'{store_out}/STORE_ID'):
            json.dump({'gen': cur['gen'], 'progress': cur['progress']}, open(f'{store_out}/PREV.json', 'w'))
            open(f'{store_out}/STORE_GEN', 'w').write(str(int(cur['gen']) + 1))
        shutil.copyfile(LOG, f'{KOUT}/colab.log')
        now_pack = ka.fetch_store('/content/store_now', min_gen=int(cur['gen']))
        res = ka.collect(KOUT, '/content/store_new', current_pack=now_pack or '', run_id='colab')
        if res.get('store_refused'):
            log('🛑 保管場所は置き換えません:', res['store_refused'], '（途中経過はドライブに残っています）')
            return 1
        if not res.get('store_ready'):
            log('🛑 保存できる成果がありません（保管場所はそのまま）')
            return 1
        rcv, out = ka._kaggle('datasets', 'version', '-p', '/content/store_new', '-m', 'asr colab', '-q', '-d')
        if rcv != 0:
            log('🛑 保管場所へ戻せませんでした（途中経過はドライブに残っています。同じセルをもう一度実行してください）:', out[-300:])
            return 1
        if ka.store_state() != 'ready':
            log('⚠️ 保管場所の新しい版がまだ処理中です')
        new = ka.pack_info('/content/store_new/asr_store.pack')
        json.dump({'gen': new['gen']}, open(LAST_PUSH, 'w'))
        if drive_store:  # 次に切れたときの出発点は、いま戻した版
            json.dump({'gen': new['gen'], 'progress': new['progress']}, open(f'{drive_store}/LINEAGE.json', 'w'))
        log('✅ 保管場所へ戻しました:', json.dumps(new, ensure_ascii=False), f'/ 経過 {(time.time() - t0) / 3600:.2f} 時間')
        st = new['progress'].get('state', {}).get('status', '')
        log('次: ' + ('学習は完了しています' if st == 'done' else '同じセルをもう一度実行すると続きから進みます'))
        rc = 0
        return rc
    except KeyboardInterrupt:
        log('⏹️ 止められました。保管場所へは戻しません（次回はドライブの最後の写しから再開します）')
        if drive_store and state['entry_started']:
            mirror_to_drive(store_out, drive_store, seen)
        return 130
    finally:
        stop.set()
        write_lock(False, f'end rc={rc}', LOG)
        write_lock(False, f'end rc={rc}', '', slug=SHARED_SLUG)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    a1 = sub.add_parser('run')
    a1.add_argument('--max-hours', type=float, default=3.0)
    a1.add_argument('--sha', default='')
    a1.add_argument('--no-drive', action='store_true')
    sub.add_parser('lock-check')
    sub.add_parser('lock-show')
    a = ap.parse_args()
    if a.cmd == 'run':
        sha = a.sha or subprocess.check_output(['git', '-C', os.path.dirname(HERE), 'rev-parse', 'HEAD'], text=True).strip()
        sys.exit(run(a.max_hours, sha, use_drive=not a.no_drive))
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
