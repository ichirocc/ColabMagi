"""GPU を使わない下見: しまったエンジンをつないだ機械で、読む速さ・つなぐ時間・最初の読み込みを測る（モデルは使わない）。
  main(out, t0, mode, job)   mode = install（本番と同じ道でつなぐ）/ read（保管場所から読む速さだけ）
結果は数字と設定だけ（会話の文も利用者名も入らない）。python3 bigtr/test_kaggle_job.py で机上検証。"""
import glob, json, os, subprocess, sys, threading, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kaggle_env


def sh(cmd, t=900):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
        return [p.returncode, round(time.time() - t0, 1), ((p.stdout or '') + (p.stderr or ''))[-600:]]
    except Exception as e:
        return [-1, round(time.time() - t0, 1), type(e).__name__]


def mounts():
    """つないだ保管場所の形: 置き場の種類と、元がどんな装置か（名前は出さない）。"""
    out = []
    try:
        for ln in open('/proc/mounts'):
            a = ln.split()
            if len(a) > 3 and a[1].startswith('/kaggle/'):
                src = 'dev' if a[0].startswith('/dev/') else ('file' if a[0].startswith('/') else a[0][:12])
                out.append([a[1].count('/'), a[2], src, a[3].split(',')[0]])
    except Exception:
        pass
    return out[:20]


def read_all(files, threads, chunk=8 << 20):
    """ファイルを threads 本で並べて読み、合計の大きさと秒数を返す。"""
    todo, lock, total = list(files), threading.Lock(), [0]

    def go():
        while True:
            with lock:
                if not todo:
                    return
                f = todo.pop()
            n = 0
            try:
                with open(f, 'rb', buffering=0) as h:
                    while True:
                        b = h.read(chunk)
                        if not b:
                            break
                        n += len(b)
            except Exception:
                pass
            with lock:
                total[0] += n
    t0 = time.time()
    ts = [threading.Thread(target=go) for _ in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    s = time.time() - t0
    return {'gb': round(total[0] / 1e9, 2), 'seconds': round(s, 1), 'mb_s': int(total[0] / 1e6 / max(s, 1e-3)), 'threads': threads}


def importtime(py, top=14):
    """最初の読み込みで、どの部品に時間がかかるか（上位だけ）。"""
    p = subprocess.run([py, '-X', 'importtime', '-c', 'import vllm, torch'], capture_output=True, text=True, timeout=900)
    rows = []
    for ln in p.stderr.split('\n'):
        if ln.startswith('import time:') and '|' in ln:
            a = ln[len('import time:'):].split('|')
            try:
                rows.append((int(a[1]), int(a[0]), a[2].strip(), len(a[2]) - len(a[2].lstrip())))
            except ValueError:
                pass
    tops = sorted([r for r in rows if r[3] <= 1], reverse=True)[:top]        # いちばん外側の部品を、合計の長い順に
    return [[name, round(cum / 1e6, 1)] for cum, self_us, name, depth in tops]


def main(out, t0=None, mode='install', job=None, pattern='/kaggle/input/*/engine', env='/tmp/magi_env', run=None):
    R = {'job': job, 'mode': mode, 'ok': False, 't0': int(t0 or time.time()), 'at_start': round(time.time() - (t0 or time.time()), 1)}

    def save():
        json.dump(R, open(out, 'w'))
    try:
        R['uptime'] = int(float(open('/proc/uptime').read().split()[0]))
    except Exception:
        pass
    R['cores'] = os.cpu_count()
    try:
        R['ram_gb'] = round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9, 1)
    except Exception:
        pass
    R['py'] = sys.version.split()[0]
    R['mounts'] = mounts()
    d = kaggle_env.found(pattern)
    R['found'] = bool(d)
    R['depth'] = d.count('/') if d else None
    save()
    if not d:
        return R
    tars = sorted(glob.glob(os.path.join(d, 'engine*.tar*')))
    R['shards'] = [round(os.path.getsize(f) / 1e9, 2) for f in tars]
    if mode == 'read':
        R['read1'] = read_all(tars[:1], 1)                       # 1 本だけ（1 本あたりの速さ）
        R['read_rest'] = read_all(tars[1:], max(1, len(tars) - 1))   # 残りを並べて（並べたときの合計の速さ）
        R['read_again'] = read_all(tars[:1], 1)                  # もう一度（メモリに残った分の速さ）
        R['ok'] = True
        save()
        return R
    r = kaggle_env.install(env, pattern, run=run, online=False)      # 本番と同じ道（冷えた状態からの展開）
    py = r.pop('py', None)
    R['install'] = r
    R['at_installed'] = round(time.time() - R['t0'], 1)
    save()
    if not r.get('ok'):
        return R
    code = 'import time; t=time.time(); import vllm, torch; print(vllm.__version__, torch.__version__, round(time.time()-t,1))'
    try:
        R['import_top'] = importtime(py)                         # 最初の読み込み（どこが長いかも控える）
    except Exception as e:
        R['import_top'] = type(e).__name__
    R['at_imported'] = round(time.time() - R['t0'], 1)
    R['import2'] = sh('%s -c "%s"' % (py, code))
    R['import3'] = sh('%s -c "%s"' % (py, code))
    R['disk_write'] = sh('dd if=/dev/zero of=/tmp/magi_z.bin bs=16M count=64 conv=fdatasync 2>&1 | tail -1; rm -f /tmp/magi_z.bin')
    R['ok'] = True
    save()
    return R
