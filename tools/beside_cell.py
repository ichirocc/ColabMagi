"""学習が動いている Colab の機械の、2 つ目のカーネルで動くセル（tools/colab_beside.py が送る）。学習のファイルとプロセスには触らない。
STEP: check = 空きと学習の様子 / launch = 部品とモデルの用意を裏で始める / drive = ドライブから写す / sample = 公開の見本を写す / watch = 進み / close = ドライブを外す
答えは最後の「BESIDE {json}」の 1 行。"""
import glob
import json
import os
import shutil
import subprocess
import time

STEP, C = 'check', {}   # 送る側が書き込む
TOP, PID, LOG = '/content/beside', '/content/magi_runner.pid', '/content/magi_runner.log'
SRC, OK, ST = f'{TOP}/src.parquet', f'{TOP}/src.ok', f'{TOP}/status.json'


def read(p: str, n: int = 4000) -> str:
    try:
        with open(p, encoding='utf-8', errors='replace') as f:
            return f.read()[-n:]
    except OSError:
        return ''


def alive(p: str) -> bool:
    try:
        return open(f'/proc/{int(read(p))}/stat').read().rsplit(')', 1)[1].split()[0] != 'Z'
    except (OSError, ValueError, IndexError):
        return False


def busy(sec: float) -> float:
    """自分たちのもの（優先順位が最低のもの）を除いた、CPU の使用（コアの数）。"""
    a = [int(x) for x in open('/proc/stat').readline().split()[1:]]
    time.sleep(sec)
    d = [int(x) - y for x, y in zip(open('/proc/stat').readline().split()[1:], a)]
    return round((d[0] + d[2] + d[5] + d[6]) / sum(d[:8]) * os.cpu_count(), 1)


def check() -> dict:
    mem = {ln.split(':')[0]: round(int(ln.split()[1]) / 2 ** 20, 1) for ln in open('/proc/meminfo') if ln.startswith(('MemTotal', 'MemAvailable'))}
    model = next((ln.split(':')[1].strip() for ln in open('/proc/cpuinfo') if ln.startswith('model name')), '')
    return {'train': alive(PID), 'cpus': os.cpu_count(), 'model': model, 'busy': busy(5), **mem, 'disk_gb': shutil.disk_usage('/content').free >> 30,
            'uv': shutil.which('uv'), 'ffmpeg': shutil.which('ffmpeg'), 'log': read(LOG, 1500)}


def launch() -> dict:
    if alive(f'{TOP}/pid'):
        return {'launched': False}
    shutil.rmtree(TOP, ignore_errors=True)
    os.makedirs(TOP)
    # 部品は別の場所（venv）に入れる: 学習は run ごとに新しいプロセスで部品を読み直すので、機械の部品の版を変えると壊れる
    sh = f'''set -e
cd {TOP}
git clone -q --depth 1 -b {C["branch"]} https://github.com/ichirocc/ColabMagi code
uv venv -q venv
uv pip install -q --python venv/bin/python faster-whisper==1.2.1 pyarrow scipy
echo "部品OK $SECONDS 秒"
for m in {" ".join(p.rsplit(":", 1)[0] for p in C["plan"].split(","))}; do venv/bin/python -c "import sys; from faster_whisper import download_model; download_model(sys.argv[1])" $m; echo "モデルOK $m $SECONDS 秒"; done
touch ready
while [ ! -e {OK} ]; do kill -0 $(cat {PID}) || exit 3; sleep 3; done
E=$(ps -o etimes= -p $(cat {PID}) || echo 0)
FIT=$(( {C["train_min"]} - E / 60 )); [ $FIT -ge 20 ] || FIT=20
cd code
exec ../venv/bin/python -u -m asr.drive_parquet_cpu --src {SRC} --out "{C["out"]}" --plan {C["plan"]} --fit-min $FIT --max-hours {C["max_hours"]} --beside {PID} --status {ST}
'''
    env = {k: v for k, v in os.environ.items() if not k.startswith(('MAGI_', 'KAGGLE', 'PYTHON', 'JAX', 'TPU', 'UV_'))}
    env.update(HF_HOME=f'{TOP}/hf', HF_HUB_DISABLE_PROGRESS_BARS='1')
    p = subprocess.Popen(['nice', '-n', '19', 'bash', '-c', sh], stdout=open(f'{TOP}/log', 'wb'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
    with open(f'{TOP}/pid', 'w') as f:
        f.write(str(p.pid))
    return {'launched': True}


def take(path: str) -> dict:
    t0 = time.time()
    shutil.copyfile(path, SRC)
    open(OK, 'w').close()
    return {'copied_mb': os.path.getsize(SRC) >> 20, 'sec': round(time.time() - t0)}


def drive() -> dict:
    from google.colab import drive as d
    d.mount('/content/drive', timeout_ms=300000)
    top = '/content/drive/MyDrive'
    hits = glob.glob(f'{top}/{C["name"]}') or glob.glob(f'{top}/*/{C["name"]}') or glob.glob(f'{top}/**/{C["name"]}', recursive=True)
    return take(hits[0]) if hits else {'error': 'ファイルが見つかりません'}


def sample() -> dict:
    import urllib.request
    urllib.request.urlretrieve(C['sample'], '/content/sample.parquet')
    return take('/content/sample.parquet')


def watch() -> dict:
    s = json.loads(read(ST) or '{}')
    mem = next(int(ln.split()[1]) for ln in open('/proc/meminfo') if ln.startswith('MemAvailable')) >> 20
    return {'train': alive(PID), 'mine': alive(f'{TOP}/pid'), 'ready': os.path.exists(f'{TOP}/ready'), 'busy': busy(5), 'free_gb': mem, 'status': s,
            'log': read(f'{TOP}/log', 1500), 'train_log': read(LOG, 600)}


def close() -> dict:
    from google.colab import drive as d
    d.flush_and_unmount()
    return {'mounted': os.path.exists('/content/drive/MyDrive')}


print('BESIDE ' + json.dumps({'check': check, 'launch': launch, 'drive': drive, 'sample': sample, 'watch': watch, 'close': close}[STEP](), ensure_ascii=False))
