"""学習が動いている Colab の機械の、2 つ目のカーネルで動くセル（tools/colab_beside.py が送る）。学習のファイルとプロセスには触らない。
STEP: check = 空きと学習の様子 / launch = 文字起こしを裏で始める / watch = 進み / result = 書き起こしの表（🔎 の行）
答えは最後の「BESIDE {json}」の 1 行。"""
import json
import os
import shutil
import subprocess
import time

STEP, C, KEYS = 'check', {}, {}   # 送る側が書き込む
TOP, PID, LOG = '/content/beside', '/content/magi_runner.pid', '/content/magi_runner.log'
MARK = '🔎'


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
    return {'train': alive(PID), 'cpus': os.cpu_count(), 'model': model, 'busy': busy(5), **mem, 'disk_gb': shutil.disk_usage('/').free >> 30,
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
export PATH={TOP}/venv/bin:$PATH
uv pip install -q --python venv/bin/python kaggle six numpy scipy pyarrow soundfile onnxruntime
echo "部品OK $SECONDS 秒"
cd code
exec ../venv/bin/python -u -m asr.beside_run {C["max_hours"]}
'''
    env = {k: v for k, v in os.environ.items() if not k.startswith(('MAGI_', 'KAGGLE', 'PYTHON', 'JAX', 'TPU', 'UV_'))}
    env.update(KEYS, PYTHONPATH=f'{TOP}/code')
    p = subprocess.Popen(['nice', '-n', '19', 'bash', '-c', sh], stdout=open(f'{TOP}/log', 'wb'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
    with open(f'{TOP}/pid', 'w') as f:
        f.write(str(p.pid))
    return {'launched': True}


def watch() -> dict:
    log = [ln for ln in read(f'{TOP}/log', 10 ** 8).splitlines() if not ln.startswith((MARK, '----'))]
    mem = next(int(ln.split()[1]) for ln in open('/proc/meminfo') if ln.startswith('MemAvailable')) >> 20
    done = {ln.split(':')[0]: int(ln.split()[-2]) for ln in log if ln.startswith('分担 ')}
    return {'train': alive(PID), 'mine': alive(f'{TOP}/pid'), 'done': sum(done.values()), 'busy': busy(5), 'free_gb': mem, 'log': log[-12:], 'train_log': read(LOG, 600)}


def result() -> dict:
    return {'table': [ln for ln in read(f'{TOP}/log', 10 ** 8).splitlines() if ln.startswith(MARK)]}


print('BESIDE ' + json.dumps({'check': check, 'launch': launch, 'watch': watch, 'result': result}[STEP](), ensure_ascii=False))
