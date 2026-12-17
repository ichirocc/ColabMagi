"""子プロセスを見張る番犬。止まる・固まる前提で、Kaggle の12時間強制終了より前に必ず自分で終わらせる。

  run(cmd, wall_ts, idle_s, heartbeat) -> (returncode, reason)
    reason: 'ok'      : 子プロセスが自分で終わった（returncode はそのまま）
            'wall'    : 非常ブレーキの時刻（wall_ts）に達したので打ち切った
            'freeze'  : idle_s 秒のあいだ「出力なし・heartbeat 更新なし・CPU 時間ほぼ増えず・GPU 使用率ほぼ0」だった

固まったと判断するのは、出力・heartbeat・CPU・GPU の4つが全部止まったときだけ（ダウンロード中や
GGUF 変換など、出力が無くても CPU や GPU が動いていれば固まったとは見なさない）。
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time


def _tree_cpu_seconds(pid: int) -> float:
    """pid とその子孫の CPU 時間（秒）。/proc が無い環境では 0。"""
    try:
        tck = os.sysconf('SC_CLK_TCK')
        kids = {}
        for p in os.listdir('/proc'):
            if p.isdigit():
                try:
                    st = open(f'/proc/{p}/stat').read().rsplit(')', 1)[1].split()
                    kids.setdefault(int(st[1]), []).append((int(p), int(st[11]) + int(st[12])))
                except (OSError, IndexError, ValueError):
                    pass
        total, todo = 0, [pid]
        try:
            st = open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()
            total += int(st[11]) + int(st[12])
        except (OSError, IndexError, ValueError):
            pass
        while todo:
            for c, t in kids.get(todo.pop(), []):
                total += t
                todo.append(c)
        return total / tck
    except (OSError, ValueError):
        return 0.0


def _gpu_util() -> float:
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=20).stdout
        vals = [float(x) for x in out.split() if x.strip()]
        return max(vals) if vals else 0.0
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


def _kill(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        proc.terminate()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        proc.wait()


def run(cmd, wall_ts: float, idle_s: float = 1800, heartbeat: str = '', poll_s: float = 60,
        cpu_eps: float = 5.0, gpu_eps: float = 5.0, env=None):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True, bufsize=1, text=True, errors='replace')
    last = {'t': time.time()}

    def pump():
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            last['t'] = time.time()
    th = threading.Thread(target=pump, daemon=True)
    th.start()

    quiet_since, cpu_prev = time.time(), _tree_cpu_seconds(proc.pid)
    while proc.poll() is None:
        time.sleep(poll_s)
        now = time.time()
        if now >= wall_ts:
            print(f'🛑 [番犬] 非常ブレーキの時刻に達したので打ち切ります（Kaggle の12時間強制終了の前に保存して終えるため）', flush=True)
            _kill(proc)
            return proc.returncode, 'wall'
        hb = os.path.getmtime(heartbeat) if heartbeat and os.path.exists(heartbeat) else 0
        cpu = _tree_cpu_seconds(proc.pid)
        busy = (now - max(last['t'], hb) < poll_s * 1.5) or (cpu - cpu_prev > cpu_eps) or _gpu_util() > gpu_eps
        cpu_prev = cpu
        if busy:
            quiet_since = now
        elif now - quiet_since >= idle_s:
            print(f'🧊 [番犬] {int(idle_s // 60)}分間、出力・CPU・GPU がすべて止まっています → 固まったと判断して打ち切ります', flush=True)
            _kill(proc)
            return proc.returncode, 'freeze'
    th.join(timeout=10)
    return proc.returncode, 'ok'
