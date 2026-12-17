"""番犬: 固まり（出力も CPU も止まる）は打ち切る / 黙って計算中は打ち切らない / 非常ブレーキの時刻で打ち切る。"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'runner'))
import watchdog  # noqa: E402

PY = sys.executable


def test_ok():
    rc, why = watchdog.run([PY, '-c', 'print("hi")'], wall_ts=time.time() + 60, idle_s=5, poll_s=0.5)
    assert (rc, why) == (0, 'ok')


def test_freeze_is_killed():
    t = time.time()
    rc, why = watchdog.run([PY, '-c', 'import time; print("start", flush=True); time.sleep(60)'],
                           wall_ts=t + 60, idle_s=3, poll_s=0.5)
    assert why == 'freeze' and time.time() - t < 20


def test_silent_cpu_work_is_not_freeze():
    rc, why = watchdog.run([PY, '-c', 'import time\nt=time.time()\nwhile time.time()-t<4: pass'],
                           wall_ts=time.time() + 60, idle_s=2, poll_s=0.5, cpu_eps=0.1)
    assert (rc, why) == (0, 'ok')


def test_heartbeat_keeps_alive(tmp_path):
    hb = str(tmp_path / 'hb')
    code = f'import os,time\nfor _ in range(8):\n    open({hb!r},"a").close(); os.utime({hb!r}); time.sleep(0.5)'
    rc, why = watchdog.run([PY, '-c', code], wall_ts=time.time() + 60, idle_s=2, poll_s=0.5, heartbeat=hb)
    assert (rc, why) == (0, 'ok')


def test_wall():
    rc, why = watchdog.run([PY, '-c', 'import time\nwhile True: print(1, flush=True); time.sleep(0.2)'],
                           wall_ts=time.time() + 2, idle_s=60, poll_s=0.5)
    assert why == 'wall'
