"""asr/colab_voices.py を、学習が動いている機械の空いている CPU で動かす（tools/beside_cell.py が呼ぶ）。

  python -m asr.beside_run 1.5     # 時間の上限

使うのは物理コアの半分まで、優先順位は最低（学習が使う間は譲る）、メモリが足りなくなったら先に自分が止められる。
"""
import collections
import os
import sys


def half_cores(root: str = '/sys/devices/system/cpu') -> list:
    """物理コアの半分（後ろのほう）に入る CPU の番号。もう半分は学習だけが使う。"""
    cores = collections.OrderedDict()
    for c in sorted(os.sched_getaffinity(0)):
        try:
            with open(f'{root}/cpu{c}/topology/thread_siblings_list') as f:
                key = f.read().strip()
        except OSError:
            key = str(c)
        cores.setdefault(key, []).append(c)
    groups = list(cores.values())
    return sorted(c for g in groups[len(groups) - max(1, len(groups) // 2):] for c in g)


def step_back(cpus: list) -> None:
    """学習に譲る設定にする。これから作るプロセスにも引き継がれる。"""
    os.sched_setaffinity(0, cpus)
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    for do in (lambda: os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0)), lambda: open('/proc/self/oom_score_adj', 'w').write('1000')):
        try:
            do()
        except OSError:
            pass


if __name__ == '__main__':
    mine = half_cores()
    step_back(mine)
    # colab_voices は CPU の数の半分に分担を分け、1 つの分担が 4 スレッドを使う。使ってよい CPU にちょうど収まる数を教える
    os.cpu_count = lambda: 2 * max(1, len(mine) // 4)
    from asr import colab_voices
    print(f'使う CPU {len(mine)} 個', flush=True)
    colab_voices.run(float(sys.argv[1]), *sys.argv[2:3])
