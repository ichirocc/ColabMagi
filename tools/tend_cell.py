"""見張りの切れた学習の機械で、2 つ目のカーネルから様子を読むだけのセル（tools/colab_tend.py が送る）。何も書き換えない。"""
import json
import os
import re

SLOT = ''   # 送る側が書き込む
CODE, PID, LOG, SAVED = '/content/asr_code/ColabMagi', '/content/asr_runner.pid', '/content/asr_runner.log', '/content/asr_saved'


def text(p: str) -> str:
    try:
        with open(p, encoding='utf-8', errors='replace') as f:
            return f.read()
    except OSError:
        return ''


def alive() -> bool:
    try:
        return b'asr/' in open(f'/proc/{int(text(PID))}/cmdline', 'rb').read()
    except (OSError, ValueError):
        return False


log = text(LOG)
pct = re.findall(r'全体の ([\d.]+%)', log)
print('BESIDE ' + json.dumps({'ours': bool(log) and bool(SLOT) and os.path.exists(f'{CODE}/asr/colab_runs/{SLOT}.json'), 'alive': alive(), 'saved': os.path.exists(SAVED),
                              'pct': pct[-1] if pct else '', 'up_min': round(float(text('/proc/uptime').split()[0]) / 60), 'log': log[-12000:]}, ensure_ascii=False))
