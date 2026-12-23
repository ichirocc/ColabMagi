"""Colab の中で動くセル（tools/colab_remote.py が google-colab-cli で送る）。ノートブック magi_colab_run.ipynb と同じやり方で
学習を裏で始め、終わるまで見守る。GitHub の実行記録は公開なので、学習の記録の中身は出さず、経過とステージの名前だけを出す。"""
import os
import re
import subprocess
import sys
import time

BRANCH, PID, LOG = 'claude/project-thread-uqmpqm', '/content/magi_runner.pid', '/content/magi_runner.log'


def alive() -> bool:
    try:
        with open(PID) as f, open(f'/proc/{int(f.read())}/cmdline', 'rb') as g:
            return re.search(rb'colab_(run|next|lab)\.py', g.read()) is not None
    except (OSError, ValueError):
        return False


def stage() -> str:
    """いまのステージの名前（記録の最後の「▶️ ステージ …」か「➡️」か「===== run …」の行から）。"""
    try:
        with open(LOG, encoding='utf-8', errors='replace') as f:
            got = re.findall(r'^(?:▶️ ステージ (\w+)|(➡️)|(🔁)|[\d:]{8} ===== run (\w+) を始めます)', f.read(), re.M)
    except OSError:
        return '準備'
    return ('準備' if not got else got[-1][0] or got[-1][3] or ('音声' if got[-1][1] else '翻訳のやり直し'))


def main() -> None:
    e = os.environ
    if e.get('MAGI_START') == '1' and not alive():
        subprocess.run(f'rm -rf /content/ColabMagi && git clone -q -b {BRANCH} https://github.com/ichirocc/ColabMagi.git /content/ColabMagi', shell=True, check=True)
        env = {k: v for k, v in e.items() if k not in ('MAGI_START', 'MAGI_WATCH_S')}
        stages = e.get('MAGI_STAGES', 'cpo,loop,gate')
        what = {'asr': ['colab_next.py'], 'lab': ['colab_lab.py']}.get(stages) or ['colab_run.py', '--stages', stages]   # asr = 音声の学習だけ / lab = 条件の比べ
        what += [] if stages == 'asr' else ['--max-hours', e.get('MAGI_HOURS', '8')]
        p = subprocess.Popen([sys.executable, '-u', f'/content/ColabMagi/runner/{what[0]}', *what[1:]],
                             stdout=open(LOG, 'wb'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
        with open(PID, 'w') as f:
            f.write(str(p.pid))
        print('WATCH started', flush=True)
        time.sleep(3)   # 起動した直後は、まだプロセスの名前が読めないことがある
    t0 = time.time()
    while alive() and time.time() - t0 < float(e.get('MAGI_WATCH_S', 19000)):
        for _ in range(20):   # 5 分ごとに 1 行。終わったらすぐ抜ける
            time.sleep(15)
            if not alive():
                break
        print(f'WATCH {stage()} {(time.time() - t0) / 60:.0f} 分', flush=True)
    if not alive() and os.path.exists(LOG):   # 記録の終わりの部分。WATCH で始まらない行は公開の記録に出ず、暗号化した記録にだけ残る
        with open(LOG, encoding='utf-8', errors='replace') as f:
            print(f.read()[-20000:].replace('WATCH ', ''))
    print('WATCH running' if alive() else 'WATCH finished', flush=True)


main()
