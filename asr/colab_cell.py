"""▶ を押さずに Colab で音声の学習を動かすとき、Colab の中で動くセル。
.github/workflows/asr-colab-remote.yml が、翻訳の側の道具（tools/colab_remote.py。Google 公式の google-colab-cli）で送る。
学習はセルから切り離して裏で動かし、終わるまで見守る（ノートブック asr_colab_run.ipynb と同じ）。GitHub の実行記録は公開なので、
「WATCH」で始まる行（どこまで進んだかと、たった時間）だけが出る。ほかの行は、暗号化した記録にだけ残る。"""
import json
import os
import re
import subprocess
import sys
import time

SHA = ''   # 動かすコミット。ワークフローが書き込む
RUN, SLOT = 'asr/COLAB_RUN.json', ''   # 条件のファイルと、並べて動かすときの 1 本ごとの名前（asr-colab-slots.yml が書き込む）
URL, BRANCH = 'https://github.com/ichirocc/ColabMagi.git', 'claude/project-thread-eqbu74'
TOP = '/content'
CODE, PID, LOG = f'{TOP}/asr_code/ColabMagi', f'{TOP}/asr_runner.pid', f'{TOP}/asr_runner.log'
SAVED = f'{TOP}/asr_saved'   # 結果を保管場所へ戻し終えた印（asr/colab_asr.py が置く）
TICK_S, SAY_EVERY = 15, 20   # 15 秒ごとに見て、5 分ごとに 1 行


def conf() -> dict:
    with open(f'{CODE}/{RUN}', encoding='utf-8') as f:
        return json.load(f)


def program() -> str:
    """動かすもの（条件の program）。書いていなければ、ネパール語の学習。"""
    return conf().get('program', 'colab_asr.py')


def alive() -> bool:
    try:
        with open(PID) as f, open(f'/proc/{int(f.read())}/cmdline', 'rb') as g:
            return program().encode() in g.read()
    except (OSError, ValueError):
        return False


def where() -> str:
    """どこまで進んだか（記録のいちばん新しい目印から）。"""
    try:
        with open(LOG, encoding='utf-8', errors='replace') as f:
            got = re.findall(r'全体の ([\d.]+%)|(学習プロセス終了)|(Stage 3 \w+: (?:採用|不採用))|(保管場所へ戻しました)', f.read())
    except OSError:
        got = []
    if not got:
        return '準備'
    pct, ended, judged, _ = got[-1]
    return f'学習 {pct}' if pct else '判定' if ended else '書き出しと保存' if judged else '保存済み'


def start(hours: float) -> None:
    with open(PID, 'w') as f:
        f.write(str(subprocess.Popen(
            [sys.executable, '-u', f'{CODE}/asr/{program()}', 'run', '--max-hours', f'{hours:.2f}'], stdout=open(LOG, 'ab'), stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True, 
            env={**{k: v for k, v in os.environ.items() if not k.startswith('MAGI_')}, **conf().get('env', {}), **({'ASR_SLOT': SLOT} if SLOT else {})}).pid))
    time.sleep(3)   # 起動した直後は、まだプロセスの名前が読めないことがある


def main() -> None:
    e, t0 = os.environ, time.time()
    hours, again = float(e.get('MAGI_HOURS') or 0), e.get('MAGI_START') == '1'
    if again and not alive():
        for f in (LOG, SAVED):
            if os.path.exists(f):
                os.remove(f)
        subprocess.run(['rm', '-rf', CODE], check=True)
        subprocess.run(['git', 'clone', '-q', '-b', BRANCH, URL, CODE], check=True)
        if SHA:
            subprocess.run(['git', '-C', CODE, 'checkout', '-q', SHA], check=True)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'kaggle'], check=False)   # Colab 標準の版は古く、新しい形の鍵を読めない
        print('WATCH started', flush=True)
        start(hours)
    while time.time() - t0 < float(e.get('MAGI_WATCH_S', 19000)):
        for _ in range(SAY_EVERY):
            if not alive():
                break
            time.sleep(TICK_S)
        print(f'WATCH {where()} {(time.time() - t0) / 60:.0f} 分', flush=True)
        if alive():
            continue
        left = hours - (time.time() - t0) / 3600
        if os.path.exists(SAVED) or not again or left < 0.3:
            break
        again = False   # 保管場所へ戻せないまま終わった: 途中経過はこの Colab に残っているので、1 回だけ続きから動かす
        print('WATCH もう一度動かします（結果がまだ保存できていません）', flush=True)
        start(left)
    if not alive() and os.path.exists(LOG):   # 記録の終わりの部分。「WATCH」で始まらない行は公開の記録に出ず、暗号化した記録にだけ残る
        with open(LOG, encoding='utf-8', errors='replace') as f:
            text = f.read().replace('WATCH ', '')
        print('\n'.join(x[:300] for x in text[:-20000].splitlines() if any(w in x for w in ('コア', 'バッチ:', 'VRAM 測定', '📈', '🔎'))))   # 機械を使い切れたかを見る行は、始めから残す
        print(text[-20000:])
        print('WATCH', '結果は保管場所へ保存しました' if os.path.exists(SAVED) else '結果は保存できていません', flush=True)
    print('WATCH running' if alive() else 'WATCH finished', flush=True)


main()
