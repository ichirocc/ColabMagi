"""GitHub Actions から Colab を動かす（Google 公式の google-colab-cli。利用者の許可 = runner/colab_permit.py が要る）。

  python tools/colab_remote.py first   # tools/colab_remote.json の action: usage（使えるか確かめる）/ start（学習を始めて見守る）/ stop
  python tools/colab_remote.py watch   # 前の job の続きを見守る
  python tools/colab_remote.py stop    # Colab を返す

結果は GITHUB_OUTPUT の state（none / running / finished）。実行記録は公開なので、残りのユニットや接続先は出さず、暗号化した artifact で渡す。"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'runner')]
DIR = os.environ.get('COLAB_REMOTE_DIR', '/tmp/colab_remote')   # 接続の情報。次の job へは暗号化して渡す
NAME, WATCH_S, PAUSE_S = os.environ.get('COLAB_SESSION', 'magi-tr'), 19000, 90  # 2 台目は COLAB_SESSION=magi-tr-2 など、台ごとに別の名前


def conf() -> dict:
    with open(os.path.join(HERE, os.environ.get('COLAB_REMOTE_CONF', 'colab_remote.json')), encoding='utf-8') as f:  # 2 台目は colab_remote_2.json
        return json.load(f)


def output(state: str) -> int:
    print('state =', state)
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'], 'a') as f:
            f.write(f'state={state}\n')
    return 0


def cli(*a: str, keep: str = '') -> tuple:
    """公式の道具を動かす。画面には WATCH の行だけを出し、全文は keep に残す。戻り値 = (終了コード, 全文)。"""
    env = dict(os.environ, GOOGLE_APPLICATION_CREDENTIALS=f'{DIR}/adc.json')
    p = subprocess.Popen(['colab', '--auth=adc', '--config', f'{DIR}/sessions.json', *a], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', env=env)
    out = []
    for ln in p.stdout:
        out.append(ln)
        if ln.startswith('WATCH '):
            print(ln, end='', flush=True)
    rc, text = p.wait(), ''.join(out)
    if keep:
        with open(f'{DIR}/{keep}', 'a', encoding='utf-8') as f:
            f.write(text)
    if rc:
        print(f'⚠️ colab {a[0]} が終了コード {rc}: {why(text)}')
    return rc, text


def why(text: str) -> str:
    """失敗の理由のうち、公開の記録に出してよい部分（エラーの種類と番号だけ）。"""
    got = re.findall(r'\b(?:[A-Z]\w*(?:Error|Exception)|HTTP \d{3}|[45]\d\d (?:Client|Server) Error|status[ =]\d{3}|unsupported value|Allocation refused|invalid_\w+)', text)
    return ' / '.join(dict.fromkeys(got)) or '（詳細は暗号化した記録）'


def hourly(text: str) -> float:
    """「usage」の答えから、1 時間に減るユニット（つながっている Colab 全部の合計）。"""
    m = re.search(r'Usage rate: ([\d.]+)', text)
    return float(m[1]) if m else 0.0


def cell(start: bool, hours: float = 8.0, waited: float = 0.0) -> int:
    e = os.environ
    a = ['exec', '-s', NAME, '-f', os.path.join(HERE, 'colab_cell.py'), '--timeout', '0', '--env', f'MAGI_WATCH_S={WATCH_S - waited:.0f}', '--env', f'MAGI_START={int(start)}']
    if start:
        a += ['--env', f"KAGGLE_API_TOKEN={e['KAGGLE_API_TOKEN']}", '--env', f"KAGGLE_USERNAME={e['KAGGLE_USERNAME']}", '--env', f"MAGI_STAGES={conf().get('stages', 'cpo,loop,gate')}",
              '--env', f'MAGI_HOURS={hours:.2f}']
        if share := e.get('COLAB_SHARE') or conf().get('share'):  # 計画を何台かで分ける（runner/lab_share.py）。例 0/2・1/2
            a += ['--env', f'TPU_SHARE={share}']
    rc, text = cli(*a, keep='exec.log')
    last = ([ln for ln in text.splitlines() if ln.startswith('WATCH ')] or [''])[-1]
    return output('finished' if last == 'WATCH finished' else 'running' if last else 'lost')


def first() -> int:
    import colab_permit
    c = conf()
    os.makedirs(DIR, exist_ok=True)
    if colab_permit.main(['restore', f'{DIR}/adc.json']):
        return output('none')
    rc, text = cli('usage', keep='usage.txt')
    if c['action'] == 'usage' or rc:
        print('✅ 許可は使えます' if not rc else '❌ 許可が使えません')
        return output('none') or rc
    if c['action'] == 'stop':
        return output('finished')
    import colab_lock
    lock = colab_lock.read(strict=True)
    if colab_lock.is_held(lock):
        print('⛔ ほかの Colab が動いています:', colab_lock.describe(lock).split('/')[0])
        return output('none')
    t0 = time.time()
    while True:
        for kind in c.get('machines') or ['--gpu A100 --high-mem', '--gpu A100']:   # 上から順に、取れたもので動かす
            if cli('new', '-s', NAME, *kind.split(), keep='new.log')[0] == 0:
                mine = hourly(cli('usage', keep='usage.txt')[1]) - hourly(text)   # 利用者がつないだままの分は数えない
                hours = min(c.get('max_hours', 8), c['max_units'] / mine if c.get('max_units') and mine > 0 else 99)
                print(f'✅ Colab を取りました: {kind}（長くて {hours:.1f} 時間）')
                return cell(True, hours, time.time() - t0)   # 待った分だけ見守りを短くする（1 つの job は 6 時間まで）
        if time.time() - t0 > 60 * c.get('wait_min', 0):
            return output('none') or 1
        print(f'どの機械も空いていません。待ちます（{(time.time() - t0) / 60:.0f} 分たちました）', flush=True)
        time.sleep(PAUSE_S)


def main(argv: list) -> int:
    if argv[:1] == ['first']:
        return first()
    if argv[:1] == ['watch']:
        return cell(False)
    if argv[:1] == ['stop']:
        cli('stop', '-s', NAME, keep='stop.log')
        cli('usage', keep='usage_after.txt')
        rc, text = cli('sessions', keep='stop.log')
        print('残っている Colab:', len(re.findall(r'^\[[^\]]+\] .*Hardware', text, re.M)))
        return rc
    print(__doc__)
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
