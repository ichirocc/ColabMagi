"""高精度で訳すモード: アプリと同じサーバー側の道を、本物の Colab で 1 回通して確かめる（画面なし）。

  python asr/colab_bigtr_live.py run --max-hours 0.5     # Colab の中で（asr/colab_cell.py が asr/colab_runs/<名前>.json の program を見て呼ぶ）
  python asr/colab_bigtr_live.py run --max-hours 0.1 --fake   # 机上の試し（偽の係。GPU も Colab も要らない）

動かすのは本番のノートブック（notebooks/bigtr.ipynb）のセルそのもの。ページの橋だけを偽の受け口に替え、アプリと同じ合図を同じ順に送る:
  様子 → 一覧 → 準備（道具を入れる・落とす・読み込む・自己試験）→ 1 文ずつ訳す → 自己試験 → 止める。
モデルは BIGTR_MODEL（利用者が選んだもの。無ければ何もしない＝勝手に選ばない）。訳すのは作り物の文（bigtr/own.tsv、公開）だけ。
道具を入れるのに失敗した・読み込めなかったときは、別の置き場（venv）に入れ直して 1 回だけやり直す（どちらで動くかを 1 回で知る）。
結果は「RESULT 」で始まる 1 行（段ごとの秒数・失敗の種類・記録の末尾）。公開の記録には出ない（暗号化した記録だけ）。
機械を返すのはワークフロー（Colab を返す）。ここからは返さない（MAGI_KEEP=1。受け口の外からは返せないため）。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(HERE)
SAVED = '/content/asr_saved'   # asr/colab_cell.py が見る「終わった」印（無いと同じ仕事がもう一度走り、ユニットを 2 倍使う）
TAIL = 2500                    # 失敗のときに残す記録の末尾の字数


def say(*a) -> None:
    print(*a, flush=True)


def sh(cmd: list, timeout=30) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return f'{type(e).__name__}'


def machine() -> dict:
    """機械の様子（GPU・ドライバー・置き場・入っている版）。失敗の理由を読むための手がかり。"""
    out = {'gpu': sh(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,driver_version', '--format=csv,noheader']),
           'py': sys.version.split()[0], 'cores': os.cpu_count()}
    head = sh(['nvidia-smi'])
    out['cuda'] = head.split('CUDA Version:')[1].split()[0] if 'CUDA Version:' in head else None
    try:
        out['disk_free_gb'] = int(shutil.disk_usage('/content' if os.path.isdir('/content') else '/').free / 1e9)
        with open('/proc/meminfo') as f:
            out['ram_gb'] = round(int(f.readline().split()[1]) / 1e6, 1)
    except OSError:
        pass
    out['torch'] = sh([sys.executable, '-c', 'import torch; print(torch.__version__, torch.version.cuda)'], 120)[-60:]
    out['uv'] = sh(['uv', '--version'])[:40]
    out['pip'] = sh([sys.executable, '-m', 'pip', '--version'])[:40]
    return out


def gpu_used() -> str:
    return sh(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'])


def tail(path: str, n=TAIL) -> str:
    try:
        with open(path, 'rb') as f:
            f.seek(max(0, os.path.getsize(path) - n))
            return f.read().decode('utf-8', 'replace')
    except OSError:
        return ''


def open_cell(work: str, fake) -> dict:
    """本番のノートブックのセルを、偽の受け口で動かす。返り = セルの中の名前（mid, engine, magi ...）。"""
    reg = {}
    colab = types.ModuleType('google.colab')
    colab.output = types.SimpleNamespace(register_callback=lambda n, f: reg.__setitem__(n, f))
    colab.runtime = types.SimpleNamespace(unassign=lambda: None)
    sys.modules['google.colab'] = colab          # google そのものは替えない（ほかの google.* を壊さない）
    if 'google' not in sys.modules:
        try:
            import google  # noqa: F401
        except ImportError:
            sys.modules['google'] = types.ModuleType('google')
    disp = types.ModuleType('IPython.display')
    disp.JSON, disp.HTML, disp.display = (lambda d: d), (lambda s: s), (lambda *a: None)
    sys.modules['IPython.display'] = disp
    if 'IPython' not in sys.modules:
        sys.modules['IPython'] = types.ModuleType('IPython')
    with open(f'{TOP}/notebooks/bigtr.ipynb', encoding='utf-8') as f:
        cell = ''.join(json.load(f)['cells'][0]['source'])
    os.environ.update(MAGI_LOCAL=TOP, MAGI_KEEP='1', MAGI_WORK=work)
    g = {'__name__': 'cell'}
    if fake is not None:
        g['MAGI_ENGINE'] = fake
    exec(compile(cell, 'cell', 'exec'), g)
    g['_reg'] = reg
    return g


class Talk:
    """アプリの代わりに合図を送る。番号の付け方も出荷済みのアプリと同じ（u-N、c-N）。"""

    def __init__(self, g):
        self.magi, self.n = g['_reg']['magi'], 0

    def call(self, path, body=None):
        return self.magi(json.dumps({'path': path, 'body': dict(body or {}, v=1), 'client': 'r'}))

    def cmd(self, name, args=None, by='app'):
        self.n += 1
        return self.call('/cmd', {'req': f'c-{self.n}', 'cmd': name, 'args': args or {}, 'by': by})


def prepare(talk: Talk, model: str, deadline: float, tick=2.0) -> dict:
    """準備の合図を送り、使えるようになるか失敗するまで様子を聞く。段ごとの秒数と、残りの目安の当たり具合を残す。"""
    r = talk.cmd('prepare', {'model': model}, by='user')
    out = {'reply': {k: r.get(k) for k in ('state', 'error', 'phase', 'job', 'gpu_gb') if k in r}, 'steps': [], 'eta': []}
    if r.get('error'):
        return out
    t0, last, said = time.time(), None, 0.0
    while True:
        h = talk.call('/health')
        now = time.time() - t0
        key = (h.get('phase'), h.get('step'))
        if key != last:
            out['steps'].append([round(now, 1), key[0], key[1], h.get('progress')])
            say(f'  {now:6.1f} 秒 {key[0]} {key[1] or ""} {h.get("progress", "")}')
            last = key
        if 'eta_s' in h and now - said >= 10 and len(out['eta']) < 80:   # 目安の当たり具合: [そのときの秒, 段, 進み, 言った残り]
            out['eta'].append([round(now), h.get('step'), h.get('progress'), h['eta_s']])
            said = now
        if h.get('ready') or h.get('phase') in ('error', 'stopped', 'idle'):
            out['end'] = {'phase': h.get('phase'), 'error_kind': h.get('error_kind'), 'seconds': round(now, 1)}
            return out
        if time.time() > deadline:
            out['end'] = {'phase': h.get('phase'), 'step': h.get('step'), 'seconds': round(now, 1), 'timeout': True}
            return out
        time.sleep(tick)


def durations(steps: list, end_s: float) -> dict:
    """段ごとの長さ（秒）。同じ段が 2 度出たら足す。"""
    out = {}
    for (t, phase, step, _), nxt in zip(steps, steps[1:] + [[end_s]]):
        name = step or phase
        out[name] = round(out.get(name, 0) + nxt[0] - t, 1)
    return out


def translate(talk: Talk, rows: list, deadline: float) -> dict:
    """アプリと同じく 1 文ずつ送り、返るまでの時間を測る。文は作り物だけなので、訳も記録に残す（公開の記録には出ない）。"""
    ms, errs, shown = [], {}, []
    for i, (name, src, tgt, text) in enumerate(rows):
        if time.time() > deadline:
            break
        t1 = time.time()
        r = talk.call('/translate', {'id': f'u-{i + 1}', 'src': src, 'tgt': tgt, 'text': text})
        dt = round((time.time() - t1) * 1000)
        if r.get('error'):
            errs[r['error']] = errs.get(r['error'], 0) + 1
            continue
        ms.append(dt)
        shown.append(f'{name} {src}>{tgt} {dt} ms {len(text)} 字 | {r.get("text", "")[:120]}')
    for line in shown:
        say('  ' + line)
    if not ms:
        return {'n': 0, 'errors': errs}
    rest = sorted(ms[1:]) or ms
    return {'n': len(ms), 'errors': errs, 'first_ms': ms[0], 'median_ms': rest[len(rest) // 2], 'max_ms': max(rest)}


def venv_engine(work: str, engine, budget_s: float) -> dict:
    """訳す道具を、別の置き場（venv）に入れる。機械に元からある版と混ざらないので、版の食い違いで動かないときの逃げ道。
    uv があれば uv で（速い）、無ければ venv + pip。入ったら、係がその置き場の python で vLLM を動かすようにする。"""
    env = f'{work}/venv'
    py = f'{env}/bin/python'
    t0 = time.time()
    out = {'how': 'uv' if shutil.which('uv') else 'pip'}
    log = open(f'{work}/venv.log', 'ab')
    try:
        if out['how'] == 'uv':
            steps = [['uv', 'venv', '--python', sys.executable, env],
                     ['uv', 'pip', 'install', '--python', py, os.environ.get('BIGTR_VLLM', 'vllm'), 'numba']]
        else:
            steps = [[sys.executable, '-m', 'venv', env],
                     [py, '-m', 'pip', 'install', '-q', os.environ.get('BIGTR_VLLM', 'vllm'), 'numba']]
        for c in steps:
            rc = subprocess.run(c, stdout=log, stderr=subprocess.STDOUT, timeout=max(30, budget_s - (time.time() - t0))).returncode
            if rc:
                out.update(ok=False, rc=rc, at=c[1] if c[0] == 'uv' else c[2])
                break
        else:
            out['ok'] = True
    except Exception as e:  # noqa: BLE001
        out.update(ok=False, kind=type(e).__name__)
    out['seconds'] = round(time.time() - t0, 1)
    if out['ok']:
        out['versions'] = sh([py, '-c', 'import vllm, torch; print(vllm.__version__, torch.__version__, torch.cuda.is_available())'], 180)[-80:]
        engine.py = py                           # engine_vllm.VllmEngine._spawn はこの python を使う
        sys.modules.setdefault('vllm', types.ModuleType('vllm'))   # セルの「入っているか」の確かめを通す（この道では機械の側に入れ直さない）
    else:
        out['log'] = tail(f'{work}/venv.log')
    return out


def run(hours: float, fake=None, work=None, venv=venv_engine) -> dict:
    t_start = time.time()
    deadline = t_start + hours * 3600 - (0 if fake is not None else 360)   # 残りの 6 分は、止めて記録を書き、機械を返すための時間（上限を守るのはこのプログラム）
    model = os.environ.get('BIGTR_MODEL', '')
    work = work or os.environ.get('MAGI_WORK') or '/content/bigtr'
    os.makedirs(work, exist_ok=True)
    out = {'model': model, 'ok': False}
    if not model:
        out['why'] = 'no_model'                  # モデルは利用者が選ぶ。書いていなければ何もしない
        return out
    if fake is None:
        out['machine'] = machine()
        say('機械 ' + json.dumps(out['machine'], ensure_ascii=False))
    g = open_cell(work, fake)
    talk, engine = Talk(g), g['engine']
    h = talk.call('/health')
    out['first'] = {k: h.get(k) for k in ('phase', 'ready', 'gpu_gb', 'boot') if k in h}
    lst = talk.cmd('models').get('models') or []
    out['models'] = {m['id']: [m.get('fits'), m.get('downloaded')] for m in lst}
    say(f'様子 {out["first"]}、一覧 {len(lst)} 個')
    if model not in out['models']:
        out['why'] = 'unknown_model'
        return out
    tries = []
    for how in ('system', 'venv'):               # 1 回目 = 出荷しているノートブックのまま。だめなら別の置き場に入れ直して 1 回だけ
        if how == 'venv':
            left = deadline - time.time()
            if left < 420:
                say(f'残り {left:.0f} 秒なので、入れ直しはしません')
                break
            v = venv(work, engine, min(600, left - 300))
            say('別の置き場 ' + json.dumps({k: v[k] for k in v if k != 'log'}, ensure_ascii=False))
            out['venv'] = v
            if not v['ok']:
                break
        say(f'準備（{how}）')
        p = prepare(talk, model, deadline)
        p['how'] = how
        p['durations'] = durations(p['steps'], (p.get('end') or {}).get('seconds', 0))
        end = p.get('end') or {}
        if end.get('phase') != 'ready':
            d = engine.diag(TAIL) if hasattr(engine, 'diag') else {}
            if how != 'system':
                d.pop('pip.log', None)           # 2 回目は機械の側に入れ直していない。同じ記録を 2 度持たない（記録の長さに限りがある）
            p['diag'] = d                        # 記録の末尾は RESULT の中だけに置く
            say(f'準備は失敗（{end.get("error_kind") or p["reply"].get("error") or end}）')
        tries.append(p)
        if end.get('phase') == 'ready' or p['reply'].get('error') or end.get('timeout') or end.get('error_kind') == 'oom':
            break                                # 載らない・時間切れ・記憶不足は、入れ直しても変わらない
    out['tries'] = tries
    ready = bool(tries) and (tries[-1].get('end') or {}).get('phase') == 'ready'
    if ready:
        if fake is None:
            out['gpu_ready'] = gpu_used()
            out['hf_gb'] = round(sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(f'{work}/hf') for f in fs
                                     if not os.path.islink(os.path.join(d, f))) / 1e9, 2)
        with open(f'{TOP}/bigtr/own.tsv', encoding='utf-8') as f:
            rows = [tuple(ln.rstrip('\n').split('\t')[:4]) for ln in f if ln.strip()]
        out['translate'] = translate(talk, rows, deadline)
        say('訳 ' + json.dumps(out['translate'], ensure_ascii=False))
        st = talk.cmd('selftest')
        out['selftest'] = {k: st.get(k) for k in ('ok', 'n', 'empty', 'bad_digits', 'error') if k in st}
        s = talk.cmd('status')
        out['status'] = {k: s.get(k) for k in ('phase', 'used_min', 'gpu_gb', 'window', 'queue') if k in s}
        out['status']['stop_in_s'] = int(min(s.get('stop_at', 0), s.get('idle_stop_at', 0)) - time.time())
        out['status']['model'] = (s.get('model') or {}).get('id')
        out['rate'] = (s.get('st') or {}).get('rate')
        out['ok'] = out['translate']['n'] > 0 and not out['translate']['errors'] and bool(out['selftest'].get('ok'))
    t1 = time.time()
    r = talk.cmd('stop', {'mode': 'now'}, by='user')
    out['stop'] = {k: r.get(k) for k in ('state', 'bye', 'used_min', 'error') if k in r}
    stopped = g['STOPPED']
    while not stopped.get('at') and time.time() - t1 < 40:   # 見張りが GPU を降ろし始めるまで
        time.sleep(0.5)
    proc_gone = False
    while time.time() - t1 < 60:
        if getattr(engine, 'proc', None) is None:
            proc_gone = True
            break
        time.sleep(0.5)
    out['stop']['unload_s'] = round(time.time() - t1, 1)
    out['stop']['engine_gone'] = proc_gone
    out['stop']['after'] = talk.call('/health').get('phase')
    if fake is None:
        time.sleep(3)
        out['gpu_after'] = gpu_used()
    out['total_s'] = round(time.time() - t_start)
    return out


class FakeEngine:
    """机上の試し用の偽の係（道具を入れる・落とす・読み込むのふりをする）。fail = 'load' なら 1 回目の読み込みで失敗する。"""

    def __init__(self, fail=''):
        self.fail, self.proc, self.py, self.loads = fail, None, None, 0

    def download(self, m, progress):
        progress('install', 0); time.sleep(0.2)
        for p in (10, 60, 99):
            progress('download', p); time.sleep(0.1)

    def load(self, m, progress):
        self.loads += 1
        progress('load', 5); time.sleep(0.2)
        if self.fail == 'load' and self.loads == 1:
            raise RuntimeError('vllm exited')
        if self.fail == 'oom':
            raise MemoryError()
        self.proc = object()

    def translate_batch(self, items):
        return [{'ne': 'नमस्ते ', 'ja': 'はい。', 'vi': 'Vâng '}[t] + str(len(x)) for s, t, x, e in items]

    def unload(self):
        self.proc = None

    def diag(self, n=1500):
        return {'vllm.log': 'made-up tail'}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('--max-hours', type=float, required=True)
    ap.add_argument('--fake', action='store_true')
    a = ap.parse_args()
    out = {'ok': False}
    try:
        if a.fake:
            import tempfile
            os.environ.setdefault('MAGI_VRAM_GB', '24')
            out = run(a.max_hours, FakeEngine(os.environ.get('BIGTR_FAKE_FAIL', '')), tempfile.mkdtemp(),
                      venv=lambda work, engine, budget: {'ok': True, 'how': 'fake', 'seconds': 0})
        else:
            out = run(a.max_hours)
    except Exception as e:  # noqa: BLE001
        import traceback
        out.update(crash=type(e).__name__, trace=traceback.format_exc()[-1500:])
    finally:
        say('RESULT ' + json.dumps(out, ensure_ascii=False))
        if not a.fake:
            open(SAVED, 'w').close()             # 失敗でも書く（無いと、同じ仕事がもう一度走る）
            say('保管場所へ戻しました')           # asr/colab_cell.py の「どこまで進んだか」が読む目印
    return 0


if __name__ == '__main__':
    sys.exit(main())
