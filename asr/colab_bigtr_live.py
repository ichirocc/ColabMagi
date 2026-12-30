"""高精度で訳すモード: アプリと同じサーバー側の道を、本物の Colab で 1 回通して確かめる（画面なし）。

  python asr/colab_bigtr_live.py run --max-hours 0.5     # Colab の中で（asr/colab_cell.py が asr/colab_runs/<名前>.json の program を見て呼ぶ）
  python asr/colab_bigtr_live.py run --max-hours 0.1 --fake   # 机上の試し（偽の係。GPU も Colab も要らない）

動かすのは本番のノートブック（notebooks/bigtr.ipynb）のセルそのもの。ページの橋だけを偽の受け口に替え、アプリと同じ合図を同じ順に送る:
  様子 → 一覧 → 準備（道具を入れる・落とす・読み込む・自己試験）→ 1 文ずつ訳す → 自己試験 → 止める。
モデルは BIGTR_MODEL（利用者が選んだもの。無ければ何もしない＝勝手に選ばない）。来た機械にそれが載らないときだけ、BIGTR_MODEL_SMALL（これも利用者が決めたもの）で通す。
その回に限り、BIGTR_ALSO のモデルが同じ機械で読み込めるかも、時間があれば見る（一覧の「載る」が正しいかの確かめ）。訳すのは作り物の文（bigtr/own.tsv、公開）だけ。
道具を入れるのに失敗した・読み込めなかったときは、別の置き場（venv）に入れ直して 1 回だけやり直す（どちらで動くかを 1 回で知る）。
BIGTR_PLAN=fast のときは、速い道（道具を別の置き場へ入れながらモデルを落とす）で通し、BIGTR_VARIANTS（again, eager）の読み込みも同じ機械で測る。
結果は「RESULT 」で始まる 1 行（段ごとの秒数・失敗の種類・記録の末尾）。公開の記録には出ない（暗号化した記録だけ）。
llama.cpp で動かすモデル（一覧の engine が "llama"）では、vLLM を入れ直す道は通さない（道具が違う）。GPU に載った量を結果に残す。
BIGTR_OWN=<bigtr/ の中のファイル名> のときは、1 回目のあと、同じ機械で、道具の決まり（bigtr/llama_bin.json）をそのファイルの中身に替えて、もう 1 度通す。
替えるのはその機械の中の控えだけ: 本番に出す前の道具を、枝の中身を変えずに試すため。動かなければ元へ戻してから、終わり方の確かめへ進む。
機械を返すのはワークフロー（Colab を返す）。通しの間は、ここからは返さない（MAGI_KEEP=1）。
BIGTR_END=1 のときは、結果を書き終えてから、本番の終わり方だけをもう 1 度通す（end。MAGI_KEEP を付けない）: 準備 → 訳す → 止める合図 →
ノートブックが機械を返す頼みを出す → 機械が消える。消えたかは、ワークフローの側で見る（asr/colab_slots.py hold。条件の hold_s）。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(HERE)
SAVED = '/content/asr_saved'   # asr/colab_cell.py が見る「終わった」印（無いと同じ仕事がもう一度走り、ユニットを 2 倍使う）
END_LOG = '/content/bigtr_end.log'   # 本番の終わり方（end）の記録。機械が返れば消える。返らなかったときだけ、asr/colab_slots.py hold が読む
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
           'py': sys.version.split()[0], 'cores': os.cpu_count(), 'tbe': bool(os.environ.get('TBE_RUNTIME_ADDR'))}   # tbe = 機械を返す頼みの送り先が分かるか
    out['cap'] = sh(['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'])
    out['libc'] = platform.libc_ver()[1]
    out['cuda_libs'] = sorted({os.path.realpath(f) for f in glob.glob('/usr/local/cuda*/lib64/libcudart.so.*')})[:4]   # 組み立てた道具が使う部品が、機械にあるか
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


def open_cell(work: str, fake, keep=True) -> dict:
    """本番のノートブックのセルを、偽の受け口で動かす。返り = セルの中の名前（mid, engine, magi ...）。keep=False なら、止めたあと機械を返す（本番どおり）。"""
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
    if 'IPython' not in sys.modules:
        try:
            import IPython  # noqa: F401         # 本物があれば本物（中身の無い代わりを置くと、ほかの道具が IPython を調べるときに困る）
        except ImportError:
            sys.modules['IPython'] = types.ModuleType('IPython')
    sys.modules['IPython.display'] = disp        # 画面に出す所だけを替える
    with open(f'{TOP}/notebooks/bigtr.ipynb', encoding='utf-8') as f:
        cell = ''.join(json.load(f)['cells'][0]['source'])
    os.environ.update(MAGI_LOCAL=TOP, MAGI_WORK=work, MAGI_KEEP='1' if keep else '')
    g = {'__name__': 'cell'}
    if fake is not None:
        g['MAGI_ENGINE'] = fake
        g['MAGI_RELEASE'] = lambda: 200          # 机上の試し: 機械を返す頼みは、受け付けられたことにする（本物の管理係へは送らない）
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
    out = {'reply': {k: r.get(k) for k in ('state', 'error', 'phase', 'job', 'gpu_gb', 'why') if k in r}, 'steps': [], 'eta': []}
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


def venv_engine(work: str, budget_s: float) -> dict:
    """訳す道具を、別の置き場（venv）に入れる（入れ方は係の部品 engine_vllm.make_env と同じもの）。入った版と大きさも残す。"""
    sys.path.insert(0, f'{TOP}/bigtr')
    import engine_vllm
    out = engine_vllm.make_env(work, os.environ.get('BIGTR_VLLM', 'vllm==0.36.0'), budget_s)
    if out['ok']:
        out['versions'] = sh([out['py'], '-c', 'import vllm, torch; print(vllm.__version__, torch.__version__, torch.cuda.is_available())'], 180)[-80:]
        out['gb'] = round(sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(f'{work}/venv') for f in fs
                              if not os.path.islink(os.path.join(d, f))) / 1e9, 1)
    else:
        out['log'] = tail(f'{work}/venv.log')
    return out


def listed(model: str) -> dict:
    """一覧（bigtr/models.json）の、このモデルの行。"""
    with open(f'{TOP}/bigtr/models.json', encoding='utf-8') as f:
        return {m['id']: m for m in json.load(f)['models']}.get(model, {})


def swap_tool(name: str, top=None):
    """この機械の中の控えだけ、道具の決まり（bigtr/llama_bin.json）を bigtr/<name> の中身に替える。返り = 元へ戻す関数。"""
    path, new = f'{top or TOP}/bigtr/llama_bin.json', f'{top or TOP}/bigtr/{os.path.basename(name)}'
    with open(path, 'rb') as f:
        old = f.read()
    shutil.copyfile(new, path)

    def back():
        with open(path, 'wb') as f:
            f.write(old)
    return back


def is_llama(engine, model: str) -> bool:
    """llama.cpp で動かすモデルか（一覧の engine）。このモデルでは、vLLM を別の置き場に入れ直しても何も変わらない。"""
    return (getattr(engine, 'specs', None) or {}).get(model, {}).get('engine') == 'llama'


def llama_facts(engine) -> dict:
    """llama.cpp の動き: 道具の版と種類、GPU で増えた記憶（MB）、載せた層の数、読み込みを軽くしてやり直したか。"""
    d = engine.diag(400) if hasattr(engine, 'diag') else {}
    return {k: d[k] for k in ('llama', 'fell', 'gpu_mb', 'offload', 'retried', 'why') if k in d}


def use_venv(engine, v: dict) -> None:
    """係に、別の置き場の python で vLLM を動かさせる（engine_vllm.VllmEngine._spawn が engine.py を見る）。"""
    engine.py = v.get('py')                      # セルの係は、py があれば機械の側に入れ直さない


def one_pass(talk: Talk, engine, model: str, deadline: float, how: str, rows: list, real: bool) -> dict:
    """準備してから訳すまでの 1 回分。how = system（出荷しているノートブックのまま）/ venv（別の置き場の道具で）。"""
    say(f'準備（{how}）')
    p = prepare(talk, model, deadline)
    p['how'] = how
    end = p.get('end') or {}
    p['durations'] = durations(p['steps'], end.get('seconds', 0))
    if hasattr(engine, 'marks') and not p['reply'].get('error'):
        p['marks'] = engine.marks()              # 起動の記録の中で、3 秒以上あいた所の前後（どの段が長いか）
    if end.get('phase') != 'ready':
        d = engine.diag(TAIL) if hasattr(engine, 'diag') else {}
        if how != 'system':
            d.pop('pip.log', None)               # 機械の側に入れ直していない回は、同じ記録を 2 度持たない（記録の長さに限りがある）
        p['diag'] = d                            # 記録の末尾は RESULT の中だけに置く
        say(f'準備は失敗（{end.get("error_kind") or p["reply"].get("error") or end}）')
        return p
    if real:
        p['gpu_ready'] = gpu_used()
    if is_llama(engine, model):
        p['llama'] = llama_facts(engine)
    p['translate'] = translate(talk, rows, deadline)
    say('訳 ' + json.dumps(p['translate'], ensure_ascii=False))
    st = talk.cmd('selftest')
    p['selftest'] = {k: st.get(k) for k in ('ok', 'n', 'empty', 'bad_digits', 'error') if k in st}
    s = talk.cmd('status')
    p['status'] = {k: s.get(k) for k in ('phase', 'used_min', 'gpu_gb', 'window', 'queue') if k in s}
    p['status']['stop_in_s'] = int(min(s.get('stop_at', 0), s.get('idle_stop_at', 0)) - time.time())
    p['status']['model'] = (s.get('model') or {}).get('id')
    p['ok'] = p['translate']['n'] > 0 and not p['translate']['errors'] and bool(p['selftest'].get('ok'))
    return p


def stop(talk: Talk, g: dict, engine, real: bool) -> dict:
    """止める合図を送り、GPU が空くまでを見る（機械を返すのはワークフロー）。"""
    t1 = time.time()
    r = talk.cmd('stop', {'mode': 'now'}, by='user')
    out = {k: r.get(k) for k in ('state', 'bye', 'used_min', 'error') if k in r}
    while not g['STOPPED'].get('at') and time.time() - t1 < 40:   # 見張りが GPU を降ろし始めるまで
        time.sleep(0.2)
    while getattr(engine, 'proc', None) is not None and time.time() - t1 < 60:
        time.sleep(0.2)
    out['unload_s'] = round(time.time() - t1, 1)
    out['engine_gone'] = getattr(engine, 'proc', None) is None
    out['after'] = talk.call('/health').get('phase')
    if real:
        time.sleep(3)
        out['gpu_after'] = gpu_used()
    return out


def retryable(p: dict) -> bool:
    """別の置き場に入れ直せば変わり得る失敗か。載らない・時間切れ・記憶不足は、入れ直しても変わらない。"""
    end = p.get('end') or {}
    return not (p['reply'].get('error') or end.get('timeout') or end.get('error_kind') == 'oom')


def run(hours: float, fake=None, work=None, venv=venv_engine) -> dict:
    t_start = time.time()
    real = fake is None
    model = os.environ.get('BIGTR_MODEL', '')
    spare = 180 if listed(model).get('engine') == 'llama' else 360   # 止めて記録を書き、機械を返すための時間（上限を守るのはこのプログラム。llama.cpp は数秒で止まる）
    deadline = t_start + hours * 3600 - (spare if real else 0)
    work = work or os.environ.get('MAGI_WORK') or '/content/bigtr'
    os.makedirs(work, exist_ok=True)
    out = {'model': model, 'ok': False}
    if not model:
        out['why'] = 'no_model'                  # モデルは利用者が選ぶ。書いていなければ何もしない
        return out
    if real:
        out['machine'] = machine()
        say('機械 ' + json.dumps(out['machine'], ensure_ascii=False))
    with open(f'{TOP}/bigtr/own.tsv', encoding='utf-8') as f:
        rows = [tuple(ln.rstrip('\n').split('\t')[:4]) for ln in f if ln.strip()]
    fast = os.environ.get('BIGTR_PLAN') == 'fast'
    if fast:
        os.environ['MAGI_FAST'] = '1'            # ノートブックの速い道（道具を別の置き場へ入れながら、モデルを落とす）を通す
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
    small = os.environ.get('BIGTR_MODEL_SMALL', '')
    if out['models'][model][0] is False and (out['models'].get(small) or [False])[0]:
        out['asked'], out['model'], model = model, small, small   # 来た機械に載らない: 利用者が決めてある小さい方で、同じ道を通す
        say(f'{out["asked"]} はこの機械に載らないので、{model} で確かめます')

    def install(left_min: float):
        left = deadline - time.time()
        if left < left_min:
            say(f'残り {left:.0f} 秒なので、別の置き場には入れません')
            return None
        v = venv(work, min(600, left - 300))
        say('別の置き場 ' + json.dumps({k: v[k] for k in v if k != 'log'}, ensure_ascii=False))
        out['venv'] = v
        return v if v.get('ok') else None

    # 1 回目 = 出荷しているノートブックのまま（機械の側に道具を入れる）。速い道の確かめでは、その道で
    p1 = one_pass(talk, engine, model, deadline, 'fast' if fast else 'system', rows, real)
    out['tries'] = [p1]
    if fast:
        out['env'] = {k: v for k, v in (getattr(engine, '_env', None) or {}).items() if k != 'py'}
    llama = is_llama(engine, model)
    if p1.get('ok') is None and retryable(p1) and not fast and not llama:   # 読み込めなかった: 別の置き場に入れ直して、同じ仲立ちで 1 回だけやり直す
        v = install(420)
        if v:
            use_venv(engine, v)
            out['tries'].append(one_pass(talk, engine, model, deadline, 'venv', rows, real))
    if real and p1.get('ok') is not None:
        out['hf_gb'] = round(sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(f'{work}/hf') for f in fs
                                 if not os.path.islink(os.path.join(d, f))) / 1e9, 2)
    out['stop'] = stop(talk, g, engine, real)
    own = os.environ.get('BIGTR_OWN', '')
    if own and llama and not p1['reply'].get('error'):
        if deadline - time.time() < 150:
            say(f'残り {deadline - time.time():.0f} 秒なので、組み立てた道具は試しません')
        else:
            back = swap_tool(own) if real else lambda: None
            g = open_cell(work, fake)            # ▶ の押し直しと同じ形。モデルは機械に残っているので、道具を落として読み込むだけ
            talk, engine = Talk(g), g['engine']
            out['own'] = one_pass(talk, engine, model, deadline, 'own', rows[:8], real)
            out['stop_own'] = stop(talk, g, engine, real)
            if not out['own'].get('ok') or (out['own'].get('llama') or {}).get('fell'):
                back()                           # 動かなかった: 終わり方の確かめは、いまの本番の道具で通す
    if fast:                                     # 速い道: 同じ機械で ▶ を押し直した形の読み込みを、条件を替えて測る（again = そのまま、eager = 先の作り込みをしない）
        out['stops'] = []
        for v in [x for x in os.environ.get('BIGTR_VARIANTS', '').split(',') if x and p1.get('ok')]:
            if deadline - time.time() < 330:
                say(f'残り {deadline - time.time():.0f} 秒なので、{v} は測りません')
                break
            g = open_cell(work, fake)
            talk, engine = Talk(g), g['engine']
            if v == 'eager' and hasattr(engine, 'specs'):
                engine.specs[model] = dict(engine.specs[model], vllm=dict(engine.specs[model].get('vllm') or {}, enforce_eager=True))
            out['tries'].append(one_pass(talk, engine, model, deadline, v, rows, real))
            out['stops'].append(stop(talk, g, engine, real))
        out['ok'] = bool(p1.get('ok'))
        out['ok_any'] = any(t.get('ok') for t in out['tries'])
        out['total_s'] = round(time.time() - t_start)
        return out
    also = os.environ.get('BIGTR_ALSO', '')
    if p1.get('ok') and 'asked' in out and also != model and (out['models'].get(also) or [False])[0] and deadline - time.time() > 420:
        # 小さい機械が来た回だけ: 一覧が「載る」と言うもう 1 つのモデルが、この機械で本当に読み込めるかを見る（▶ の押し直しと同じ形で）
        g = open_cell(work, fake)
        talk, engine = Talk(g), g['engine']
        out['also'] = dict(one_pass(talk, engine, also, deadline, 'also', rows[:4], real), model=also)
        out['stop_also'] = stop(talk, g, engine, real)
    if p1.get('ok') and not llama:               # 動いた: 別の置き場の道（入れる速さ、2 回目の読み込み、▶ の押し直し）も、時間があれば確かめる
        v = install(480)
        if v:
            g = open_cell(work, fake)            # 止めたあとの ▶ の押し直しと同じ（新しい仲立ち。落とした物は機械に残っている）
            talk, engine = Talk(g), g['engine']
            use_venv(engine, v)
            out['tries'].append(one_pass(talk, engine, model, deadline, 'venv', rows[:4], real))
            out['stop2'] = stop(talk, g, engine, real)
    out['ok'] = bool(out['tries'][0].get('ok'))
    out['ok_any'] = any(t.get('ok') for t in out['tries'])
    out['total_s'] = round(time.time() - t_start)
    return out


def end(model: str, wait_s=45.0, hold_s=240.0, fake=None, work=None, tick=5.0) -> dict:
    """本番の終わり方を、そのまま通す: ▶ → 準備（落とした物は機械に残っている）→ 1 文訳す → 止める合図 → 機械が消えるまで、アプリと同じ間隔で様子を聞く。
    返れば、ここは途中で消える（記録も消える）。最後まで動いたときは、返らなかったということ: 返す頼みの回数と応答が、記録に残っている。"""
    time.sleep(wait_s)                           # 通しの記録がワークフローに渡るのを待つ
    work = work or os.environ.get('MAGI_WORK') or '/content/bigtr'
    g = open_cell(work, fake, keep=False)
    talk = Talk(g)
    p = prepare(talk, model, time.time() + 300, tick=min(2.0, tick))
    out = {'end': p.get('end') or p['reply']}
    say('終わり方: 準備 ' + json.dumps(out['end'], ensure_ascii=False))
    r = talk.call('/translate', {'id': 'u-1', 'src': 'ja', 'tgt': 'ne', 'text': 'こんにちは。'})
    out['translated'] = bool(r.get('text'))
    t1, out['after'] = time.time(), []
    r = talk.cmd('stop', {'mode': 'now'}, by='user')
    out['stop'] = {k: r.get(k) for k in ('state', 'bye', 'error') if k in r}
    say('終わり方: 止める合図 ' + json.dumps(out['stop'], ensure_ascii=False))
    while time.time() - t1 < hold_s:
        time.sleep(tick)
        h = talk.call('/health')
        row = [round(time.time() - t1, 1), h.get('phase'), h.get('release')]
        out['after'].append(row)
        say('終わり方: ' + json.dumps(row, ensure_ascii=False))
    out['returned'] = False                      # ここまで動いている = 機械は返っていない
    return out


class FakeEngine:
    """机上の試し用の偽の係（道具を入れる・落とす・読み込むのふりをする）。fail = 'load' なら 1 回目の読み込みで、'load:<id>' ならそのモデルの読み込みで失敗する。"""

    def __init__(self, fail=''):
        self.fail, self.proc, self.py, self.loads = fail, None, None, 0
        if os.environ.get('BIGTR_FAKE_LLAMA'):
            self.specs = {'plamo8': {'engine': 'llama'}}

    def download(self, m, progress):
        progress('install', 0); time.sleep(0.2)
        for p in (10, 60, 99):
            progress('download', p); time.sleep(0.1)

    def load(self, m, progress):
        self.loads += 1
        progress('load', 5); time.sleep(0.2)
        if self.fail == 'load' and self.loads == 1 or self.fail == f'load:{m}':
            raise RuntimeError('vllm exited')
        if self.fail == 'oom':
            raise MemoryError()
        self.proc = object()

    def translate_batch(self, items):
        return [{'ne': 'नमस्ते ', 'ja': 'はい。', 'vi': 'Vâng '}[t] + str(len(x)) for s, t, x, e in items]

    def unload(self):
        self.proc = None

    def diag(self, n=1500):
        return {'vllm.log': 'made-up tail', **({'gpu_mb': 5000} if hasattr(self, 'specs') else {})}

    def marks(self):
        return [[0, 'made-up']]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'end'])
    ap.add_argument('--max-hours', type=float, default=0.3)
    ap.add_argument('--model', default='')
    ap.add_argument('--wait', type=float, default=45)
    ap.add_argument('--hold', type=float, default=240)
    ap.add_argument('--fake', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'end':
        if a.fake:
            import tempfile
            os.environ.setdefault('MAGI_VRAM_GB', '24')
            say('END ' + json.dumps(end(a.model, a.wait, a.hold, FakeEngine(), tempfile.mkdtemp(), tick=0.5), ensure_ascii=False))
        else:
            say('END ' + json.dumps(end(a.model, a.wait, a.hold), ensure_ascii=False))
        return 0
    out = {'ok': False}
    try:
        if a.fake:
            import tempfile
            os.environ.setdefault('MAGI_VRAM_GB', '24')
            out = run(a.max_hours, FakeEngine(os.environ.get('BIGTR_FAKE_FAIL', '')), tempfile.mkdtemp(),
                      venv=lambda work, budget: {'ok': True, 'how': 'fake', 'seconds': 0, 'py': '/x/python'})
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
            if os.environ.get('BIGTR_END') == '1' and out.get('ok'):   # 通しが済んだ回だけ: 本番の終わり方を、切り離した別のプロセスで通す
                subprocess.Popen([sys.executable, '-u', os.path.abspath(__file__), 'end', '--model', out['model']], stdout=open(END_LOG, 'wb'),
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
