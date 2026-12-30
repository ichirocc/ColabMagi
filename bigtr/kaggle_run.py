"""本物の Kaggle に対して、アプリと同じ呼び方で道を確かめる（GitHub Actions の中で動かす。鍵は Actions の秘密から読む）。
  python3 bigtr/kaggle_run.py bigtr/kaggle_run.json <暗号化した結果の出力先>
公開の記録に出すのは、段ごとの秒数・状態・HTTP の番号・数字だけ。利用者名、URL、答えの中身は、暗号化した結果にだけ入れる。
steps（どれも GPU を動かさない。訳すのは作り物の例文だけ）:
  echo-new / echo-old … 試しのまとめ訳（公式と同じ呼び方 / 以前の呼び方）     big … 文の多い用件（本文の大きさの上限を見る）
  quota … GPU の残り       save-cpu … 「置くだけで動かさない」が本当に動かないかを CPU の本文で見る
     → 2026-12-30 の実測: 「置くだけ」（QUICK_SAVE）でも機械は動き出し、error で終わった。動かさずに置く方法は無い。GPU 付きでは使わない。
  save-gpu … GPU 付きの本文を「置くだけ」で置き、設定が受け付けられたかを読む（save-cpu で動かないと分かったときだけ。終わったら消す）
  stream / stream-noout … 動いている途中に記録や出力が外から読めるか、終わりが見えるまで何秒か（出力のファイルあり / なし）
  engine … エンジンをしまう（CPU、10 分前後）    dry-<下見の種類> … しまったエンジンをつないだ下見（CPU）。種類は kaggle_dry.py の先頭
  fail-out … スクリプトが失敗で終わった回でも、書いた出力が外から読めるかを見る（CPU）
  どの段も、名前のあとに #2 のような印を付けると、同じ段をもう一度動かせる（回による差を見る）
  cpu-batch … 本番の本文を GPU なしの機械で動かす（モデルは無いので訳せずに終わる）。エンジンをつなぐ時間、後片付け、
              出力に余計な物が残らないことを、GPU の時間を使わずに見る
  model-<id> … 利用者が選んだモデルをしまう（CPU。落とすのは本人の合図があった回だけ = steps に書いた回だけ）
  gpu-<id> … GPU を使う確かめ（本人の合図があった回だけ = steps に書いた回だけ。conf の gpu_ok に同じ id が要る）:
             本番と同じ本文で作り物の例文を訳し、同じ機械でもう 1 度立ち上げて、作り置きが残っているときの差も測る
             置く名前は確かめ専用の magi-bigtr-probe（利用者がアプリから使う magi-bigtr-batch とぶつからないように）
             conf の gpu_set: "hint" = ふつうの確かめ（思わぬ入力も）と言葉の手がかりの前後、"opt" = 場面の説明・前の文・丁寧さの前後、"ab" = 指示の決まりの前後、
             "lang" = ふつうの確かめと、短いふだんの文（元の言語の取り違えが出やすい文）
  dry-model-<id> … しまったモデルを GPU なしで確かめる（見つかるか、読む速さ、言葉の区切り、設定の受け付け。kaggle_look.py）
  cpubatch-<id> … llama.cpp で動かすモデルを、GPU なしの機械で本当に訳させる（本番の本文のまま。作り物の例文だけ。CPU なので遅い）。
                  道具の入手、モデルの写し、起動、指示文、訳の中身を、GPU の時間を使わずに確かめる。conf の cpu_n = 文の数、cpu_max_min = 上限の分
  conf の refs = {段の名前: 版} で、その段だけ別の版を使える（アプリが持つ版そのものを確かめるとき）
  delete-check … 試しに使った物を消す    delete-probe … GPU の確かめに使った物を消す（アプリが受け取ったあとに行う手順と同じ呼び方）
  delete-batch … まとめ訳の置き場を消す（利用者の物なので、本人が決めた回だけ）"""
import io, json, os, sys, tarfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kaggle_api, kaggle_job, route

SLUG = 'magi-bigtr-check'
GPU_SLUG = 'magi-bigtr-check-gpu'
PROBE = 'magi-bigtr-probe'               # GPU の確かめ専用の名前（利用者がアプリから使う magi-bigtr-batch には触らない）
WATCH = {'cpu': 60, 'gpu': 45, 'poll': 5}      # 「置くだけ」のあと、動き出さないかを見ている秒数


def clean(o, user):
    return json.loads(json.dumps(o, ensure_ascii=False, default=str).replace(user, 'U')) if user else o


def texts(r):
    return {k: v.decode('utf-8', 'replace') for k, v in r.pop('files').items()}


def load(files, name):
    try:
        return json.loads(files[name])
    except Exception:
        return {}


def echo(api, form, user, ref, n=4, job=None):
    api.form = form
    job = job or 'e%d' % int(time.time())
    body = kaggle_job.push_body(user, kaggle_job.sample_lines(n=n), echo=True, slug=SLUG, ref=ref, max_min=10, job=job)
    r = kaggle_api.run(api, body, want=('replies.jsonl', 'times.json', 'job.json'), poll_s=WATCH['poll'], max_s=1500)
    files = texts(r)
    rep = [json.loads(x) for x in files.get('replies.jsonl', '').split('\n') if x.strip()]
    r['replies_ok'] = len([x for x in rep if str(x.get('text', '')).startswith('試し（')]) == n
    r['text_kb'] = round(len(body['text']) / 1000, 1)
    tm, jb = load(files, 'times.json'), load(files, 'job.json')
    r['job_ok'] = tm.get('job') == job and jb.get('job') == job and jb.get('stage') == 'done'    # 出力が、今回の用件の物か
    try:
        t = tm['times']
        r['start_after_push_s'] = t['t_env'] - r['t_pushed']             # 置いてから、Kaggle の中で動き出すまで
        r['save_after_end_s'] = round(r['done_s'] - r['push_s'] - (t['t_end'] - r['t_pushed']), 1)   # 動き終えてから、終わりの印が見えるまで
        r['inside_s'] = t['t_end'] - t['t_env']
    except Exception:
        pass
    if form == 'old' and 'done_s' in r:
        code, data = api.fetch_old(SLUG, 'replies.jsonl')
        r['old_download'] = [code, len(data)]
    r['ok'] = bool(r.get('ok') and r['replies_ok'] and r['job_ok'])
    return r, {'files': {k: v[:3000] for k, v in files.items()}}


def watch(api, slug, seconds):
    seen, t0, last, poll_s = [], time.time(), None, WATCH['poll']
    while time.time() - t0 < seconds:
        s, why, raw = api.status(slug)
        s = s if raw.get('status') else ''            # ここは「置いただけで動き出さないか」を見る所: 状態の項目が無い答え（待っている、または動く用件が無い）を、動き出したと数えない
        if s != last:
            seen.append([round(time.time() - t0, 1), s or 'http %s' % raw.get('_http')])
            last = s
        time.sleep(poll_s)
    return seen


def job_of(api, slug):
    files, raw = api.outputs(slug)
    for name, url in files:
        if name == 'job.json':
            code, data = api.fetch(url)
            try:
                return json.loads(data.decode('utf-8')).get('job')
            except Exception:
                return None
    return None


def save_cpu(api, user, ref):
    """「置くだけ」で置いて、動かないことを見る: 状態が running にならず、出力の用件の番号が前のままであること。"""
    api.form = 'new'
    before = job_of(api, SLUG)
    job = 'q%d' % int(time.time())
    body = kaggle_job.push_body(user, kaggle_job.sample_lines(), echo=True, slug=SLUG, ref=ref, max_min=10, job=job, no_run=True)
    p = api.push(body)
    seen = watch(api, SLUG, WATCH['cpu'])
    after = job_of(api, SLUG)
    ran = any('running' in s or 'queued' in s for _, s in seen) or after == job
    r = {'ok': not p.get('error'), 'http': p.get('_http'), 'version': p.get('versionNumber'), 'seen': seen, 'ran': ran,
         'output_changed': after != before, 'had_output': before is not None}
    return r, {'push': p, 'before': before, 'after': after}


def save_gpu(api, user, ref):
    """GPU 付きの設定が受け付けられるかを、動かさずに見る。「置くだけ」が効かない心配に備えて、本文は 1 行だけにする。"""
    r0, priv0 = save_cpu(api, user, ref)
    if r0.get('ran') or not r0.get('ok'):
        return {'ok': False, 'why': 'quick save not proven', 'cpu': r0}, {'cpu': priv0}
    body = kaggle_job._body(user, GPU_SLUG, 'print("magi: saved only")\n', 10, gpu=True, stores=['%s/%s' % (user, kaggle_job.ENGINE)], no_run=True)
    p = api.push(body)
    seen = watch(api, GPU_SLUG, WATCH['gpu'])
    meta = api.get(GPU_SLUG)
    d = api.delete(GPU_SLUG)
    ran = any('running' in s or 'queued' in s for _, s in seen)
    r = {'ok': not p.get('error') and not ran, 'http': p.get('_http'), 'version': p.get('versionNumber'), 'seen': seen, 'ran': ran,
         'invalid_sources': len(p.get('invalidKernelSources') or []), 'push_error': bool(p.get('error')),
         'meta': {k: meta.get(k) for k in ('machineShape', 'enableGpu', 'enableInternet', 'isPrivate', 'currentVersionNumber', '_http')},
         'meta_sources': len(meta.get('kernelDataSources') or []), 'delete_http': d.get('_http'), 'delete_error': bool(d.get('error')), 'cpu_ran': r0.get('ran')}
    return r, {'push': p, 'meta': meta, 'delete': d, 'cpu': priv0}


STREAM = """import json, os, sys, time
OUT = os.environ.get("MAGI_OUT") or "/kaggle/working"
N, NAP, FILES, JOB = @@N@@, @@NAP@@, @@FILES@@, "@@JOB@@"
for i in range(N):
    print("MAGI-MARK %s %d %d" % (JOB, i, int(time.time() * 1000)), flush=True)
    if FILES and i == 1:
        json.dump({"i": i, "job": JOB}, open(OUT + "/mark-%s.json" % JOB, "w"))
    time.sleep(NAP)
if FILES:
    json.dump({"end": int(time.time() * 1000), "job": JOB}, open(OUT + "/end.json", "w"))
print("MAGI-END %s %d" % (JOB, int(time.time() * 1000)), flush=True)
"""


def stream(api, user, files=True, n=8, nap=5, poll=2.0, max_s=240):
    """いちばん下流の確かめ: 動いている途中に、記録（ログ）や出力のファイルが外から読めるか。終わってから「終わり」が見えるまで何秒か。
    スクリプトは印を数秒おきに書くだけ（訳さない、GPU なし）。印が外から見えた時刻との差を返す。"""
    import re
    api.form = 'new'
    job = 's%d' % int(time.time() * 1000)                       # 前の回の記録や出力と取り違えないための番号
    text = STREAM.replace('@@N@@', str(int(n))).replace('@@NAP@@', str(int(nap))).replace('@@FILES@@', 'True' if files else 'False').replace('@@JOB@@', job)
    body = kaggle_job._body(user, SLUG, text, 10)
    t0 = time.time()
    p = api.push(body)
    r = {'ok': not p.get('error'), 'http': p.get('_http'), 'files': bool(files), 'seen': [], 'marks': [], 'file_mid': None, 'log_mid': False, 'old_mid': False}
    if p.get('error'):
        return r, {'push': p}
    first, last, end_ms, done_at, raw = {}, None, None, None, {}
    while time.time() - t0 < max_s:
        st, why, _ = api.status(SLUG)
        now = time.time()
        if st != last:
            r['seen'].append([round(now - t0, 1), st or '-'])
            last = st
        names, raw = api.outputs(SLUG)
        log = raw.get('log') or ''
        log = log if isinstance(log, str) else json.dumps(log)
        for m in re.finditer(r'MAGI-MARK %s (\d+) (\d+)' % job, log):
            first.setdefault(int(m.group(1)), (now, int(m.group(2))))
        if 'running' in st and ('MAGI-' in log or names) and job not in log and not any(job in nm for nm, _ in names):
            r['old_mid'] = True                                              # 動いている途中は、前の回の記録や出力が見えている
        m = re.search(r'MAGI-END %s (\d+)' % job, log)
        if m and end_ms is None:
            end_ms = int(m.group(1))
            r['end_seen_s'] = round(now - end_ms / 1000, 1)              # 終わりの印を書いてから、外から見えるまで
        if 'running' in st:
            if first:
                r['log_mid'] = True                                          # 動いている途中に、記録が読めた
            if any(nm == 'mark-%s.json' % job for nm, _ in names) and r['file_mid'] is None:
                r['file_mid'] = round(now - t0, 1)                           # 動いている途中に、出力のファイルが見えた
        if kaggle_api.done(st) or kaggle_api.failed(st):
            done_at = now
            break
        time.sleep(poll)
    r['marks'] = [[i, round(first[i][0] - first[i][1] / 1000, 1)] for i in sorted(first)]     # 印ごとの、書いてから見えるまでの秒
    if done_at and end_ms:
        r['end_to_done_s'] = round(done_at - end_ms / 1000, 1)                  # スクリプトが終わってから「終わり」が見えるまで
    r['names'] = sorted(nm for nm, _ in (api.outputs(SLUG)[0] if done_at else []))[:10]
    r['log_len'] = len(json.dumps(raw.get('log') or ''))
    r['ok'] = bool(r['ok'] and done_at and kaggle_api.done(last or ''))
    return r, {'push': p, 'log_tail': str(raw.get('log') or '')[-1500:]}


STORE_KEYS = ('ok', 'why', 'gb', 'raw_gb', 'files', 'shards', 'zst', 'seconds', 'install_s', 'all_s', 'big', 'job', 'libs', 'libs_gb', 'tar_gb')


def engine(api, user, ref):
    api.form = 'new'
    job = 'g%d' % int(time.time())
    r = kaggle_api.run(api, kaggle_job.engine_body(user, ref=ref, job=job), want=('store.json',), poll_s=15, max_s=3000)
    files = texts(r)
    st = load(files, 'store.json')
    r['store'] = {k: st.get(k) for k in STORE_KEYS if k in st}
    try:
        r['start_after_push_s'] = st['t0'] - r['t_pushed']
        r['save_after_end_s'] = round(r['done_s'] - r['push_s'] - (st['t0'] + st['all_s'] - r['t_pushed']), 1)   # 約 10 GB の出力を Kaggle が保存する時間
    except Exception:
        pass
    r['names'] = [n for n in r.get('names', []) if 'engine' in n or n.endswith('.json')][:20]
    r['ok'] = bool(r.get('ok') and st.get('ok') and st.get('job') == job)
    return r, {'store': st}


def dry(api, user, ref, mode):
    api.form = 'new'
    job = 'd%d' % int(time.time())
    stores = ['%s/%s' % (user, kaggle_job.ENGINE), '%s/%s' % (user, kaggle_job.model_slug(mode[6:]))] if mode.startswith('model-') else None
    r = kaggle_api.run(api, kaggle_job.dry_body(user, mode=mode, ref=ref, job=job, slug=SLUG, stores=stores), want=('dry.json',), poll_s=5, max_s=1700)
    files = texts(r)
    d = load(files, 'dry.json')
    r['dry'] = d
    if isinstance(d.get('model'), dict):                     # 部品が出した文（msg）と設定の名前の並びは、公開の記録に出さない（種類の名前と数だけ）
        look = {k: ({a: b for a, b in v.items() if a not in ('msg', 'keys')} if isinstance(v, dict) else v) for k, v in (d['model'].get('look') or {}).items()}
        for v in look.values():
            if isinstance(v, dict) and isinstance(v.get('steps'), dict):
                v['steps'] = {a: {x: y for x, y in b.items() if x != 'msg'} for a, b in v['steps'].items()}
        r['dry'] = dict(d, model=dict(d['model'], look=look))
    b = d.get('beside')
    if isinstance(b, dict):                                  # 元からある置き場の中身の名前と設定の値は、公開の記録に出さない（数と、設定の名前だけ）
        r['dry'] = dict(d, beside={'pick': b.get('pick'), 'marks': b.get('marks'), 'hidden': b.get('hidden'), 'env': sorted(b.get('env') or {}),
                                   'dirs': {c: {k: v for k, v in x.items() if k != 'names'} for c, x in (b.get('dirs') or {}).items()}})
    r['invalid_sources'] = len((r.get('push') or {}).get('invalidKernelSources') or [])
    try:
        r['start_after_push_s'] = d['t0'] - r['t_pushed']                # つないだ物があるときの、動き出すまでの時間
        r['end_to_done_s'] = round(r['done_s'] - (d['t0'] - r['t_pushed']) - d['at_end'], 1)   # スクリプトの終わりから「終わり」が見えるまで
    except Exception:
        pass
    r['ok'] = bool(r.get('ok') and d.get('ok') and d.get('job') == job)
    return r, {'dry': d}


FAIL = """import json, os
OUT = os.environ.get("MAGI_OUT") or "/kaggle/working"
json.dump({"job": "@@JOB@@"}, open(OUT + "/job.json", "w"))
print("MAGI-FAIL @@JOB@@", flush=True)
raise SystemExit("on purpose")
"""


def fetch_named(api, slug, names):
    """出力のうち、名前の合う物を読む（again/ の中の同じ名前も）。失敗で終わった回でも、残った出力を読むために run とは別に持つ。"""
    got = {}
    files, raw = api.outputs(slug)
    for name, url in files:
        if name in names or (name.startswith('again/') and name[6:] in names):
            code, data = api.fetch(url)
            if code == 200:
                got[name] = data.decode('utf-8', 'replace')
    return got, sorted(n for n, _ in files)[:60], raw


def fail_out(api, user):
    """失敗で終わったスクリプトの出力が読めるか（読めないなら、失敗の理由は出力でなく状態からしか分からない）。"""
    api.form = 'new'
    job = 'f%d' % int(time.time())
    r = kaggle_api.run(api, kaggle_job._body(user, SLUG, FAIL.replace('@@JOB@@', job), 10), want=('job.json',), poll_s=3, max_s=300)
    r.pop('files', None)
    got, names, raw = fetch_named(api, SLUG, ('job.json',))
    log = raw.get('log') or ''
    log = log if isinstance(log, str) else json.dumps(log)
    r.update(ended=[x for _, x in r.get('seen', [])][-1:] , names=names[:10], kept=load(got, 'job.json').get('job') == job, log_kept=('MAGI-FAIL %s' % job) in log,
             why_len=len(r.pop('why', '') or ''))
    r['ok'] = bool(r['ended'] and kaggle_api.failed(r['ended'][0]))            # この段は「失敗で終わること」が正しい
    return r, {'log_tail': log[-800:]}


CPU_WANT = ('job.json', 'engine.json', 'times.json', 'diag0.json', 'warm.json')


def cpu_batch(api, user, ref, name='qwen32', n=8):
    """本番の本文を、GPU なしの機械で動かす。訳す所までは行かない（モデルをつながないので、準備の所で断られて終わる）。
    見る物: エンジンをつなぐ時間と置き場、後片付けの時間、出力に余計な物（エンジンの置き場）が残っていないこと。"""
    api.form = 'new'
    job = 'c%d' % int(time.time())
    body = kaggle_job.push_body(user, kaggle_job.sample_lines(name, n), stores=['%s/%s' % (user, kaggle_job.ENGINE)], slug=SLUG, ref=ref,
                                max_min=6, job=job, gpu=False)
    r = kaggle_api.run(api, body, want=('job.json',), poll_s=3, max_s=900)
    r.pop('files', None)
    r['why'] = len(r.get('why') or '') or None
    got, names, raw = ({}, [], {}) if (r.get('push') or {}).get('error') or 't_pushed' not in r else fetch_named(api, SLUG, CPU_WANT)
    jb, eg, tm, d0 = (load(got, k) for k in ('job.json', 'engine.json', 'times.json', 'diag0.json'))
    mine = jb.get('job') == job
    extra = [x for x in names if x.startswith('.') or 'magi_env' in x]                       # 出力に残ってはいけない物
    r.update(names=len(names), job_ok=mine, extra=len(extra), invalid_sources=len((r.get('push') or {}).get('invalidKernelSources') or []))
    if mine:
        r.update(stage=jb.get('stage'), at=jb.get('at'), failed=jb.get('why'), tidy_s=jb.get('tidy_s'))
        r['engine'] = {k: eg.get(k) for k in ('ok', 'why', 'how', 'seconds', 'unpack_s', 'tar_s', 'big_s', 'libs', 'big_how', 'copied', 'lazy', 'at', 'place') if k in eg}
        r['batch'] = dict({k: tm.get(k) for k in ('bad', 'left', 'seconds', 'phase', 'error') if k in tm}, calls=(tm.get('times') or {}).get('calls'))   # calls 0 = 訳していない
        r['free'] = {k: d0.get(k) for k in ('tmp_free_gb', 'work_free_gb', 'ram_gb', 'cores') if k in d0}
        try:
            r['start_after_push_s'] = jb['t0'] - r['t_pushed']
            r['end_to_done_s'] = round(r['done_s'] - (jb['t0'] - r['t_pushed']) - jb['at'], 1)   # スクリプトの終わりから「終わり」が見えるまで（置いた物を消したあと）
        except Exception:
            pass
    r['ok'] = bool(mine and eg.get('ok') and eg.get('place') == 'out' and not extra and jb.get('stage') in ('done', 'failed'))
    return r, {'files': {k: v[:20000] for k, v in got.items()}, 'names': names, 'log_tail': str(raw.get('log') or '')[-2000:]}


def llama_facts(tm):
    """llama.cpp の係のようすのうち、公開の記録に出せる物（数と決まった言葉だけ。起動の記録の行は、暗号化した結果の times.json にある）。"""
    la = tm.get('llama')
    if not isinstance(la, dict):
        return None
    return {'cpu': la.get('cpu'), 'slots': la.get('slots'), 'ctx': la.get('ctx'), 'lean': la.get('lean'), 'gpu_mb': la.get('gpu_mb'), 'offload': la.get('offload'),
            'placed': {k: v for k, v in (la.get('placed') or {}).items() if k in ('how', 'gb', 'seconds', 'mb_s')},
            'bin': {k: v for k, v in (la.get('bin') or {}).items() if k in ('tag', 'kind', 'set', 'how', 'seconds')}}


def cpubatch(api, user, ref, name, n=24, max_min=40):
    """llama.cpp で動かすモデルを、GPU なしの機械で訳させる。公開の記録には段ごとの秒数と数だけ。訳（作り物の文の訳）は暗号化した結果にだけ入れる。"""
    api.form = 'new'
    job = 'u%d' % int(time.time())
    lines = kaggle_job.probe_lines(name, edges=False)
    lines = lines[:1] + lines[1:][:n]
    body = kaggle_job.push_body(user, lines, stores=['%s/%s' % (user, kaggle_job.ENGINE), '%s/%s' % (user, kaggle_job.model_slug(name))], slug=SLUG, ref=ref,
                                max_min=max_min, job=job, gpu=False, env={'MAGI_LLAMA_CPU': '1'})
    r = kaggle_api.run(api, body, want=('job.json',), poll_s=10, max_s=(max_min + 15) * 60)
    r.pop('files', None)
    r['why'] = len(r.get('why') or '') or None
    got, names, raw = ({}, [], {}) if (r.get('push') or {}).get('error') or 't_pushed' not in r else fetch_named(api, SLUG, GPU_WANT + ('replies.jsonl',))
    jb, tm, eg, dg, d0 = (load(got, k) for k in ('job.json', 'times.json', 'engine.json', 'diag.json', 'diag0.json'))
    mine = jb.get('job') == job
    extra = [x for x in names if x.startswith('.') or 'magi_env' in x or x.endswith('.gguf')]      # 出力に残ってはいけない物
    r.update(names=len(names), job_ok=mine, extra=len(extra), lines=len(lines) - 1, invalid_sources=len((r.get('push') or {}).get('invalidKernelSources') or []))
    r['shape'] = reply_shape(got.get('replies.jsonl'), lines)
    if mine:
        r.update(stage=jb.get('stage'), at=jb.get('at'), failed=jb.get('why'), tidy_s=jb.get('tidy_s'))
        r['engine'] = {k: eg.get(k) for k in ('ok', 'why', 'how', 'seconds', 'at', 'place') if k in eg}
        r['engine']['llama'] = {k: v for k, v in (eg.get('llama') or {}).items() if k in ('tag', 'kind', 'how', 'seconds', 'mb', 'why')}
        r['batch'] = dict({k: tm.get(k) for k in ('bad', 'left', 'seconds', 'phase', 'error', 'times') if k in tm}, why_n=len(tm.get('why') or []), llama=llama_facts(tm))
        r['free'] = {k: d0.get(k) for k in ('tmp_free_gb', 'work_free_gb', 'ram_gb', 'cores') if k in d0}
        try:
            r['start_after_push_s'] = jb['t0'] - r['t_pushed']
        except Exception:
            pass
    r['ok'] = bool(mine and jb.get('stage') == 'done' and tm.get('left') == 0 and not tm.get('bad') and r['shape']['taken'] == r['lines'] and not extra)
    return r, {'files': {k: v[:70000] for k, v in got.items()}, 'names': names, 'log_tail': str(raw.get('log') or '')[-3000:], 'asked': lines}


def model(api, user, ref, name):
    api.form = 'new'
    job = 'm%d' % int(time.time())
    r = kaggle_api.run(api, kaggle_job.model_body(user, name, ref=ref, job=job), want=('store.json',), poll_s=15, max_s=5400)
    files = texts(r)
    st = load(files, 'store.json')
    r['store'] = {k: st.get(k) for k in ('ok', 'why', 'gb', 'files', 'seconds', 'all_s', 'job', 'free_gb', 'size_gb') if k in st}
    try:
        r['start_after_push_s'] = st['t0'] - r['t_pushed']
        r['save_after_end_s'] = round(r['done_s'] - r['push_s'] - (st['t0'] + st['all_s'] - r['t_pushed']), 1)   # 出力（モデル）を Kaggle が保存する時間
    except Exception:
        pass
    r['names'] = len(r.get('names', []))
    r['ok'] = bool(r.get('ok') and st.get('ok') and st.get('job') == job)
    return r, {'store': st}


def log_marks(text, limit=80):
    """エンジンの記録から、時刻と「何秒かかった」の数字だけを拾う: [[時刻, 出どころのファイル名, 秒], …]（公開の記録に出せる形）。"""
    import re
    out, first, last = [], None, None
    for ln in text.split('\n'):
        m = re.search(r'(\d\d:\d\d:\d\d).*?\[([A-Za-z_0-9.]+):\d+\]', ln)
        if not m:
            continue
        first, last = first or m.group(1), m.group(1)
        sec = re.findall(r'(?<![\w.])([0-9]+\.?[0-9]*)\s*(?:s\b|sec)', ln[m.end():])
        if sec and len(out) < limit:
            out.append([m.group(1), m.group(2), float(sec[-1])])
    return {'first': first, 'last': last, 'took': out}


DELETES = {'delete-check': SLUG, 'delete-probe': PROBE, 'delete-batch': kaggle_job.SLUG}     # 消す段と、その相手
GPU_WANT = ('times.json', 'job.json', 'engine.json', 'warm.json', 'diag.json', 'diag0.json', 'batch_log.txt')
TIME_KEYS = ('ok', 'bad', 'left', 'seconds', 'step', 'fast', 'loader', 'phase', 'error', 'times', 'warm')


SCRIPTS = {'ne': (0x0900, 0x097F), 'ja': (0x3040, 0x30FF)}     # 訳の文字の種類（ネパール語 = デーヴァナーガリー、日本語 = かな）


def reply_shape(text, lines):
    """返事のファイルを、アプリの受け取り側（KaggleBatch.texts）と同じ見方で数える。公開の記録には数と番号だけを出す（訳の文は出さない）。"""
    asked = [json.loads(x)['body'] for x in lines[1:]]
    rows, broken, taken, errs = [], 0, {}, {}
    for ln in (text or '').split('\n'):
        if ln.strip():
            try:
                rows.append(json.loads(ln))
            except ValueError:
                broken += 1
    for r in rows:
        if not isinstance(r, dict):
            broken += 1
        elif r.get('error') is not None:
            if r.get('id') is not None:
                errs[r['id']] = str(r['error'])
        elif isinstance(r.get('id'), str) and isinstance(r.get('text'), str) and r['text'].strip():
            taken[r['id']] = r['text'].strip()
    ids, kinds, off = sorted({b['id'] for b in asked}), {}, []
    for e in errs.values():
        kinds[e] = kinds.get(e, 0) + 1
    for b in asked:                                    # 訳の文字が、頼んだ言語の物か（別の言語で返す、元の文をそのまま返す、を見つける）
        lo, hi = SCRIPTS.get(b['tgt'], (0, 0))
        t = taken.get(b['id'])
        if t and hi and not any(lo <= ord(c) <= hi for c in t) and b['id'] not in off:
            off.append(b['id'])
    return {'rows': len(rows), 'broken': broken, 'asked': len(ids), 'taken': len([i for i in ids if i in taken]),
            'missing': [i for i in ids if i not in taken and i not in errs][:20], 'errors': kinds, 'wrong_script': off[:20],
            'edges': {i: ('ok:%d' % len(taken[i]) if i in taken else errs.get(i, 'none')) for i in ids if i.startswith('e-')},
            'same_dup': taken.get('e-dup-a') == taken.get('e-dup-b') if 'e-dup-a' in taken else None,
            'ms': sorted(int(r['ms']) for r in rows if isinstance(r, dict) and isinstance(r.get('ms'), (int, float)))[-3:]}


def gpu(api, user, ref, name, n=100, max_min=8, again=True, edges=None, min_left_s=1200, kind=None, put=True):
    """GPU を使う確かめ。訳すのは作り物の例文だけ。公開の記録には、段ごとの秒数と数だけを出す（記録の本文は暗号化した結果にだけ入れる）。
    edges を True / False にすると、作り物の文を長さと向きのばらけた物に替える（True = 思わぬ入力も混ぜる）。
    始める前に GPU の残りを読み、足りなければ置かない（アプリと同じ決まり: 20 分、または上限 + 5 分）。
    put=False は、前に置いた確かめの続き: 置かずに、終わるのを待って受け取る（見張りだけが先に切れたとき。GPU を新しく使わない）。"""
    api.form = 'new'
    q0 = api.quota()
    left0 = route.kaggle_left_s(q0)
    if put:
        if left0 is None or left0 < max(min_left_s, route.kaggle_need_s(max_min)):
            return {'ok': False, 'why': 'quota', 'left_read': left0 is not None}, {'quota_before': q0}
        other = api.status(kaggle_job.SLUG)              # 利用者のアプリが置いたまとめ訳が動いている間は始めない（GPU の仕事は 1 度に 1 つ）
        if 'running' in other[0] or 'queued' in other[0]:
            return {'ok': False, 'why': 'busy'}, {'status': other[2]}
    job = 'x%d' % int(time.time())
    if kind == 'ab':                                     # 前後を比べる用件（指示に足す決まりと、前の文つき。作り物の文だけ）
        lines = kaggle_job.ab_lines(name)
    elif kind == 'opt':                                  # PLaMo に渡せる添え物（場面の説明、前の文、丁寧さ）の前後を比べる用件
        lines = kaggle_job.option_lines(name)
    elif kind == 'hint':                                 # ふつうの確かめ（思わぬ入力も）と、言葉の手がかりの前後を比べる用件
        lines = kaggle_job.probe_lines(name) + kaggle_job.hint_lines()
    elif kind == 'lang':                                 # ふつうの確かめと、短いふだんの文（元の言語の取り違えが出やすい）
        lines = kaggle_job.probe_lines(name) + kaggle_job.lang_lines()
    else:
        lines = kaggle_job.sample_lines(name, n) if edges is None else kaggle_job.probe_lines(name, edges=bool(edges))
    body = kaggle_job.batch_body(user, lines, name, ref=ref, max_min=max_min, job=job, again=again, slug=PROBE)
    r = kaggle_api.run(api, body, want=('job.json',), poll_s=5, max_s=(max_min + 12) * 60, put=put, peek=getattr(api, 'queued_shape', None))
    r.pop('files', None)
    said = r.get('why') or ''
    r['why'] = said if said in ('status', 'timeout') else len(said) or None      # Kaggle の失敗の文は公開しない（長さだけ）。自分の言葉はそのまま。本文は暗号化した結果に入れる
    got, names, raw = ({}, [], {}) if (r.get('push') or {}).get('error') or 't_pushed' not in r else fetch_named(api, PROBE, GPU_WANT + ('replies.jsonl',))
    q1 = api.quota()
    left1 = route.kaggle_left_s(q1)
    r['quota_read'] = [left0 is not None, left1 is not None]          # 残りの秒そのものは暗号化した結果にだけ入れる
    r['lines'] = len(lines) - 1
    r['shape'] = reply_shape(got.get('replies.jsonl'), lines)
    jb, tm, eg, wm, dg, t2, d0 = (load(got, k) for k in ('job.json', 'times.json', 'engine.json', 'warm.json', 'diag.json', 'again/times.json', 'diag0.json'))
    mine = jb.get('job') == job if put else bool(jb.get('job'))      # 続きを見るときは、出力にある用件の番号をそのまま受け入れる（番号と時刻は記録に出す）
    r.update(names=len(names), job_ok=mine, invalid_sources=len((r.get('push') or {}).get('invalidKernelSources') or []))
    if mine:
        r.update(stage=jb.get('stage'), at=jb.get('at'), failed=jb.get('why'), again=jb.get('again'))
        r['engine'] = {k: eg.get(k) for k in ('ok', 'why', 'how', 'seconds', 'unpack_s', 'tar_s', 'big_s', 'libs', 'big_how', 'copied', 'lazy', 'warm', 'at', 'place', 'py_here', 'py_store') if k in eg}
        if isinstance(eg.get('llama'), dict):
            r['engine']['llama'] = {k: eg['llama'].get(k) for k in ('set', 'host', 'mb', 'first', 'cuda') if k in eg['llama']}
        r['image'] = {k: d0.get(k) for k in ('python', 'libc', 'kernel', 'parts', 'ram_gb', 'cores') if k in d0}          # 元からある部品の版（エンジンを入れる前）
        r['image']['gpus'] = [x.split(',')[0].strip() + ' / ' + x.split(',')[-1].strip() for x in d0.get('gpus')] if isinstance(d0.get('gpus'), list) else 0   # GPU の名前とドライバの版
        r['weights'] = {k: wm.get(k) for k in ('found', 'gb', 'seconds', 'mb_s', 't_start') if k in wm}
        r['machine'] = {k: dg.get(k) for k in ('ram_gb', 'ram_free_gb', 'cores', 'tmp_free_gb', 'parts', 'input_fs', 'vram_gb') if k in dg}
        r['machine']['gpus'] = len(dg.get('gpus') or []) if isinstance(dg.get('gpus'), list) else 0
        for key, t, log in (('first', tm, got.get('batch_log.txt', '')), ('second', t2, got.get('again/batch_log.txt', ''))):
            if t:
                used = t.get('libs_used') or {}
                c = t.get('caches') or {}
                r[key] = dict({k: t.get(k) for k in TIME_KEYS if k in t}, libs_used=[len(used), round(sum(used.values()))],
                              caches={'roots': c.get('roots'), 'mb': c.get('mb'), 'saved': c.get('saved', False)}, log=log_marks(log))
                if llama_facts(t):
                    r[key].update(llama=llama_facts(t), why_n=len(t.get('why') or []))
        r['job'], r['t0'] = jb.get('job'), jb.get('t0')
        try:
            r['start_after_push_s'] = jb['t0'] - (r['t_pushed'] if put else int(str(jb['job'])[1:]))
        except Exception:
            pass
    r['ok'] = bool(mine and jb.get('stage') == 'done' and tm.get('left') == 0 and not tm.get('bad'))
    return r, {'why': said, 'files': {k: v[:70000] for k, v in got.items()}, 'names': names, 'log_tail': str(raw.get('log') or '')[-3000:],
               'quota_before': q0, 'quota_after': q1, 'left_s': [left0, left1], 'asked': lines}


def main(conf, out):
    c = json.load(open(conf))
    user, token = os.environ.get('KAGGLE_USERNAME', ''), os.environ.get('KAGGLE_API_TOKEN', '')
    if not user or not token:
        print('鍵か利用者名がありません'); return 1
    basic = c.get('auth') == 'basic'
    api = kaggle_api.Api(user, key=token) if basic else kaggle_api.Api(user, token=token)
    ref0 = os.environ.get('GITHUB_SHA') or kaggle_job.REF
    refs = c.get('refs') or {}                           # 段ごとに、使う版を決められる（アプリが持つ版そのものを確かめるとき）
    public, private, bad = [], {}, 0
    for whole in c.get('steps', []):
        step = whole.split('#')[0]                       # 'dry-install#2' のように # のあとへ印を付ければ、同じ段をくり返せる（回による差を見る）
        ref = refs.get(step) or refs.get(whole) or ref0
        t0 = time.time()
        try:
            if step.startswith('echo-'):
                r, priv = echo(api, step[5:], user, ref)
            elif step == 'big':
                r, priv = echo(api, 'new', user, ref, n=int(c.get('big_n', 2000)))
            elif step == 'quota':
                q = api.quota()
                r, priv = {'ok': not q.get('error'), 'http': q.get('_http'), 'keys': sorted(q)[:20]}, {'raw': q}
            elif step in ('stream', 'stream-noout'):
                r, priv = stream(api, user, files=step == 'stream')
            elif step == 'save-cpu':
                r, priv = save_cpu(api, user, ref)
            elif step == 'save-gpu':
                r, priv = save_gpu(api, user, ref)
            elif step == 'engine':
                r, priv = engine(api, user, ref)
            elif step.startswith('dry-'):
                r, priv = dry(api, user, ref, step[4:])
            elif step == 'fail-out':
                r, priv = fail_out(api, user)
            elif step == 'cpu-batch':
                r, priv = cpu_batch(api, user, ref)
            elif step.startswith('model-'):
                r, priv = model(api, user, ref, step[6:])
            elif step.startswith('cpubatch-'):
                r, priv = cpubatch(api, user, ref, step[9:], n=int(c.get('cpu_n', 24)), max_min=int(c.get('cpu_max_min', 40)))
            elif step.startswith('watch-'):              # 前の回に置いた GPU の確かめを、置き直さずに受け取る（gpu_edges と gpu_set は、置いた回と同じ値にする）
                r, priv = gpu(api, user, ref, step[6:], n=int(c.get('gpu_n', 100)), max_min=int(c.get('gpu_max_min', 8)), again=False,
                              edges=c.get('gpu_edges'), kind=c.get('gpu_set'), put=False)
            elif step.startswith('gpu-'):
                if step[4:] not in (c.get('gpu_ok') or []):                    # 二重の歯止め: steps と gpu_ok の両方に書いた回だけ GPU を使う
                    r, priv = {'ok': False, 'why': 'gpu not allowed'}, {}
                else:
                    r, priv = gpu(api, user, ref, step[4:], n=int(c.get('gpu_n', 100)), max_min=int(c.get('gpu_max_min', 8)), again=bool(c.get('gpu_again', True)),
                                  edges=c.get('gpu_edges'), min_left_s=int(c.get('gpu_min_left_s', 1200)), kind=c.get('gpu_set'))
            elif step in DELETES:
                d = api.delete(DELETES[step])
                gone = api.get(DELETES[step])
                r, priv = {'ok': not d.get('error'), 'http': d.get('_http'), 'gone': bool(gone.get('error')), 'gone_http': gone.get('_http')}, {'raw': d}
            else:
                r, priv = {'ok': False, 'why': 'unknown step'}, {}
        except Exception as e:
            r, priv = {'ok': False, 'why': type(e).__name__}, {'err': repr(e)}
        r['step'], r['wall_s'] = whole, round(time.time() - t0, 1)
        private[whole] = dict(priv, public=r)
        bad += 0 if r.get('ok') else 1
        r = clean(dict(r), user)
        if 'why' in r:
            r['why'] = str(r['why'])[:120]
        public.append(r)
        print(json.dumps(r, ensure_ascii=False))
        sys.stdout.flush()
    data = json.dumps(private, ensure_ascii=False, default=str).encode('utf-8')
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode='w') as t:
        info = tarfile.TarInfo('result.json'); info.size = len(data); t.addfile(info, io.BytesIO(data))
    from drop_crypt import encrypt
    open(out, 'wb').write(encrypt(b.getvalue(), open(HERE + '/key.pub.pem', 'rb').read()))
    return 1 if bad and c.get('strict') else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2]))
