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
  delete-check … 試しに使った物を消す"""
import io, json, os, sys, tarfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kaggle_api, kaggle_job

SLUG = 'magi-bigtr-check'
GPU_SLUG = 'magi-bigtr-check-gpu'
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
    r = kaggle_api.run(api, kaggle_job.dry_body(user, mode=mode, ref=ref, job=job, slug=SLUG), want=('dry.json',), poll_s=5, max_s=1700)
    files = texts(r)
    d = load(files, 'dry.json')
    r['dry'] = d
    r['invalid_sources'] = len((r.get('push') or {}).get('invalidKernelSources') or [])
    try:
        r['start_after_push_s'] = d['t0'] - r['t_pushed']                # つないだ物があるときの、動き出すまでの時間
    except Exception:
        pass
    r['ok'] = bool(r.get('ok') and d.get('ok') and d.get('job') == job)
    return r, {'dry': d}


def main(conf, out):
    c = json.load(open(conf))
    user, token = os.environ.get('KAGGLE_USERNAME', ''), os.environ.get('KAGGLE_API_TOKEN', '')
    if not user or not token:
        print('鍵か利用者名がありません'); return 1
    basic = c.get('auth') == 'basic'
    api = kaggle_api.Api(user, key=token) if basic else kaggle_api.Api(user, token=token)
    ref = os.environ.get('GITHUB_SHA') or kaggle_job.REF
    public, private, bad = [], {}, 0
    for step in c.get('steps', []):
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
            elif step == 'delete-check':
                d = api.delete(SLUG)
                r, priv = {'ok': not d.get('error'), 'http': d.get('_http')}, {'raw': d}
            else:
                r, priv = {'ok': False, 'why': 'unknown step'}, {}
        except Exception as e:
            r, priv = {'ok': False, 'why': type(e).__name__}, {'err': repr(e)}
        r['step'], r['wall_s'] = step, round(time.time() - t0, 1)
        private[step] = dict(priv, public=r)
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
