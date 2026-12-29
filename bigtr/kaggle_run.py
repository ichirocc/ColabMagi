"""本物の Kaggle に対して、アプリと同じ呼び方で道を確かめる（GitHub Actions の中で動かす。鍵は Actions の秘密から読む）。
  python3 bigtr/kaggle_run.py bigtr/kaggle_run.json <暗号化した結果の出力先>
公開の記録に出すのは、段ごとの秒数・状態・HTTP の番号・答えの項目名だけ。利用者名、URL、答えの中身は、暗号化した結果にだけ入れる。
steps: echo-new（公式と同じ呼び方）/ echo-old（以前の呼び方）/ quota。どれも GPU を使わない。訳すのは作り物の例文だけ。"""
import io, json, os, sys, tarfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kaggle_api, kaggle_job

SLUG = 'magi-bigtr-check'


def clean(o, user):
    return json.loads(json.dumps(o, ensure_ascii=False, default=str).replace(user, 'U')) if user else o


def echo(api, form, user, sha):
    api.form = form
    body = kaggle_job.push_body(user, kaggle_job.sample_lines(), echo=True, slug=SLUG, ref=sha or kaggle_job.REF, max_min=10)
    r = kaggle_api.run(api, body, want=('replies.jsonl', 'times.json'), poll_s=5, max_s=1500)
    files = {k: v.decode('utf-8', 'replace') for k, v in r.pop('files').items()}
    rep = [json.loads(x) for x in files.get('replies.jsonl', '').split('\n') if x.strip()]
    r['replies_ok'] = len([x for x in rep if str(x.get('text', '')).startswith('試し（')]) == 4
    try:
        tm = json.loads(files['times.json'])['times']
        r['times'] = tm
        r['start_after_push_s'] = tm['t_start'] - r['t_pushed']          # 置いてから、Kaggle の中で動き出すまで
        r['save_after_end_s'] = round(r['done_s'] - r['push_s'] - (tm['t_end'] - r['t_pushed']), 1)   # 動き終えてから、終わりの印が見えるまで
    except Exception:
        pass
    extra = {}
    if form == 'old' and 'done_s' in r:
        code, data = api.fetch_old(SLUG, 'replies.jsonl')
        r['old_download'] = [code, len(data)]
    return r, {'files': files, 'extra': extra}


def main(conf, out):
    c = json.load(open(conf))
    user, token = os.environ.get('KAGGLE_USERNAME', ''), os.environ.get('KAGGLE_API_TOKEN', '')
    if not user or not token:
        print('鍵か利用者名がありません'); return 1
    basic = c.get('auth') == 'basic'
    api = kaggle_api.Api(user, key=token) if basic else kaggle_api.Api(user, token=token)
    public, private, bad = [], {}, 0
    for step in c.get('steps', []):
        t0 = time.time()
        try:
            if step.startswith('echo-'):
                r, priv = echo(api, step[5:], user, os.environ.get('GITHUB_SHA'))
            elif step == 'quota':
                q = api.quota()
                r, priv = {'ok': not q.get('error'), 'http': q.get('_http'), 'keys': sorted(q)[:20]}, {'raw': q}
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
    data = json.dumps(private, ensure_ascii=False, default=str).encode('utf-8')
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode='w') as t:
        info = tarfile.TarInfo('result.json'); info.size = len(data); t.addfile(info, io.BytesIO(data))
    from drop_crypt import encrypt
    open(out, 'wb').write(encrypt(b.getvalue(), open(HERE + '/key.pub.pem', 'rb').read()))
    return 1 if bad and c.get('strict') else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2]))
