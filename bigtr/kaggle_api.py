"""Kaggle の公式 API を呼ぶ手本（標準の部品だけ）。アプリの Java はこれと同じ形で呼ぶ。python3 bigtr/test_kaggle_api.py
送り方は公式クライアント（kagglesdk 0.1.40 / kaggle 2.2.6）の中身に合わせた:
  すべて POST https://api.kaggle.com/v1/kernels.KernelsApiService/<Method>、本文は JSON（Content-Type: application/json）
    SaveKernel               置いて動かす。本文 = kaggle_job.push_body(...)。答え {ref, url, versionNumber, error, invalid…Sources}
    GetKernelSessionStatus   本文 {userName, kernelSlug}。答え {status, failureMessage}
    ListKernelSessionOutput  本文 {userName, kernelSlug}。答え {files: [{url, fileName}], log, nextPageToken}
    GetAcceleratorQuotaStatistics   GPU の残り
    GetKernel                本文 {userName, kernelSlug}。答え {metadata: {machineShape, enableGpu, kernelDataSources, currentVersionNumber…}}
    DeleteKernel             本文 {userName, kernelSlug}。置いた物を版の記録ごと消す
  動いている物を止める呼び方（CancelKernelSession）は、止める相手の番号が公開の答えに出てこないので使えない。
  歯止めは、本文の sessionTimeoutSeconds と、スクリプト自身の上限の時間。
  出力のファイルは files[].url（署名つき）を、認証を付けずに GET する。
  認証: 新しい形の鍵 = Authorization: Bearer <鍵>。古い形 = Basic 利用者名:鍵。
form='old' は以前の形（https://www.kaggle.com/api/v1/kernels/…）。今も通るかを確かめるためだけに残してある。
鍵は呼ぶ側が渡す。この部品は鍵も答えの中身も画面に出さない。"""
import base64, json, time, urllib.error, urllib.parse, urllib.request

NEW = 'https://api.kaggle.com/v1/kernels.KernelsApiService/'
OLD = 'https://www.kaggle.com/api/v1/kernels/'
UA = 'kaggle-api/v1.7.0'


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


class Api:
    def __init__(self, user, token=None, key=None, form='new', new=NEW, old=OLD, timeout=60):
        self.user, self.form, self.new, self.old, self.timeout = user, form, new, old, timeout
        self.auth = 'Bearer ' + token if token else 'Basic ' + base64.b64encode(('%s:%s' % (user, key)).encode()).decode()
        self.plain = urllib.request.build_opener(_NoRedirect)       # 転送は自分で追う（転送先へ鍵を送らないため）

    def _http(self, url, body=None, auth=True):
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode('utf-8')
        h = {'User-Agent': UA}
        if data is not None:
            h['Content-Type'] = 'application/json'
        if auth:
            h['Authorization'] = self.auth
        req = urllib.request.Request(url, data=data, headers=h, method='POST' if data is not None else 'GET')
        try:
            with self.plain.open(req, timeout=self.timeout) as f:
                return f.status, f.read(), dict(f.headers)
        except urllib.error.HTTPError as e:
            return e.code, e.read(), dict(e.headers)
        except Exception as e:                                       # 通信が切れた、名前が引けない、時間切れ
            return 0, type(e).__name__.encode(), {}

    def _json(self, code, raw):
        try:
            o = json.loads(raw.decode('utf-8'))
        except Exception:
            o = {}
        if not isinstance(o, dict):
            o = {'value': o}
        if code != 200 or (isinstance(o.get('code'), int) and o['code'] >= 400):
            o.setdefault('error', o.get('message') or 'http %d' % code)
        o['_http'] = code
        return o

    def call(self, method, body):
        code, raw, _ = self._http(self.new + method, body)
        return self._json(code, raw)

    def push(self, body):
        if self.form == 'old':
            code, raw, _ = self._http(self.old + 'push', body)
            return self._json(code, raw)
        return self.call('SaveKernel', body)

    def status(self, slug):
        """(状態を小文字にした物, 失敗の説明, 生の答え)。状態は queued / running / complete / error / cancel… のどれかを含む。"""
        if self.form == 'old':
            q = urllib.parse.urlencode({'userName': self.user, 'kernelSlug': slug})
            code, raw, _ = self._http(self.old + 'status?' + q)
            o = self._json(code, raw)
        else:
            o = self.call('GetKernelSessionStatus', {'userName': self.user, 'kernelSlug': slug})
        s = str(o.get('status') or '').lower()
        if not s and o.get('_http') == 200 and not o.get('error'):
            s = 'queued'                             # 順番待ちの間は、答えに状態の項目が無い（一覧の最初の値は JSON に書かれない）。GPU が混むと、これが何分も続く
        return s, o.get('failureMessage') or o.get('error') or '', o

    def queued_shape(self, slug):
        """順番待ちの間の答えを、新しい呼び方と以前の呼び方（アプリはこちらで聞く）で見比べる。項目の名前と、番号と、状態の値だけを返す。"""
        was, r = self.form, {}
        for form in ('new', 'old'):
            self.form = form
            o = self.status(slug)[2]
            r[form] = {'http': o.get('_http'), 'keys': sorted(k for k in o if k != '_http'), 'status': o.get('status')}
        self.form = was
        return r

    def outputs(self, slug):
        """出力の一覧 [(名前, 署名つきの URL)] と、生の答え。"""
        if self.form == 'old':
            q = urllib.parse.urlencode({'userName': self.user, 'kernelSlug': slug})
            code, raw, _ = self._http(self.old + 'output?' + q)
            o = self._json(code, raw)
        else:
            o = self.call('ListKernelSessionOutput', {'userName': self.user, 'kernelSlug': slug})
        return [(f.get('fileName') or '', f.get('url') or '') for f in o.get('files') or []], o

    def fetch(self, url, hops=4):
        """署名つきの URL から受け取る。認証は付けない。(HTTP の番号, 中身)"""
        for _ in range(hops):
            code, raw, head = self._http(url, auth=False)
            loc = head.get('Location') or head.get('location')
            if code in (301, 302, 303, 307, 308) and loc:
                url = urllib.parse.urljoin(url, loc)
                continue
            return code, raw
        return 0, b''

    def fetch_old(self, slug, name):
        """以前の形: output/download/<利用者>/<名前>/<ファイル> は転送を返す。転送先へは認証を付けない。"""
        code, raw, head = self._http('%soutput/download/%s/%s/%s' % (self.old, self.user, slug, urllib.parse.quote(name)))
        loc = head.get('Location') or head.get('location')
        if code in (301, 302, 303, 307, 308) and loc:
            return self.fetch(urllib.parse.urljoin(self.old, loc))
        return code, raw

    def quota(self):
        return self.call('GetAcceleratorQuotaStatistics', {})

    def get(self, slug):
        """置いてある物の設定（どの機械で動くか、つないだ物、今の版）。答えの metadata を返す。"""
        o = self.call('GetKernel', {'userName': self.user, 'kernelSlug': slug})
        return dict(o.get('metadata') or {}, _http=o.get('_http'), **({'error': o['error']} if o.get('error') else {}))

    def delete(self, slug):
        """置いた物を、版の記録ごと消す（用件の文を Kaggle に残さないため）。"""
        return self.call('DeleteKernel', {'userName': self.user, 'kernelSlug': slug})


def done(status):
    return 'complete' in status


def failed(status):
    return 'error' in status or 'cancel' in status


def run(api, body, want=('replies.jsonl',), poll_s=5, max_s=1800, sleep=time.sleep, now=time.time, put=True, peek=None):
    """置く → 終わるまで状態を見る → 出力を受け取る。各段の秒数を返す（合計の時間をつかむための時計）。
    put=False は、前に置いた物の続きから見る（置き直さない）。peek は、順番待ちに入ったときに 1 度だけ呼ぶ。"""
    slug = body['slug'].split('/', 1)[1]
    t0 = now()
    r = {'ok': False, 'stage': 'push', 'seen': [], 'files': {}}
    p = api.push(body) if put else {'_http': 0}
    r['push_s'] = round(now() - t0, 1)
    r['push'] = {k: p.get(k) for k in ('_http', 'error', 'versionNumber', 'invalidKernelSources', 'invalidDatasetSources') if p.get(k)}
    r['t_pushed'] = int(now())
    if p.get('error'):
        return r
    r['stage'], last, bad = 'wait', None, 0
    while True:
        s, why, raw = api.status(slug)
        t = round(now() - t0, 1)
        if s != last:
            r['seen'].append([t, s or 'http %s' % raw.get('_http')])
            last = s
        if peek and s == 'queued' and 'queued_shape' not in r:
            r['queued_shape'] = peek(slug)
        if 'running' in s and 'running_s' not in r:
            r['running_s'] = t
        if done(s):
            r['done_s'] = t
            break
        if failed(s):
            r['why'] = why[:300]
            return r
        bad = 0 if s else bad + 1
        if bad >= 8 or t > max_s:                                    # 状態が 8 回続けて読めない、または時間切れ
            r['why'] = 'status' if bad >= 8 else 'timeout'
            return r
        sleep(poll_s)
    r['stage'] = 'list'
    files, raw = api.outputs(slug)
    r['list_s'] = round(now() - t0, 1)
    r['names'] = sorted(n for n, _ in files)[:50]
    r['names_n'] = len(files)
    if raw.get('error'):
        r['why'] = str(raw['error'])[:300]
        return r
    r['stage'] = 'fetch'
    for name, url in files:
        if name in want:
            code, data = api.fetch(url)
            if code == 200:
                r['files'][name] = data
    r['total_s'] = round(now() - t0, 1)
    r['ok'] = all(w in r['files'] for w in want[:1])
    if r['ok']:
        r['stage'] = 'done'
    return r
