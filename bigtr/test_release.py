"""機械を返す係（release.py）の机上検証。python3 bigtr/test_release.py"""
import sys, os, threading, time, http.server
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import release

T = []
def t(f): T.append(f); return f


class Clock:
    def __init__(self): self.now = 1000.0; self.naps = []
    def __call__(self): return self.now
    def sleep(self, s): self.naps.append(s); self.now += s


def serve(codes, hang=0.0):
    """偽の管理係: 呼ばれるたびに codes の次の番号を返す（hang 秒は返事をしない）。"""
    seen = []
    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.path, self.headers.get('Content-Length')))
            time.sleep(hang)
            self.send_response(codes[min(len(seen), len(codes)) - 1]); self.send_header('Content-Length', '0'); self.end_headers()
        def log_message(self, *a): pass
    s = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, seen, '127.0.0.1:%d' % s.server_address[1]


@t
def 返す頼みは_公式と同じ場所へ_POSTで送る():
    s, seen, addr = serve([200])
    assert release.post_unassign(addr) == 200
    assert seen[0][0] == '/unassign', seen
    s.shutdown()

@t
def 断られたら番号が_届かなければ名前が返る():
    s, seen, addr = serve([503, 403])
    assert release.post_unassign(addr) == 503 and release.post_unassign(addr) == 403
    s.shutdown()
    assert isinstance(release.post_unassign('127.0.0.1:9'), str)          # だれも聞いていない場所
    old = os.environ.pop('TBE_RUNTIME_ADDR', None)
    assert release.post_unassign() == 'no_addr'
    if old: os.environ['TBE_RUNTIME_ADDR'] = old

@t
def 返事が来なくても_時間切れで戻る():
    s, seen, addr = serve([200], hang=3.0)
    t0 = time.time(); r = release.post_unassign(addr, timeout=0.5); dt = time.time() - t0
    assert isinstance(r, str) and dt < 2.0, (r, dt)                       # 固まらない
    s.shutdown()

@t
def 機械が消えるまで_間をあけて繰り返す():
    c = Clock(); codes = iter([503, 'timeout', 200, 200, 200, 200, 200, 200, 200])
    r = release.Release(post=lambda: next(codes), clock=c, sleep=c.sleep, limit=9)
    assert r.state() is None                                              # 返し始める前
    r.t0 = c(); r.run()
    assert c.naps == [3, 5, 10, 20, 30, 60, 60, 60, 60], c.naps           # 間隔は伸びて、最後は 60 秒おき
    st = r.state()
    assert st['n'] == 9 and st['last'] == 200 and st['ok'] == 7 and st['since_s'] == 308 and st['ago_s'] == 60, st
    assert r.tries[0][:2] == [0.0, 503] and r.tries[1][1] == 'timeout'

@t
def 送る関数が思わぬ失敗をしても_繰り返しは止まらない():
    c = Clock(); n = [0]
    def post():
        n[0] += 1
        if n[0] < 3: raise OSError('x')
        return 200
    r = release.Release(post=post, clock=c, sleep=c.sleep, limit=4); r.t0 = c(); r.run()
    assert [x[1] for x in r.tries] == ['OSError', 'OSError', 200, 200], r.tries

@t
def 控えは新しい_20_回分だけ():
    c = Clock()
    r = release.Release(post=lambda: 500, clock=c, sleep=c.sleep, limit=30); r.t0 = c(); r.run()
    assert r.n == 30 and len(r.tries) == 20 and r.state()['ok'] == 0

@t
def start_は_1_度だけ効く():
    n = []
    r = release.Release(post=lambda: n.append(1) or 200, sleep=lambda s: time.sleep(0.5), limit=1)
    a = r.start(); th = r.thread; r.start()
    assert a is r and r.thread is th
    th.join(2)
    assert len(n) == 1 and r.state()['last'] == 200

bad = 0
for f in T:
    try:
        f(); print('OK  ', f.__name__)
    except AssertionError as e:
        bad += 1; print('NG  ', f.__name__, '|', str(e)[:300])
print('release: %d 件%s' % (len(T), ' OK' if not bad else ' 中 %d 件が NG' % bad))
sys.exit(1 if bad else 0)
