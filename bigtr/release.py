"""Colab の機械を返す（止める合図・使わない時間・上限で仲立ちが止まったあとに呼ぶ）。python3 bigtr/test_release.py

Colab の公式の返し方 google.colab.runtime.unassign() は、機械の中の管理係（環境変数 TBE_RUNTIME_ADDR）へ POST /unassign を 1 回送り、
200 なら画面側の接続を切る。時間切れが無く、応答も残らないので、効かなかったときに何が起きたかが分からない。
ここでは同じ頼みを、時間切れ付きで、機械が消えるまで間をあけて繰り返し、応答を控える（受け口が様子と一緒に返す）。
画面側の接続は切らない: 返事が続く間は「まだ返っていない」と、アプリが見分けられるようにする。会話の文は扱わない。
"""
import os
import threading
import time

WAITS = (3, 5, 10, 20, 30, 60)          # やり直しまでの間（秒）。最後の間隔を、そのあとも続ける
KEEP = 20                               # 控えておく回数（新しい順に残す）


def post_unassign(addr=None, timeout=10):
    """返す頼みを 1 回送る。返り: 応答コード（200 = 受け付けた）、管理係の場所が分からなければ 'no_addr'、届かなければ例外の名前。"""
    addr = addr or os.environ.get('TBE_RUNTIME_ADDR')
    if not addr:
        return 'no_addr'
    url = 'http://%s/unassign' % addr
    try:
        try:
            import httplib2                      # 公式の関数と同じ道具（Colab には入っている）。違いは時間切れを付けることだけ
        except ImportError:
            httplib2 = None
        if httplib2 is not None:
            resp, _ = httplib2.Http(timeout=timeout).request(url, 'POST')
            return int(resp.status)
        import urllib.error
        import urllib.request
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                    urllib.request.Request(url, data=b'', method='POST'), timeout=timeout) as r:
                return int(r.status)
        except urllib.error.HTTPError as e:
            return int(e.code)
    except Exception as e:
        return type(e).__name__


class Release:
    """返す頼みを、機械が消えるまで繰り返す係。start() は 1 度だけ効く。state() は様子（数と応答だけ）。"""

    def __init__(self, post=post_unassign, clock=time.time, sleep=time.sleep, waits=WAITS, limit=None):
        self.post, self.clock, self.sleep, self.waits, self.limit = post, clock, sleep, tuple(waits), limit
        self.t0, self.n, self.tries, self.thread, self.off = None, 0, [], None, False

    def start(self):
        if self.t0 is not None:
            return self
        self.t0 = self.clock()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def once(self):
        if self.t0 is None:
            self.t0 = self.clock()
        t = self.clock()
        try:
            code = self.post()
        except Exception as e:                   # 送る関数そのものの思わぬ失敗でも、繰り返しは止めない
            code = type(e).__name__
        self.n += 1
        self.tries = (self.tries + [[round(t - self.t0, 1), code, round(self.clock() - t, 2)]])[-KEEP:]
        return code

    def cancel(self):
        """繰り返しをやめる（止めたあと機械が返らないまま、同じ機械で使い直すとき）。"""
        self.off = True

    def run(self):
        i = 0
        while (self.limit is None or i < self.limit) and not self.off:      # 返れば機械ごと消えるので、ここは自然に終わる
            self.once()
            self.sleep(self.waits[min(i, len(self.waits) - 1)])
            i += 1

    def state(self):
        """様子: n = 送った回数、last = 最後の応答（200 か、番号か、失敗の名前）、ok = 200 を受けた回数、
        ago_s = 最後に送ってからの秒、since_s = 返し始めてからの秒。まだ返し始めていなければ None。"""
        if self.t0 is None:
            return None
        now, tries = self.clock(), list(self.tries)
        last = tries[-1] if tries else None
        return {'n': self.n, 'last': last[1] if last else None, 'ok': len([x for x in tries if x[1] == 200]), 'off': self.off,
                'ago_s': int(now - self.t0 - last[0]) if last else None, 'since_s': int(now - self.t0)}
