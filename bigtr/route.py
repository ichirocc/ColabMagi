"""つなぎ先（Colab・Kaggle）で起きたことの意味を引く手本。python3 bigtr/test_route.py
アプリの中の仲介（スマホ版の Route など）は、同じ入力にこれと同じ答えを返す。表は bigtr/route.json、見本は bigtr/route_fixtures.json。
どちらへ送るかを選ぶのは仲介（アプリの仕様書 第24部）。ここが決めるのは「その返りが何を意味するか」だけ:
  use = 使える / wait = 待つ / retry = 同じ行き先でやり直す / switch = いまは使えない（自動なら残りをもう一方へ）
  sentence = その文の問題（どこへも回さずスマホの中の訳）/ person = 人の操作か設定が要る（それまでは switch と同じ）
会話の最中の文は、use 以外のどれでも待たせない（その文はスマホの中の訳を使う）。
見本を作り直す: python3 bigtr/route.py fixtures > bigtr/route_fixtures.json"""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(os.path.join(HERE, 'route.json'), encoding='utf-8'))
CLASSES = tuple(T['class'])


def colab_health(health):
    """/health の返り（dict）の意味。返りが無い（橋が届かない、時間切れ）ときは None を渡す。"""
    if not isinstance(health, dict):
        return T['colab']['silent']
    if 'error' in health:
        return colab_reply(health)
    return T['colab']['phase'].get(health.get('phase'), 'switch')


def colab_reply(reply, health=None):
    """/translate や合図の返り（dict）の意味。返りが無いときは None。not_ready は、返りの phase（無ければ health の phase）で引く。"""
    if not isinstance(reply, dict):
        return T['colab']['silent']
    code = reply.get('error')
    if code is None:
        return 'use'
    c = T['colab']['error'].get(code, 'switch')            # 知らない言葉は「いまは使えない」に倒す
    if c != 'phase':
        return c
    phase = reply.get('phase') or (health or {}).get('phase')
    c = T['colab']['phase'].get(phase, 'switch')
    return 'switch' if c == 'use' else c                   # 「準備できた」と言いながら断った: 食い違いなので使わない


def kaggle_push(http, body=None):
    """置いたときの返りの意味。http = HTTP の番号（つながらなければ 0）、body = 返りの JSON（dict。読めなければ None）。"""
    p = T['kaggle']['push']
    if not http:
        return p['net']
    if str(http) in p:
        return p[str(http)]
    if http >= 500:
        return p['5xx']
    b = body if isinstance(body, dict) else {}
    if b.get('invalidKernelSources') or b.get('invalidDatasetSources'):
        return p['sources']                                # しまったエンジンかモデルが見つからない
    if http // 100 != 2 or b.get('error'):
        return p['other']
    return 'use'


def kaggle_status(status):
    """状態の言葉（大文字でも小文字でも）の意味。読めない・空は wait（次にもう一度見る）。"""
    s = str(status or '').lower()
    for word in ('complete', 'error', 'cancel', 'running', 'queued'):
        if word in s:
            return T['kaggle']['status'][word]
    return 'wait'


def kaggle_job(job):
    """状態が「終わり」になったあとの、出力の job.json（dict。無ければ None）の意味。"""
    if not isinstance(job, dict):
        return 'switch'                                    # 終わったのに job.json が無い: 思わぬ止まり方
    if job.get('stage') == 'done':
        return T['kaggle']['job']['done']
    if job.get('stage') == 'failed':
        return T['kaggle']['job'].get(job.get('why'), 'switch')
    return 'switch'                                        # 途中の段のまま終わった


def kaggle_line(line):
    """返事のファイルの、その文の行（dict）の意味。その文の行が無ければ None を渡す。"""
    if not isinstance(line, dict):
        return 'switch'
    if 'error' not in line:
        return 'use'
    c = colab_reply(line)
    return 'switch' if c in ('wait', 'retry') else c       # まとめ訳は 1 回きり: 待つ・やり直すは、その回では無い


def millis(text):
    """Kaggle の時間の書き方 "104426.378s" を、ミリ秒の整数にする（端数の出方を言語でそろえるため）。読めなければ None。"""
    m = re.match(r'^\s*(\d+(?:\.\d+)?)\s*s\s*$', str(text if text is not None else ''))
    return int(round(float(m.group(1)) * 1000)) if m else None


def kaggle_left_s(quota):
    """GetAcceleratorQuotaStatistics の返りから、GPU の残りの秒（整数）。読めなければ None。押さえられている分（timeReserved）も引く。"""
    g = (quota or {}).get('gpuQuota') if isinstance(quota, dict) else None
    if not isinstance(g, dict):
        return None
    used, total = millis(g.get('timeUsed')), millis(g.get('totalTimeAllowed'))
    if used is None or total is None:
        return None
    return max(0, total - used - (millis(g.get('timeReserved')) or 0)) // 1000      # 秒の整数（切り捨て）


def kaggle_need_s(max_min):
    """上限が max_min 分の回を送る前に、残っていてほしい秒（立ち上がりと後片付けの分を足す）。"""
    return max(T['limits']['kaggle_min_left_s'], (int(max_min) + 5) * 60)


def kaggle_time(quota, max_min=15):
    """送る前の確かめ: 残りが足りれば use、足りなければ switch。残りが読めないときは use（送ってみて、返りで判断する）。"""
    left = kaggle_left_s(quota)
    if left is None:
        return T['kaggle']['left']['unknown']
    return T['kaggle']['left']['enough' if left >= kaggle_need_s(max_min) else 'short']


FUNCS = {'colab_health': colab_health, 'colab_reply': colab_reply, 'kaggle_push': kaggle_push, 'kaggle_status': kaggle_status,
         'kaggle_job': kaggle_job, 'kaggle_line': kaggle_line, 'kaggle_left_s': kaggle_left_s, 'kaggle_time': kaggle_time}


def fixtures():
    """アプリの試験用の見本: 入力と、そのときの答え。アプリが同じ入力から出した答えは、これと同じであること。"""
    q = lambda used, total='108000s', res='0s': {'quotaRefreshTime': '2027-01-02T00:00:00Z',
                                                   'gpuQuota': {'timeUsed': used, 'timeReserved': res, 'totalTimeAllowed': total}}
    ins = [('colab_health', [None])] + [('colab_health', [{'v': 1, 'phase': p, 'ready': p == 'ready'}]) for p in T['colab']['phase']] + \
          [('colab_health', [{'v': 1, 'phase': 'warp'}]), ('colab_health', [{'v': 1, 'error': 'too_many'}])] + \
          [('colab_reply', [None]), ('colab_reply', [{'v': 1, 'id': 's1', 'text': '…'}])] + \
          [('colab_reply', [{'v': 1, 'error': e, 'id': 's1'}]) for e in T['colab']['error'] if e != 'not_ready'] + \
          [('colab_reply', [{'v': 1, 'error': 'not_ready', 'phase': p, 'id': 's1'}]) for p in T['colab']['phase']] + \
          [('colab_reply', [{'v': 1, 'error': 'not_ready', 'id': 's1'}, {'v': 1, 'phase': 'load'}]),
           ('colab_reply', [{'v': 1, 'error': 'not_ready', 'id': 's1'}]), ('colab_reply', [{'v': 1, 'error': 'new_word'}]),
           ('colab_reply', [{'v': 1, 'error': 'too_big', 'gpu_gb': 16.1, 'why': 'gpu'}])] + \
          [('kaggle_push', [h, b]) for h, b in ((0, None), (200, {'ref': 'x', 'versionNumber': 3}), (200, {'error': 'something'}),
                                                (200, {'invalidKernelSources': ['a/b']}), (400, {'error': 'x'}), (401, None), (403, {}),
                                                (404, {}), (429, {}), (500, None), (503, {}))] + \
          [('kaggle_status', [s]) for s in ('QUEUED', 'running', 'COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED', 'cancelRequested', '', None, 'NEW_SCRIPT')] + \
          [('kaggle_job', [j]) for j in (None, {'stage': 'done', 'job': 'j1'}, {'stage': 'failed', 'why': 'source'}, {'stage': 'failed', 'why': 'engine'},
                                         {'stage': 'failed', 'why': 'batch'}, {'stage': 'failed', 'why': 'time'}, {'stage': 'failed', 'why': 'new'},
                                         {'stage': 'failed'}, {'stage': 'batch'}, {'stage': 'engine'})] + \
          [('kaggle_line', [x]) for x in (None, {'v': 1, 'id': 's1', 'text': '…'}, {'v': 1, 'id': 's1', 'error': 'too_long'},
                                          {'v': 1, 'id': 's1', 'error': 'lang'}, {'v': 1, 'id': 's1', 'error': 'not_ready'},
                                          {'v': 1, 'id': 's1', 'error': 'busy'}, {'v': 1, 'id': 's1', 'error': 'internal'},
                                          {'v': 1, 'error': 'bad_request'})] + \
          [('kaggle_left_s', [x]) for x in (q('104426.378s'), q('0s'), q('108000s'), q('109000s'), q('100000s', res='900s'), q('x'), {}, None,
                                            {'gpuQuota': {'timeUsed': '10s'}})] + \
          [('kaggle_time', [x, m]) for x, m in ((q('104426.378s'), 15), (q('106801s'), 15), (q('106800s'), 15), (q('104426.378s'), 60),
                                                (q('0s'), 60), (None, 15), (q('108000s'), 10))]
    return {'about': 'bigtr/route.py fixtures（bigtr/route.json から作る。表を変えたら作り直す）', 'v': T['v'], 'limits': T['limits'],
            'cases': [{'f': f, 'in': a, 'out': FUNCS[f](*a)} for f, a in ins]}


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['fixtures']:
        print(json.dumps(fixtures(), ensure_ascii=False, indent=1))
