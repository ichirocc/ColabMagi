"""つなぎ先の失敗の表（route.json）と手本（route.py）の机上検証。python3 bigtr/test_route.py"""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import proto, route

n = 0
def ok(cond, what):
    global n
    n += 1
    assert cond, what

T = route.T
C = set(T['class'])
# 1. 表の形: 仲立ちが返しうる言葉は全部、表に意味がある（言葉を足したのに表を直し忘れると、ここで止まる）
ok(set(T['colab']['error']) == set(proto.ERRORS), set(T['colab']['error']) ^ set(proto.ERRORS))
ok(all(v in C or v == 'phase' for v in T['colab']['error'].values()), 'colab.error')
ok(set(T['colab']['phase']) == {'idle', 'download', 'load', 'ready', 'error', 'stopping', 'stopped'}, 'phases')
for part in ('phase',):
    ok(all(v in C for v in T['colab'][part].values()), part)
for part in ('push', 'status', 'job', 'left'):
    ok(all(v in C for v in T['kaggle'][part].values()), part)
ok(T['colab']['silent'] in C and T['can'] == {'colab': ['live', 'batch'], 'kaggle': ['batch']}, 'can')
# 2. まとめ訳のひな形が job.json に書く「失敗の理由」は全部、表にある
tmpl = open(os.path.join(HERE, 'kaggle_scripts', 'batch.py.tmpl'), encoding='utf-8').read()
import re
whys = set(re.findall(r'why="(\w+)"', tmpl)) | set(re.findall(r'why = (?:why or )?"(\w+)"', tmpl)) | set(re.findall(r'== 0 else "(\w+)"', tmpl))
ok(whys == set(T['kaggle']['job']) - {'done'}, whys ^ (set(T['kaggle']['job']) - {'done'}))
# 3. 意味の決まり
ok(route.colab_health(None) == 'switch' and route.colab_reply(None) == 'switch', '返りが無い')
ok(route.colab_health({'phase': 'ready'}) == 'use' and route.colab_health({'phase': 'load'}) == 'wait', 'health')
ok(route.colab_reply({'error': 'not_ready', 'phase': 'ready'}) == 'switch', '準備できたと言いながら断った')
ok(all(route.colab_reply({'error': e}) == 'sentence' for e in ('too_long', 'lang', 'expired', 'bad_request')), '文の問題は回さない')
ok(route.kaggle_line({'error': 'busy'}) == 'switch' and route.kaggle_line(None) == 'switch' and route.kaggle_line({'id': 'a', 'text': 'x'}) == 'use', 'line')
ok(route.kaggle_push(200, {'versionNumber': 1}) == 'use' and route.kaggle_push(0) == 'retry' and route.kaggle_push(401) == 'person', 'push')
ok(route.kaggle_status('CANCEL_ACKNOWLEDGED') == 'switch' and route.kaggle_status('') == 'wait', 'status')
ok(route.kaggle_job({'stage': 'done'}) == 'use' and route.kaggle_job({'stage': 'batch'}) == 'switch', 'job')
# 4. 残りの時間: 本物の Kaggle の返りの形（2026-12-30 に読んだ値）
q = {'quotaRefreshTime': '2027-01-02T00:00:00Z', 'gpuQuota': {'timeUsed': '104426.378s', 'timeReserved': '0s', 'totalTimeAllowed': '108000s'}}
ok(route.kaggle_left_s(q) == 3573 and isinstance(route.kaggle_left_s(q), int), route.kaggle_left_s(q))
ok(route.kaggle_need_s(15) == 1200 and route.kaggle_need_s(10) == 1200 and route.kaggle_need_s(60) == 3900, 'need')
ok(route.kaggle_time(q, 15) == 'use' and route.kaggle_time(q, 60) == 'switch' and route.kaggle_time(None) == 'use', 'time')
ok(route.kaggle_left_s({'gpuQuota': {'timeUsed': '108000.4s', 'totalTimeAllowed': '108000s'}}) == 0, '使い切り')
# 5. 見本は、表と手本から作った物と同じ（作り直し忘れを見つける）
want = json.dumps(route.fixtures(), ensure_ascii=False, indent=1) + '\n'
ok(open(os.path.join(HERE, 'route_fixtures.json'), encoding='utf-8').read() == want, 'route_fixtures.json を作り直す: python3 bigtr/route.py fixtures > bigtr/route_fixtures.json')
fx = route.fixtures()
ok(len(fx['cases']) >= 80 and all(c['out'] in C or c['f'] == 'kaggle_left_s' for c in fx['cases']), 'cases')
ok({c['f'] for c in fx['cases']} == set(route.FUNCS), 'どの関数にも見本がある')
# 6. 手本は標準の部品だけで動く（アプリへ写しやすい形）
r = subprocess.run([sys.executable, '-I', '-c', 'import sys; sys.path.insert(0, %r); import route; print(route.kaggle_time(None))' % HERE], capture_output=True, text=True)
ok(r.stdout.strip() == 'use', r.stderr[-300:])
print('route: %d 件 OK' % n)
