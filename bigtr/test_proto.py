"""取り決め v1・コマンド v1 の机上検証。python3 bigtr/test_proto.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from proto import Hub, crc, CMDS

MODELS = [{'id': 'plamo31', 'size_gb': 17.2, 'caps': ['glossary', 'history', 'style']},
          {'id': 'tg27', 'size_gb': 16.9, 'caps': []},
          {'id': 'hymt3', 'size_gb': 60.1, 'caps': []}]
OWN = [('ja', 'ne', 'あ'), ('ja', 'vi', 'い')]
calls = []


def fake(src, tgt, text, extra):
    calls.append((text, extra))
    return '[%s>%s]%s' % (src, tgt, text)


def hub(**kw):
    del calls[:]
    return Hub(MODELS, kw.pop('translate', fake), boot='b1', own=OWN, **kw)


def cmd(h, name, args=None, by='app', req=None, now=0, client='a'):
    cmd.n += 1
    return h.handle('/cmd', {'v': 1, 'req': req or 'c-%d' % cmd.n, 'cmd': name,
                             'args': args or {}, 'by': by}, now, client)
cmd.n = 0


def tr(h, i, text='こんにちは', now=0, **more):
    b = {'v': 1, 'id': i, 'src': 'ja', 'tgt': 'ne', 'text': text}
    b.update(more)
    return h.handle('/translate', b, now)


def ready(h, model='plamo31', now=0):
    r = cmd(h, 'prepare', {'model': model}, by='user', now=now)
    assert r['state'] == 'accepted', r
    h.advance_job(); h.advance_job()
    assert h.phase == 'ready', (h.phase, h.error)
    return h

T = []
def t(f):
    T.append(f); return f

@t
def 典型の流れ():
    h = hub()
    assert h.handle('/health', {'v': 1}, 0)['phase'] == 'idle'
    assert tr(h, 'u1')['error'] == 'not_ready'
    r = cmd(h, 'prepare', {'model': 'plamo31'}, by='user')
    assert r['phase'] == 'download' and r['job']
    assert h.handle('/health', {'v': 1}, 1)['ready'] is False
    h.advance_job(); assert h.phase == 'load'
    h.advance_job(); assert h.phase == 'ready'
    r = tr(h, 'u1')
    assert r['text'] == '[ja>ne]こんにちは' and r['model'] == 'plamo31' and r['boot'] == 'b1'
    r = cmd(h, 'stop', by='user', now=60)
    assert r['bye'] and h.phase == 'stopped'
    assert tr(h, 'u2', now=61)['error'] == 'not_ready'

@t
def 本人が押したときだけ():
    h = hub()
    for c in ('prepare', 'switch', 'stop', 'fetch', 'rekey', 'forget', 'extend', 'set'):
        assert cmd(h, c, {'model': 'plamo31'})['error'] == 'needs_user', c
    assert h.phase == 'idle'

@t
def 同じ番号は一度だけ():
    h = hub()
    a = cmd(h, 'prepare', {'model': 'plamo31'}, by='user', req='x')
    b = cmd(h, 'prepare', {'model': 'plamo31'}, by='user', req='x')
    a.pop('st', None); b.pop('st', None)
    assert a == b and h.jobs == 1
    ready2 = hub(); ready(ready2)
    n = len(calls)
    r1 = tr(ready2, 'u1'); r2 = tr(ready2, 'u1')
    r1.pop('st', None); r2.pop('st', None)
    assert r1 == r2 and len(calls) == n + 1

@t
def 重い操作は一つ():
    h = hub()
    cmd(h, 'prepare', {'model': 'plamo31'}, by='user')
    r = cmd(h, 'switch', {'model': 'tg27'}, by='user')
    assert r['error'] == 'busy' and r['job'] == 'j-1'

@t
def 載らないモデル():
    h = hub()
    assert cmd(h, 'prepare', {'model': 'hymt3'}, by='user')['error'] == 'too_big'
    m = {x['id']: x for x in cmd(h, 'models')['models']}
    assert m['hymt3']['fits'] is False and m['plamo31']['fits'] is True

@t
def GPU_の世代で動かせないモデルは落とす前に断る():
    with_g = MODELS + [{'id': 'g', 'size_gb': 8.4, 'caps': [], 'min_cap': 8.0}]      # 大きさは小さいが、世代 8.0 以上の GPU が要る
    def on(**kw):
        return Hub(with_g, fake, boot='b1', own=OWN, **kw)
    old = on(vram_gb=16.1, gpu_cap=7.5)                                             # T4
    m = {x['id']: x for x in cmd(old, 'models')['models']}
    assert m['g']['fits'] is False and m['g']['why'] == 'gpu'
    assert m['tg27']['fits'] is False and 'why' not in m['tg27']                     # 大きさで載らないものには付けない（これまでどおり）
    r = cmd(old, 'prepare', {'model': 'g'}, by='user')
    assert r['error'] == 'too_big' and r['why'] == 'gpu' and r['gpu_gb'] == 16.1 and old.job is None and old.phase == 'idle'
    assert cmd(old, 'fetch', {'model': 'g'}, by='user')['error'] == 'too_big'        # 落とすだけの頼みも同じ
    new = on(vram_gb=24.153, gpu_cap=8.9)                                           # L4
    m = {x['id']: x for x in cmd(new, 'models')['models']}
    assert m['g']['fits'] is True and 'why' not in m['g']
    assert cmd(new, 'prepare', {'model': 'g'}, by='user')['state'] == 'accepted'
    unknown = on(vram_gb=16.1)                                                      # 世代が読めなかった: 世代では断らない
    assert {x['id']: x for x in cmd(unknown, 'models')['models']}['g']['fits'] is True
    assert cmd(unknown, 'prepare', {'model': 'g'}, by='user')['state'] == 'accepted'

@t
def GPU_の大きさと準備の残りの目安():
    h = hub(vram_gb=24.153)                                                        # L4: 23034 MiB = 24.153 GB（10 進）
    assert h.handle('/health', {'v': 1}, 0)['gpu_gb'] == 24.2
    assert cmd(h, 'prepare', {'model': 'hymt3'}, by='user')['gpu_gb'] == 24.2      # 載らない断りにも、今の GPU の大きさ
    none = hub(vram_gb=0)                                                          # GPU が付いていない: 0 と分かる
    assert none.handle('/health', {'v': 1}, 0)['gpu_gb'] == 0
    r = cmd(none, 'prepare', {'model': 'tg27'}, by='user')
    assert r['error'] == 'too_big' and r['gpu_gb'] == 0
    assert cmd(h, 'prepare', {'model': 'plamo31'}, by='user', now=10)['state'] == 'accepted'
    r = h.handle('/health', {'v': 1}, 11)
    assert 'eta_s' not in r and 'step' not in r                                    # 訳す係がまだ何も知らせていない: 省く
    h.note_progress('install', 0, 12)
    r = h.handle('/health', {'v': 1}, 60)
    assert r['step'] == 'install' and 'eta_s' not in r and r['phase'] == 'download'   # 入れる段の長さは分からない: 段の名前だけ
    h.note_progress('download', 0, 100)
    h.note_progress('download', 1, 103)
    assert 'eta_s' not in h.handle('/health', {'v': 1}, 103)                       # 進みが少ないうちは言わない
    h.note_progress('download', 25, 130)
    r = h.handle('/health', {'v': 1}, 130)
    assert r['step'] == 'download' and r['progress'] == 25 and r['eta_s'] == 90, r  # 30 秒で 25% → 残り 75% は 90 秒
    h.advance_job()
    h.note_progress('load', 0, 140)
    assert 'eta_s' not in h.handle('/health', {'v': 1}, 140)
    h.note_progress('load', 25, 200)
    r = h.handle('/health', {'v': 1}, 200)
    assert r['step'] == 'load' and r['eta_s'] == 180, r                            # 訳す係の目安 240 秒のうち 60 秒たった
    h.note_progress('load', 99, 381)
    assert 'eta_s' not in h.handle('/health', {'v': 1}, 381)                       # 目安を過ぎたら、分からないので省く
    h.advance_job()
    r = h.handle('/health', {'v': 1}, 400)
    assert r['ready'] and 'eta_s' not in r and 'step' not in r and 'job' not in r
    h2 = hub()
    h2.downloaded.add('plamo31')                                                   # 落としてある物の続き: 途中からの進みは、始めの値を引いて見積もる
    cmd(h2, 'fetch', {'model': 'tg27'}, by='user', now=0)
    h2.note_progress('download', 40, 0); h2.note_progress('download', 50, 20)
    assert h2.handle('/health', {'v': 1}, 20)['eta_s'] == 100
    h2.note_progress('download', 50, 20); h2.job = None
    h2.note_progress('download', 60, 30)                                           # 仕事が無いときの知らせは何もしない
    assert h2.eta_s(30) is None

@t
def 自己点検に落ちたら準備完了にしない():
    h = hub(translate=lambda s, t_, x, e: '')
    cmd(h, 'prepare', {'model': 'plamo31'}, by='user')
    h.advance_job(); h.advance_job()
    assert h.phase == 'error' and h.error == 'selftest'
    assert tr(h, 'u1')['error'] == 'not_ready'
    assert cmd(h, 'prepare', {'model': 'tg27'}, by='user')['state'] == 'accepted'

@t
def 落とすのに失敗してもやり直せる():
    h = hub()
    cmd(h, 'prepare', {'model': 'plamo31'}, by='user')
    h.advance_job(ok=False, error='download')
    assert h.phase == 'error'
    assert cmd(h, 'prepare', {'model': 'plamo31'}, by='user')['state'] == 'accepted'

@t
def 使わないと止まる():
    h = ready(hub())
    assert 'warn' not in h.handle('/health', {'v': 1}, 60)
    assert h.handle('/health', {'v': 1}, 26 * 60)['warn'] == 'stop_soon'
    cmd(h, 'ping', now=26 * 60)
    assert 'warn' not in h.handle('/health', {'v': 1}, 27 * 60)
    h.tick(57 * 60); assert h.phase == 'stopped'

@t
def 上限で止まり延長できる():
    h = ready(hub())
    for m in range(1, 56, 5):
        cmd(h, 'ping', now=m * 60)
    assert h.handle('/health', {'v': 1}, 56 * 60)['warn'] == 'stop_soon'
    cmd(h, 'extend', {'min': 15}, by='user', now=56 * 60)
    cmd(h, 'ping', now=61 * 60)
    assert h.phase == 'ready'
    h.tick(76 * 60); assert h.phase == 'stopped'

@t
def 様子を見るだけでは延びない():
    h = ready(hub())
    for m in range(1, 40):
        h.handle('/health', {'v': 1}, m * 60); cmd(h, 'status', now=m * 60)
    assert h.phase == 'stopped'

@t
def 用語集と前の会話():
    h = ready(hub())
    cmd(h, 'glossary', {'items': [['インスリン', 'X']]})
    r = tr(h, 'u1')
    assert 'glossary' in r['used'] and calls[-1][1]['glossary'] == [['インスリン', 'X']]
    r = tr(h, 'u2')
    assert 'history' not in r['used'] and calls[-1][1]['history'] == []   # 仲立ちは前の文を持たない: 添えられなければ渡さない
    rows = [{'src': 'ja', 'text': 'お茶をどうぞ', 'tgt': 'ne', 'out': 'चिया लिनुहोस्'}, {'src': 'ne', 'text': 'धन्यवाद', 'tgt': 'ja', 'out': 'ありがとう'}]
    r = tr(h, 'u2b', history=rows)
    assert 'history' in r['used'] and calls[-1][1]['history'] == rows
    assert 'お茶' not in repr(h.history) + repr(h.done) + repr(h.undelivered)   # 添えられた前の文は、訳す係へ渡すだけで持たない
    assert cmd(h, 'reset')['cleared'] == 4
    r = tr(h, 'u3')
    assert r['used'] == []

@t
def 前の文は形の合う行だけを新しい方から渡す():
    from proto import clean_history, HIST_CHARS
    ok = {'src': 'ja', 'text': 'あ', 'tgt': 'ne', 'out': 'क'}
    assert clean_history(None) == [] and clean_history('x') == [] and clean_history([1, 'a', None, {}]) == []
    bad = [dict(ok, src='xx'), dict(ok, tgt='ja'), dict(ok, text=''), dict(ok, out='  '), dict(ok, text=5), {'src': 'ja', 'tgt': 'ne'}]
    assert clean_history(bad + [ok]) == [ok]
    assert clean_history([dict(ok, more=1)]) == [ok]                       # 知らない項目は写さない
    rows = [dict(ok, text='文%d' % i) for i in range(9)]
    assert [r['text'] for r in clean_history(rows)] == ['文%d' % i for i in range(3, 9)]   # 新しい方から 6 件、古い順のまま
    long = [dict(ok, text='あ' * 260, out='क' * 260), dict(ok, text='い' * 50, out='ख' * 50)]
    assert [r['text'][0] for r in clean_history(long)] == ['い']            # 合わせて 600 字を超える分は、古い方から捨てる
    assert clean_history([dict(ok, text='あ' * (HIST_CHARS + 1))]) == []
    # 形の合わない添え物でも、訳そのものは断らない。機能の無いモデルには渡さない
    h = ready(hub())
    r = tr(h, 'u1', history='ちがう形')
    assert r['text'] == '[ja>ne]こんにちは' and r['used'] == [] and calls[-1][1]['history'] == []
    r = tr(h, 'u2', history=[ok], options='ちがう形')
    assert r['used'] == ['history'] and calls[-1][1]['options'] == {}
    h = ready(hub(), 'tg27')
    r = tr(h, 'u1', history=[ok])
    assert r['used'] == [] and calls[-1][1]['history'] == []
    # 裏で訳す形（預かった文）でも、同じ添え物が訳す係へ渡る
    h = ready(hub())
    atr(h, 'u5', 5, 'こんにちは', history=[ok], glossary=[['a', 'b']])
    q = h.inflight[('a', 'u5')]
    assert h.extra_for(q)['history'] == [ok] and h.extra_for(q)['glossary'] == [['a', 'b']]
    assert h.finish('u5', 1)['used'] == ['glossary', 'history']

@t
def 長すぎて入らないと係が答えた文は_その文だけ断る():
    from proto import TooLong
    def long(src, tgt, text, extra):
        if len(text) > 5:
            raise TooLong()
        return '[%s>%s]%s' % (src, tgt, text)
    h = ready(hub(translate=long))
    r = tr(h, 'u1', text='ながいながい文')
    assert r['error'] == 'too_long' and r['id'] == 'u1' and h.phase == 'ready'
    assert tr(h, 'u2', text='はい')['text'] == '[ja>ne]はい'

@t
def 機能の無いモデルは使ったと言わない():
    h = ready(hub(), 'tg27')
    r = tr(h, 'u1', glossary=[['a', 'b']], options={'style': 'polite'})
    assert r['used'] == [] and calls[-1][1]['glossary'] == []

@t
def 言い直し():
    h = ready(hub())
    tr(h, 'u1'); tr(h, 'u2', replaces='u1')
    assert [x['id'] for x in h.history] == ['u2']

@t
def 電波が切れて戻る():
    h = ready(hub())
    tr(h, 'u1', seq=1); tr(h, 'u2', seq=2); tr(h, 'u3', seq=3)
    r = cmd(h, 'pending', {'since': 1})
    assert [x['id'] for x in r['results']] == ['u2', 'u3']
    tr(h, 'u4', seq=4, ack=3)
    assert sorted(h.undelivered) == [4]

@t
def 切れた文と古い文():
    h = ready(hub())
    assert tr(h, 'u1', sum=crc('こんにち'))['error'] == 'bad_sum'
    assert tr(h, 'u1', sum=crc('こんにちは'))['text']
    assert tr(h, 'u2', now=100, sent_at=10, ttl_ms=24000)['error'] == 'expired'
    assert tr(h, 'u3', text='あ' * 2001)['error'] == 'too_long'
    assert h.handle('/translate', {'v': 1, 'id': 'u4', 'src': 'ja', 'tgt': 'en', 'text': 'a'}, 0)['error'] == 'lang'

@t
def 混んだら急ぎだけ通す():
    h = ready(hub()); h.queue = 4
    r = tr(h, 'u1', text='あ' * 61)
    assert r['error'] == 'busy' and r['retry_after_ms']
    assert tr(h, 'u2', text='あ' * 61, urgent=True)['text']
    assert tr(h, 'u3', text='はい')['text']            # 短い文は window が 0 でも通る
    assert h.handle('/health', {'v': 1}, 0)['window'] == 0

@t
def 止めるとき残りを返す():
    h = ready(hub())
    tr(h, 'u1', seq=1); tr(h, 'u2', seq=2)
    r = cmd(h, 'stop', by='user')
    assert [x['id'] for x in r['results']] == ['u1', 'u2'] and r['bye']

@t
def 切り替えと先に落とす():
    h = ready(hub())
    assert cmd(h, 'fetch', {'model': 'tg27'}, by='user')['state'] == 'accepted'
    assert h.phase == 'ready' and tr(h, 'u1')['text']
    h.advance_job()
    assert 'tg27' in h.downloaded and h.phase == 'ready'
    r = cmd(h, 'switch', {'model': 'tg27'}, by='user')
    assert r['phase'] == 'load'
    assert tr(h, 'u2')['error'] == 'not_ready'
    h.advance_job()
    assert h.phase == 'ready' and tr(h, 'u2')['model'] == 'tg27'

@t
def 使用中のモデルは消せない():
    h = ready(hub())
    assert cmd(h, 'forget', {'model': 'plamo31'}, by='user')['error'] == 'busy'

@t
def 取りやめ():
    h = hub()
    cmd(h, 'prepare', {'model': 'plamo31'}, by='user')
    assert cmd(h, 'cancel', by='user')['state'] == 'cancelled' and h.phase == 'idle'
    assert cmd(h, 'cancel')['state'] == 'nothing'

@t
def 五台目は断る():
    h = ready(hub())
    for c in 'bcd':
        assert cmd(h, 'ping', client=c)['ok']
    assert cmd(h, 'ping', client='e')['error'] == 'too_many'
    assert cmd(h, 'ping', client='e', now=700)['ok']

@t
def 知らない項目と古い版():
    h = ready(hub())
    assert tr(h, 'u1', future_field=123, another={'x': 1})['text']
    assert h.handle('/translate', {'v': 2, 'id': 'u', 'src': 'ja', 'tgt': 'ne', 'text': 'a'}, 0)['error'] == 'bad_request'
    assert cmd(h, 'future_cmd')['error'] == 'unknown_cmd'
    assert set(c['cmd'] for c in cmd(h, 'help')['cmds']) == set(CMDS)

@t
def 訳の確かめと印():
    h = ready(hub())
    tr(h, 'u1')
    assert cmd(h, 'back', {'id': 'u1'})['text']
    assert cmd(h, 'alt', {'id': 'u1'})['text']
    cmd(h, 'mark', {'id': 'u1', 'kind': 'neg'})
    assert cmd(h, 'stats')['marks'] == {'neg': 1}
    assert cmd(h, 'back', {'id': 'nope'})['error'] == 'expired'

@t
def 文を残さない():
    h = ready(hub())
    tr(h, 'u1', text='秘密の文', seq=1)
    assert '秘密の文' not in repr(h.history) and '秘密の文' not in repr(cmd(h, 'stats'))
    cmd(h, 'stop', by='user')
    assert '秘密の文' not in repr(h.undelivered) + repr(h.history) + repr(h.glossary)

@t
def 止まったあとに同じ文が残らない():
    h = ready(hub())
    tr(h, 'u1', text='秘密の文')
    cmd(h, 'stop', by='user')
    assert '秘密の文' not in repr(h.done), '止めても訳の控え(done)が残る'

@t
def 言い直しの前の訳が控えから消える():
    h = ready(hub())
    tr(h, 'u1', text='秘密の文', seq=1); tr(h, 'u2', seq=2, ack=2)
    assert 'u1' not in h.done, '受け取り済みの訳を持ち続ける'

@t
def どの段階でも終了できる():
    for step in range(3):
        h = hub()
        cmd(h, 'prepare', {'model': 'plamo31'}, by='user')
        for _ in range(step):
            h.advance_job()
        r = cmd(h, 'stop', by='user')
        assert r['bye'] and h.phase == 'stopped' and h.job is None and h.model is None, step
    h = hub(); cmd(h, 'prepare', {'model': 'plamo31'}, by='user'); h.advance_job(ok=False, error='oom')
    assert cmd(h, 'stop', by='user')['bye']
    h = ready(hub()); tr(h, 'u1', seq=1)
    assert cmd(h, 'stop', {'mode': 'now'}, by='user')['results'] == []
    assert cmd(h, 'stop', by='user')['error'] == 'not_ready'

@t
def 一往復目から訳せる():
    h = ready(hub())
    r = h.handle('/translate', {'v': 1, 'id': 'u1', 'src': 'ja', 'tgt': 'ne', 'text': 'a'}, 0)
    assert r['text'] and r['boot'] == 'b1' and r['st']['phase'] == 'ready'

@t
def 言語は省略できる():
    h = ready(hub())
    tr(h, 'u1')
    r = h.handle('/translate', {'v': 1, 'id': 'u2', 'text': 'b'}, 1)
    assert r['text'] == '[ja>ne]b'
    h2 = ready(hub())
    assert h2.handle('/translate', {'v': 1, 'id': 'u1', 'text': 'b'}, 1)['error'] == 'bad_request'

@t
def まとめ送り():
    h = ready(hub())
    r = h.handle('/x', {'v': 1, 'frames': [
        {'path': '/cmd', 'body': {'req': 'g1', 'cmd': 'glossary', 'args': {'items': [['a', 'b']]}}},
        {'path': '/translate', 'body': {'id': 'u1', 'src': 'ja', 'tgt': 'ne', 'text': 'x', 'seq': 1}},
        {'path': '/translate', 'body': {'id': 'u2', 'text': 'y', 'seq': 2, 'ack': 1}},
        {'path': '/cmd', 'body': {'req': 'm1', 'cmd': 'mark', 'args': {'kind': 'neg'}}}]}, 0)
    assert len(r['replies']) == 4 and r['st']['phase'] == 'ready'
    assert 'glossary' in r['replies'][1]['used'] and r['replies'][2]['text'] == '[ja>ne]y'
    assert sorted(h.undelivered) == [2]

@t
def 用語集の照合():
    h = ready(hub())
    g = cmd(h, 'glossary', {'items': [['a', 'b']]})['gsum']
    assert 'need' not in tr(h, 'u1', gsum=g)
    h2 = ready(hub())
    assert tr(h2, 'u1', gsum=g)['need'] == ['glossary']

@t
def 新しい会話と訳し戻しの相乗り():
    h = ready(hub())
    tr(h, 'u1')
    r = tr(h, 'u2', new_talk=True, check='back')
    assert 'history' not in r['used'] and r['back'] == '[ne>ja][ja>ne]こんにちは'

@t
def 準備が切り替えを兼ねる():
    h = ready(hub())
    r = cmd(h, 'prepare', {'model': 'tg27'}, by='user')
    assert r['state'] == 'accepted' and h.phase == 'download'
    h.advance_job(); h.advance_job()
    assert h.model == 'tg27' and h.phase == 'ready'

@t
def 再接続は待ちなしで訳せる():
    h = ready(hub())
    g = cmd(h, 'glossary', {'items': [['a', 'b']]})['gsum']
    tr(h, 'u1', seq=1)
    # 電波が切れて戻る: 握手も様子見もなしで、覚えている boot と gsum を付けて訳を送る
    r = tr(h, 'u2', seq=2, ack=1, boot='b1', gsum=g, now=40)
    assert r['text'] and 'rebooted' not in r and 'need' not in r and 'boot' not in r
    # Colab が作り直されていた場合: 同じ 1 往復で分かり、次の便で用語集を置き直す
    h2 = Hub(MODELS, fake, boot='b2', own=OWN); ready(h2)
    r = tr(h2, 'u3', seq=3, ack=2, boot='b1', gsum=g, now=50)
    assert r['text'] and r['rebooted'] and r['need'] == ['glossary']
    # まだ準備中なら同じ 1 往復で分かる（端末内へ）
    h3 = Hub(MODELS, fake, boot='b3', own=OWN)
    r = tr(h3, 'u4', boot='b1')
    assert r['error'] == 'not_ready' and r['st']['phase'] == 'idle'

@t
def 固定のデータを先に預ける():
    h = hub()
    cmd(h, 'prepare', {'model': 'plamo31'}, by='user')
    # 落としている間に預けられる（待ち時間を使う）
    r = cmd(h, 'preload', {'parts': {'glossary': [['インスリン', 'X']] * 3, 'keep': ['N1'],
                                     'defaults': {'style': 'polite'}}})
    ps = r['psum']; assert r['counts'] == {'glossary': 3, 'keep': 1, 'defaults': 1}
    h.advance_job(); h.advance_job()
    r = tr(h, 'u1', psum=ps)                      # 以後は文だけ送る
    assert set(r['used']) == {'glossary', 'style'} and 'need' not in r and h._st(0)['psum'] == ps
    assert calls[-1][1]['keep'] == ['N1'] and calls[-1][1]['options'] == {'style': 'polite'}
    assert tr(h, 'u2', psum=ps, options={'style': 'plain'}) and calls[-1][1]['options'] == {'style': 'plain'}
    # 作り直された Colab には預け直しが要ると 1 往復で分かる
    h2 = ready(hub())
    assert tr(h2, 'u1', psum=ps)['need'] == ['preload']
    # 止めたら消える
    cmd(h, 'stop', by='user'); assert h.pre == {} and h.psum == 0
    assert cmd(hub(), 'preload', {'parts': {'rules': []}})['error'] == 'bad_request'

@t
def 返事の要らない用件と混み始めの印():
    h = ready(hub())
    r = h.handle('/x', {'v': 1, 'frames': [
        {'path': '/cmd', 'noreply': True, 'body': {'req': 'm1', 'cmd': 'mark', 'args': {'kind': 'num'}}},
        {'path': '/cmd', 'noreply': True, 'body': {'req': 'm2', 'cmd': 'mark', 'args': {'kind': 'bad'}}},
        {'path': '/translate', 'body': {'id': 'u1', 'src': 'ja', 'tgt': 'ne', 'text': 'x'}}]}, 0)
    assert len(r['replies']) == 2 and r['replies'][0]['error'] == 'bad_request' and r['replies'][1]['text']
    assert h.marks == {'num': 1} and 'slow' not in r['st']
    h.queue = 2
    assert tr(h, 'u2')['st']['slow'] is True
    assert 'st' not in tr(h, 'u3')                 # 変わっていない状態はくり返さない

def order(h, now):
    return [k[1] for k in h.order(now)]

def atr(h, i, seq, text, now=0, **more):
    return tr(h, i, text=text, now=now, seq=seq, **dict(more, **{'async': True}))

@t
def 先頭詰まりを避ける():
    h = ready(hub())
    long_ = 'ながい申し送り' * 20
    assert atr(h, 'u1', 1, long_)['state'] == 'accepted'       # 受け口はすぐ返る
    assert atr(h, 'u2', 2, 'はい', now=1)['state'] == 'accepted'
    assert atr(h, 'u3', 3, '転倒です', now=1)['state'] == 'accepted'
    assert order(h, 2) == ['u2', 'u3', 'u1']                     # 短い文が先
    # 長い文が訳している最中でも、様子・合図・印は待たされない
    assert h.handle('/health', {'v': 1}, 2)['ready'] and cmd(h, 'ping', now=2)['ok']
    assert cmd(h, 'pending', now=2)['results'] == []
    h.finish('u2', 3); h.finish('u3', 4)
    r = cmd(h, 'pending', now=4)['results']                     # 後から来た短い文を先に受け取れる
    assert [x['id'] for x in r] == ['u2', 'u3'] and ('a', 'u1') in h.inflight
    h.finish('u1', 9)
    r = cmd(h, 'pending', {'got': [2, 3]}, now=9)['results']   # 受け取った番号だけ知らせる（抜けた 1 は残る）
    assert [x['id'] for x in r] == ['u1']
    assert cmd(h, 'pending', {'got': [1]}, now=9)['results'] == [] and h.undelivered == {}

@t
def 長く待った文は繰り上がる():
    h = ready(hub())
    atr(h, 'u1', 1, 'ながい申し送り' * 20, now=0, sent_at=0)
    atr(h, 'u2', 2, 'はい', now=11, sent_at=11)
    assert order(h, 11) == ['u1', 'u2']
    atr(h, 'u3', 3, 'そこそこの長さの文です', now=11, sent_at=11, urgent=True)
    assert order(h, 11)[0] == 'u3'

@t
def 訳している最中でも止められる():
    h = ready(hub())
    atr(h, 'u1', 1, 'ながい' * 50)
    r = cmd(h, 'stop', by='user', now=1)
    assert r['bye'] and h.inflight == {} and h.finish('u1', 2) is None

@t
def 同じ文を二度受け付けない():
    h = ready(hub())
    atr(h, 'u1', 1, 'a'); atr(h, 'u1', 1, 'a')
    assert h.queue == 1
    h.finish('u1', 1)
    assert h.queue == 0 and atr(h, 'u1', 1, 'a')['text']        # 訳し終えた後の送り直しは結果が返る

@t
def 開き直したアプリの番号が前の回とぶつかっても混ざらない():
    # magi.628〜636 は、文の番号（u-1…）と合図の番号（c-1…）を、アプリを開くたびに 1 から数える
    h = ready(hub())
    n = len(calls)
    assert tr(h, 'u-1', text='薬を飲みましたか', seq=1)['text'] == '[ja>ne]薬を飲みましたか'
    r = tr(h, 'u-1', text='今日は休みです', seq=1, now=30)             # 開き直したあとの、別の文
    assert r['text'] == '[ja>ne]今日は休みです' and len(calls) == n + 2, '前の回の別の文の訳が返る'
    assert [x['text'] for x in cmd(h, 'pending', now=31)['results']] == ['[ja>ne]今日は休みです']      # 届けていない前の訳も残さない
    again = tr(h, 'u-1', text='今日は休みです', seq=1, now=32); again.pop('st', None); r.pop('st', None)
    assert again == r and len(calls) == n + 2                          # 同じ文の送り直しは、これまでどおり訳し直さない
    assert tr(h, 'u-1', text='今日は休みです', now=33, src='ja', tgt='vi')['text'] == '[ja>vi]今日は休みです'   # 言語の組が違っても別の文
    assert '_fp' not in again and '_at' not in again                   # 控えの印は外へ出さない
    assert '今日は休みです' not in repr({k: v for k, v in h.done['u-1'].items() if k != 'text'}).replace('[ja>vi]今日は休みです', '')   # 見分けの印に、元の文そのものは持たない
    # 待っている文（まだ訳していない）も、同じ番号で別の文が来たら入れ替える
    h = ready(hub())
    atr(h, 'u-2', 2, '古い文'); assert atr(h, 'u-2', 2, '新しい文', now=1)['state'] == 'accepted' and h.queue == 1 and h.cur.qn == 1
    assert h.inflight[('a', 'u-2')]['text'] == '新しい文' and h.finish('u-2', 2)['text'] == '[ja>ne]新しい文'
    # 合図: 同じ req でも別の合図なら実行する。止める合図は必ず実行する
    h = hub()
    a = cmd(h, 'prepare', {'model': 'plamo31'}, by='user', req='c-1'); h.advance_job(); h.advance_job()
    b = cmd(h, 'stop', by='user', req='c-1', now=5)
    assert a['state'] == 'accepted' and b.get('bye') and h.phase == 'stopped', '前の答えだけ返って、止まらない'
    h = ready(hub())
    assert cmd(h, 'stop', by='app', req='c-9')['error'] == 'needs_user' and h.phase == 'ready'      # 本人の合図でない「止める」は今までどおり断る
    s1 = cmd(h, 'status', req='c-2', now=1); s2 = cmd(h, 'status', req='c-2', now=125)
    assert s1['used_min'] == 0 and s2['used_min'] == 2                             # 様子は、同じ番号でも毎回いまの物を返す
    e1 = cmd(h, 'extend', {'min': 15}, by='user', req='c-4', now=10); m = h.max_min
    e2 = cmd(h, 'extend', {'min': 15}, by='user', req='c-4', now=12)
    assert h.max_min == m and e1['stop_at'] == e2['stop_at']                       # 通信の送り直し（同じ合図・同じ中身・すぐ）は 1 回だけ動く
    cmd(h, 'extend', {'min': 15}, by='user', req='c-4', now=10 + 61); assert h.max_min == m + 15   # 時間が空いた同じ番号は、新しい合図
    cmd(h, 'extend', {'min': 30}, by='user', req='c-4', now=10 + 62); assert h.max_min == m + 45   # 中身が違えば、新しい合図
    # 合図の控えは端末ごと（ほかの端末の同じ番号とぶつからない）
    h = ready(hub())
    ccmd(h, 'p1', 'extend', {'min': 15}); m = h.max_min
    h.handle('/cmd', {'v': 1, 'req': 'k1', 'cmd': 'extend', 'args': {'min': 15}, 'by': 'user'}, 0, 'p1'); m1 = h.max_min
    h.handle('/cmd', {'v': 1, 'req': 'k1', 'cmd': 'extend', 'args': {'min': 15}, 'by': 'user'}, 1, 'p2')
    assert m1 == m + 15 and h.max_min == m + 30
    cmd(h, 'ping', now=200); assert h.seen_req == {} or all(200 - r[1] <= 60 for r in h.seen_req.values())   # 古い控えは持ち続けない

@t
def 開き直したあとに残る控えで_別の訳や古い答えを返さない():
    # 2 度目の机上検証（12-30）で見つけた、同じ形の残り
    # 1) 同じ番号・同じ文でも、モデルを替えたあとは訳し直す（前のモデルの訳を、いまのモデルの訳として返さない）
    def by_model(src, tgt, text, extra):
        calls.append((text, extra)); return '%s:%s' % (h.model, text)
    h = hub(translate=by_model); ready(h, 'plamo31')
    assert tr(h, 'u-1', text='こんにちは')['text'] == 'plamo31:こんにちは'
    ready(h, 'tg27', now=5)
    r = tr(h, 'u-1', text='こんにちは', now=6)
    assert r['text'] == 'tg27:こんにちは' and r['model'] == 'tg27', r
    n = len(calls)                                                        # 添えた物（設定、用語集など）が違う送りも、別の文として訳す
    tr(h, 'u-2', text='おはよう', now=7); tr(h, 'u-2', text='おはよう', now=8, options={'style': 'polite'})
    assert len(calls) == n + 2
    tr(h, 'u-2', text='おはよう', now=9, options={'style': 'polite'}); assert len(calls) == n + 2     # 同じ中身の送り直しは、訳し直さない
    # 2) 訳の控え（10 分）が消えたあとでも、届けていない前の訳を、同じ番号の新しい文の訳として渡さない
    h = ready(hub())
    atr(h, 'u-3', 3, '古い文'); h.finish('u-3', 1)                         # 訳し終えたが、アプリは取りに来なかった
    cmd(h, 'ping', now=300)                                               # アプリは使われ続けている（端末は去っていない）
    h.done.pop('u-3')                                                     # 訳の控えだけが先に消えた形
    assert [x['id'] for x in h.undelivered.values()] == ['u-3']
    assert atr(h, 'u-3', 1, '新しい文', now=301)['state'] == 'accepted'
    assert cmd(h, 'pending', now=302)['results'] == [], '前の文の訳が、新しい文の番号で渡る'
    h.finish('u-3', 303)
    assert [x['text'] for x in cmd(h, 'pending', now=304)['results']] == ['[ja>ne]新しい文']
    # 2b) 取りに来ないままの返りは、訳の控えと同じ 10 分で捨てる（ページが作り直されたあとなどに、いつまでも持たない）
    h = ready(hub())
    atr(h, 'u-4', 4, '古い文'); h.finish('u-4', 1)
    atr(h, 'u-5', 5, '別の文'); h.fail('u-5', 2)                            # 断りの返り（訳せなかった文）も同じ
    cmd(h, 'ping', now=300)
    assert sorted(x['id'] for x in h.undelivered.values()) == ['u-4', 'u-5']
    cmd(h, 'ping', now=650)
    assert 'u-4' not in h.done and not h.undelivered and not h.cur.held_at and cmd(h, 'pending', now=651)['results'] == []
    # 3) 受け付けたときに済ませた「受け取りました」（ack）を、訳し終えたときにもう一度当てない
    h = ready(hub())
    atr(h, 'u-9', 9, 'ながい文' * 30, ack=8)                                # 前の回の文が、まだ訳されずに待っている
    tr(h, 'u-1', text='みじかい', seq=1, now=1)                             # 開き直したあとの最初の文（番号は 1 から）。訳せたが、まだ受け取っていない
    h.finish('u-9', 2)
    ids = sorted(x['id'] for x in cmd(h, 'pending', now=3)['results'])
    assert ids == ['u-1', 'u-9'], ids                                     # 新しい文の訳の控えが、古い ack で消えない
    # 4) 預かったあとで断ることになった文も、取りに来る端末へ届く（待たせたままにしない）
    h = ready(hub())
    atr(h, 'u-4', 4, '文')
    cmd(h, 'prepare', {'model': 'tg27'}, by='user', now=1)                # 訳す前に、利用者がモデルを替えた
    r = h.finish('u-4', 2)
    assert r['error'] == 'not_ready' and r['seq'] == 4, r
    assert [(x['id'], x.get('error')) for x in cmd(h, 'pending', now=3)['results']] == [('u-4', 'not_ready')]
    # 5) 準備の合図: 同じ番号・同じ中身でも、前に始めた仕事がもう無ければ、もう一度実行する
    h = hub()
    a = cmd(h, 'prepare', {'model': 'plamo31'}, by='user', req='c-1')
    b = cmd(h, 'prepare', {'model': 'plamo31'}, by='user', req='c-1', now=1)   # 通信の送り直し: 仕事は続いている → 同じ答え（「混んでいます」と返さない）
    a.pop('st', None); b.pop('st', None); assert a == b and a['job'] == 'j-1' and h.jobs == 1
    cmd(h, 'cancel', req='c-2', now=2); assert h.phase == 'idle'
    c = cmd(h, 'prepare', {'model': 'plamo31'}, by='user', req='c-1', now=3)   # 開き直したあとの同じ番号: 取りやめたあとなので、新しく始める
    assert c['state'] == 'accepted' and c['job'] == 'j-2' and h.phase == 'download', c
    h.advance_job(ok=False, error='download')                              # 失敗したあとの同じ番号も、新しく始める
    d = cmd(h, 'prepare', {'model': 'plamo31'}, by='user', req='c-1', now=4)
    assert d['state'] == 'accepted' and d['job'] == 'j-3', d

import json as _json

@t
def 一通あたりの余分な量():
    h = ready(hub())
    tr(h, 'u0', boot='b1')
    text = 'お薬の時間です。'
    req = {'v': 1, 'id': 'u1', 'text': text, 'boot': 'b1', 'seq': 1}
    res = h.handle('/translate', req, 1)
    size = lambda o: len(_json.dumps(o, ensure_ascii=False, separators=(',', ':')).encode())
    up, down = size(req) - len(text.encode()), size(res) - len(res['text'].encode())
    assert 'st' not in res and 'boot' not in res
    assert up <= 60 and down <= 110, (up, down)
    一通あたりの余分な量.out = (up, down)

@t
def 間に合わない文は預からない():
    h = ready(hub()); h.note_speed(100, 10)          # 実測 10 字/秒
    r = atr(h, 'u1', 1, 'あ' * 40, deadline_ms=8000)
    assert r['state'] == 'accepted' and r['eta_ms'] == 4000
    r = atr(h, 'u2', 2, 'い' * 60, deadline_ms=8000)   # 前の 40 字のあと 60 字 → 10 秒かかる
    assert r['state'] == 'declined' and r['eta_ms'] == 10000 and ('a', 'u2') not in h.inflight
    r = atr(h, 'u3', 3, 'はい', deadline_ms=8000)      # 短い文は前に入れるので間に合う
    assert r['state'] == 'accepted' and r['eta_ms'] == 200
    assert h.queue == 2

@t
def 列の中で古くなった文は捨てる():
    h = ready(hub())
    atr(h, 'u1', 1, 'あ' * 40, now=0, deadline_ms=8000)
    r = h.finish('u1', 30)
    assert r['error'] == 'expired' and h.queue == 0
    assert cmd(h, 'pending', now=30)['results'][0]['error'] == 'expired'

@t
def 全二重_できた訳を押し出す():
    got = []
    h = ready(hub(push=lambda m: got.append(m) or True))
    assert h.handle('/health', {'v': 1}, 0)['push'] is True
    atr(h, 'u1', 1, 'ながい' * 30); atr(h, 'u2', 2, 'はい')
    h.finish('u2', 1)                                  # 送っている最中にも下りが届く
    atr(h, 'u3', 3, 'どうぞ', now=1)
    assert [m['result']['id'] for m in got] == ['u2'] and got[0]['result']['qms'] == 1000
    assert 2 in h.undelivered                          # 受け取りの知らせが来るまでは控える
    atr(h, 'u4', 4, 'x', now=2, ack=[2]); assert 2 not in h.undelivered

@t
def 下りの道が切れたら取りに来る形へ戻る():
    def broken(m): raise IOError()
    h = ready(hub(push=broken))
    atr(h, 'u1', 1, 'はい'); h.finish('u1', 1)
    assert h.push is None and h.handle('/health', {'v': 1}, 1)['push'] is False
    assert [x['id'] for x in cmd(h, 'pending', now=1)['results']] == ['u1']

@t
def 運び方が替わっても同じ会話が続く():
    h = ready(hub(carriers=('bridge', 'comm', 'http')))
    assert h.handle('/health', {'v': 1}, 0)['carriers'] == ['bridge', 'comm', 'http']
    tr(h, 'u1', seq=1)                                 # 橋で送る
    r = h.handle('/x', {'v': 1, 'frames': [{'path': '/translate', 'body': {'id': 'u2', 'text': 'b', 'seq': 2, 'ack': [1]}}]}, 1)
    assert r['replies'][0]['text'] == '[ja>ne]b' and [x['id'] for x in h.history] == ['u1', 'u2']   # 別の道でも続き

def ctr(h, c, i, text='こんにちは', now=0, **more):
    b = {'v': 1, 'id': i, 'src': 'ja', 'tgt': 'ne', 'text': text}; b.update(more)
    return h.handle('/translate', b, now, c)

@t
def 端末ごとに会話が混ざらない():
    h = ready(hub())
    ctr(h, 'p1', 'u1', seq=1); ctr(h, 'p2', 'u1', seq=1, src='vi', tgt='ja', text='xin chào')
    assert [x['id'] for x in h.sess['p1'].history] == ['u1'] and h.sess['p1'].history[0]['src'] == 'ja'
    assert h.sess['p2'].history[0]['src'] == 'vi'
    # 同じ id・同じ seq を別の端末が使ってもぶつからない
    assert ctr(h, 'p1', 'u1')['text'].startswith('[ja>ne]') and ctr(h, 'p2', 'u1', src='vi', tgt='ja', text='xin chào')['text'].startswith('[vi>ja]')
    # 言語の持ち越しも端末ごと
    assert ctr(h, 'p1', 'u2', text=None or 'a', **{})['text'] and h.handle('/translate', {'v': 1, 'id': 'u3', 'text': 'b'}, 0, 'p2')['text'] == '[vi>ja]b'
    # ほかの端末の訳は受け取れない
    r = h.handle('/cmd', {'v': 1, 'req': 'q1', 'cmd': 'pending'}, 0, 'p2')
    assert [x['id'] for x in r['results']] == ['u1'] and r['results'][0]['text'].startswith('[vi>ja]')
    assert 'st' not in r['results'][0]               # 控えた訳に古い状態が混ざらない
    # 新しい会話にしても、ほかの端末の会話は消えない
    ctr(h, 'p1', 'u9', new_talk=True)
    assert len(h.sess['p2'].history) == 2

@t
def 端末の間で公平に訳す():
    h = ready(hub())
    for i in range(3):
        h.handle('/translate', {'v': 1, 'id': 'L%d' % i, 'seq': i + 1, 'src': 'ja', 'tgt': 'ne', 'text': 'な' * 50, 'async': True}, 0, 'p1')
    h.handle('/translate', {'v': 1, 'id': 'M', 'seq': 1, 'src': 'ja', 'tgt': 'ne', 'text': 'な' * 55, 'async': True}, 0, 'p2')
    o = h.order(0)
    assert o.index(('p2', 'M')) == 1, o                 # 1 台が先に 3 文送っていても、もう 1 台の文は 2 番目
    got = []
    h.push = lambda m: got.append((m['client'], m['result']['id'])) or True
    for k in o: h.finish(k, 1)
    assert ('p2', 'M') in got and h.queue == 0 and h.sess['p1'].qn == 0

@t
def 一台が送りすぎても他の台は断られない():
    h = ready(hub())
    for i in range(8):
        r = h.handle('/translate', {'v': 1, 'id': 'L%d' % i, 'seq': i + 1, 'src': 'ja', 'tgt': 'ne', 'text': 'な' * 70, 'async': True}, 0, 'p1')
    assert r['error'] == 'busy'
    r = h.handle('/translate', {'v': 1, 'id': 'x', 'seq': 1, 'src': 'ja', 'tgt': 'ne', 'text': 'はい', 'async': True}, 0, 'p2')
    assert r['state'] == 'accepted'

@t
def 去った端末の持ち物は消える():
    h = ready(hub())
    ctr(h, 'p1', 'u1', seq=1, text='秘密の文')
    h.handle('/translate', {'v': 1, 'id': 'u2', 'seq': 2, 'src': 'ja', 'tgt': 'ne', 'text': 'x', 'async': True}, 0, 'p1')
    cmd(h, 'ping', client='p2', now=590); cmd(h, 'ping', client='p2', now=700)
    assert 'p1' not in h.sess and h.inflight == {} and h.queue == 0 and h.phase == 'ready'

@t
def 止めるのはどの端末からでも全部に効く():
    h = ready(hub())
    ctr(h, 'p1', 'u1', seq=1); ctr(h, 'p2', 'u1', seq=1)
    r = h.handle('/cmd', {'v': 1, 'req': 's', 'cmd': 'stop', 'by': 'user'}, 1, 'p2')
    assert r['bye'] and [x['id'] for x in r['results']] == ['u1'] and h.sess == {}
    assert ctr(h, 'p1', 'u2', now=2)['error'] == 'not_ready'

def ccmd(h, c, name, args=None, by='user', now=0):
    cmd.n += 1
    return h.handle('/cmd', {'v': 1, 'req': 'h-%d' % cmd.n, 'cmd': name, 'args': args or {}, 'by': by}, now, c)

@t
def ハブ_言語の組ごとに訳す係を分ける():
    eng = {'main': fake, 'm2': lambda s_, t_, x, e: 'M2:' + x}
    h = ready(hub(translate=eng))
    assert h.handle('/health', {'v': 1}, 0)['engines'] == ['m2', 'main']
    assert ccmd(h, 'a', 'route', {'routes': {'ja>vi': 'm2'}}, by='app')['error'] == 'needs_user'
    assert ccmd(h, 'a', 'route', {'routes': {'ja>vi': 'nope'}})['error'] == 'bad_request'
    assert ccmd(h, 'a', 'route', {'routes': {'ja>vi': 'm2'}})['ok']
    r = ctr(h, 'a', 'u1', tgt='vi'); assert r['text'] == 'M2:こんにちは' and r['via'] == 'm2'
    r = ctr(h, 'a', 'u2'); assert r['text'].startswith('[ja>ne]') and 'via' not in r

@t
def ハブ_係が倒れたら主の係へ回す():
    def boom(*a): raise RuntimeError()
    h = ready(hub(translate={'main': fake, 'm2': boom}))
    ccmd(h, 'a', 'route', {'routes': {'ja>vi': 'm2'}})
    r = ctr(h, 'a', 'u1', tgt='vi')
    assert r['text'] == '[ja>vi]こんにちは' and 'via' not in r      # 会話は止まらない
    assert h.handle('/health', {'v': 1}, 0)['engines'] == ['main']

@t
def ハブ_同じ会話を複数の端末で見る():
    got = []
    h = ready(hub(push=lambda m: got.append(m) or True))
    assert ccmd(h, 'p1', 'join', {'room': 'abc'})['error'] == 'bad_request'      # 短い合言葉は断る
    assert ccmd(h, 'p1', 'join', {'room': 'sakura-7'})['members'] == 1
    assert ccmd(h, 'p2', 'join', {'room': 'sakura-7'})['members'] == 2
    ctr(h, 'p3', 'x1')                                          # 部屋に入っていない端末
    ctr(h, 'p1', 'u1', seq=1)
    sh = [m for m in got if m['type'] == 'shared']
    assert [(m['client'], m['result']['from']) for m in sh] == [('p2', 'p1')]
    assert sh[0]['result']['src_text'] == 'こんにちは' and sh[0]['result']['text'].startswith('[ja>ne]')
    r = ccmd(h, 'p2', 'pending')
    assert len(r['shared']) == 1 and r['results'] == []          # 押し出しが落ちても取りに行ける
    assert 'shared' not in ccmd(h, 'p3', 'pending')              # 部屋の外には配らない
    ctr(h, 'p1', 'u2', share=False)                              # この文は配らない、もできる
    assert 'shared' not in ccmd(h, 'p2', 'pending')
    ccmd(h, 'p2', 'leave'); ctr(h, 'p1', 'u3')
    assert 'shared' not in ccmd(h, 'p2', 'pending') and h.rooms == {'sakura-7': {'p1'}}
    ccmd(h, 'p1', 'stop'); assert h.rooms == {}

bad = 0
for f in T:
    try:
        f(); print('OK  ', f.__name__)
    except AssertionError as e:
        bad += 1; print('NG  ', f.__name__, '|', e)
print('%d 件中 %d 件が NG' % (len(T), bad))
print('1 通の余分な量（上り, 下り バイト）', getattr(一通あたりの余分な量, 'out', None))
sys.exit(1 if bad else 0)
