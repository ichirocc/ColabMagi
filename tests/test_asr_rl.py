"""Stage 3 用データの原稿選び（rl_texts）と、正規化の直しの試験。アプリの辞書そのものは使わず、同じ書式の小さな例で確かめる。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import rl_texts as rt, textnorm as tn  # noqa: E402


def files():
    f = {p: '' for g in rt.APP_FILES.values() for p in g}
    f['dictionaries/phrases.tsv'] = '\n'.join([
        '#!jane phrases',
        'はい\tहाँ',
        '左を向いてください\tबायाँ पट्टि फर्कनुहोस्।',
        '左を向いて\tबायाँ पट्टि फर्कनुहोस्',
        '熱は37.5度です\tज्वरो 37.5 डिग्री छ।',
        'OKです\tOK छ',
        '何ですか\tक्या हो',
        'した\tगर्\u200dयो',
    ])
    f['dictionaries/ne_ja_terms.tsv'] = 'चाक\tお尻\nसर्कि~\tむせる\nशय्याघाउ (बेडसोर)\t褥瘡\n'
    f['app/src/main/resources/jane/ne_word_fix.tsv'] = 'हाँ\tहजुर\n'
    f['app/src/main/resources/jane/ne_hindi_reject.txt'] = '# x\nक्या\n'
    f['app/src/main/resources/jane/short_replies.txt'] = '# x\nはい\nだめ\n'
    return f


def test_build_texts():
    t = rt.build_texts(files())
    labels = [s['label'] for s in t['sents']]
    assert 'हजुर' in labels and 'हाँ' not in labels              # アプリの置き換え表
    assert labels.count('बायाँ पट्टि फर्कनुहोस्') == 1             # 句読点違いは 1 つに
    assert 'ज्वरो ३७ दशमलव ५ डिग्री छ' in labels                  # 小数点は読みどおりに
    assert 'गर्यो' in labels                                      # 見えない結合文字は詰める
    assert not any('OK' in x or 'क्या' in x for x in labels)
    assert t['stats']['drop'].get('hindi:क्या') == 1 and t['stats']['drop'].get('unspeakable') == 1
    terms = [x['label'] for x in t['terms']]
    assert terms == ['चाक', 'शय्याघाउ', 'बेडसोर']                 # 語幹（~）は除く・併記は分ける
    ja = dict(t['ja'])
    assert ja.get('18') == 'number' and ja.get('だめ') == 'reply' and '左を向いてください' in ja
    say = [s['say'] for s in t['sents'] if s['label'] == 'बायाँ पट्टि फर्कनुहोस्'][0]
    assert say.endswith('।')                                      # 合成には文末の記号を残す


def test_terms_v2_and_repair():
    assert tn.has_term('बायाँ पट्टि फर्कनुहोस्', ['फर्क']) and not tn.has_term('दोकान', ['कान'])
    assert tn.term_hits_v2('खुट्टा उठाउनुहोस्', 'कुटा उठाउनुहोस्') == [('खुट्टा', False), ('उठ', True)]
    assert tn.normalize('गर्\u200dयो') == 'गर्यो' and tn.normalize_v1('गर्\u200dयो') == 'गर् यो'
    assert tn.repair('गर् यो') == 'गर्यो' and tn.repair('छन् यो') == 'छन् यो'
    assert tn.care_side('गर् यो') == tn.care_side('गर्\u200dयो')   # 振り分けは保存時の形で決まる
    rw = rt.reward_terms([{'label': 'चाक सफा गर्छु', 'side': 'train'}, {'label': 'चाक उठाउनुहोस्', 'side': 'train'}])
    assert 'चाक' in rw['terms'] and 'सफा' not in rw['terms']


def test_finishing_mix_keeps_natural_speech(tmp_path):
    """仕上げの段の混ぜ方: 自然な声の文（FLEURS）は全部を決めた回数だけ、残りの枠を短い読み上げから。"""
    import collections
    import json
    import pytest
    for x in ('numpy', 'soundfile', 'torch', 'scipy'):
        pytest.importorskip(x)
    from asr import train_asr as ta

    def put(root, name, rows):
        (tmp_path / root / 'manifests').mkdir(parents=True, exist_ok=True)
        (tmp_path / root / 'shards').mkdir(exist_ok=True)
        (tmp_path / root / 'manifests' / name).write_text('\n'.join(json.dumps(
            {'shard': 's', 'off': 0, 'len': 1, 'dur': 2.0, 'text': f'{src} {i}', 'src': src}) for src, n in rows for i in range(n)))
    put('base', 'train_real.jsonl', [('openslr54', 900), ('fleurs_train', 20)])
    put('rl', 'rl_pos.jsonl', [('care', 120)])
    put('rl', 'rl_neg.jsonl', [('ja', 500)])
    got, mix = ta.build_entries_rl(str(tmp_path / 'base'), str(tmp_path / 'rl'), 1, fleurs_rep=3)
    n = collections.Counter(e['src'] for e in got)
    assert n == {'care': 120, 'ja': 60, 'fleurs_train': 60, 'openslr54': 140, 'silence': 20} and mix['fleurs'] == 60  # 全体 400 の 半分 = 実音声
    assert set(collections.Counter(e['text'] for e in got if e['src'] == 'fleurs_train').values()) == {3}
    got, _ = ta.build_entries_rl(str(tmp_path / 'base'), str(tmp_path / 'rl'), 1, fleurs_rep=3, limit=6)  # 試し用に絞ったとき
    assert sum(e['src'] in ('fleurs_train', 'openslr54') for e in got) == 10


def test_voices_behind_the_speaker(tmp_path):
    import pytest
    for x in ('torch', 'soundfile'):
        pytest.importorskip(x)
    from types import SimpleNamespace
    import numpy as np
    from asr import asr_model as am, augment, prep_data as pd
    sw, t = pd.ShardWriter(str(tmp_path)), np.arange(32000) / 16000
    es = [sw.add_array((0.1 * np.sin(2 * np.pi * f * t)).astype(np.float32)) | {'dur': 2.0, 'text': text, 'src': 'x'}
          for f, text in ((200, 'हो'), (300, 'छ'), (700, ''), (900, ''))]
    sw.close()

    def clips(p):
        ds = am.ShardAudio(es, f'{tmp_path}/shards', SimpleNamespace(text_to_ids=lambda s: [1]), train=True, p_aug_real=0, p_behind=p)
        return [ds[i][0].numpy() for i in range(4 * 25)]
    power = lambda x: {f: (np.abs(np.fft.rfft(x)) ** 2)[2 * f - 6:2 * f + 7].sum() for f in (200, 300, 700, 900)}   # noqa: E731
    seen = []
    for i, (plain, mixed) in enumerate(zip(clips(0), clips(1), strict=True)):
        if i % 4 > 1:                                                      # 何も書かない側には重ねない
            assert np.array_equal(plain, mixed)
            continue
        assert len(plain) == len(mixed) and np.abs(mixed).max() <= 1
        p = power(mixed)
        own = p.pop((200, 300)[i % 4])
        seen.append((10 * np.log10(own / (sum(p.values()) + 1e-12)), p[700] + p[900] > .01 * own))
    db = [d for d, _ in seen]
    assert augment.BEHIND_DB[0] - .5 < min(db) < 8 and max(db) > 15        # 話し手の声のほうが、いつも大きい
    assert .3 < np.mean([o for _, o in seen]) < .95                        # 日本語の声や環境音も、うしろに来る


def test_grpo_reward():
    import pytest
    torch = pytest.importorskip('torch')
    from asr import grpo
    assert grpo.reward('', '') == 1.0 and grpo.reward('', 'हो') == -2.0      # 無音: 空が正しい / 何か書いたら厳罰
    assert grpo.reward('खुट्टा दुख्छ', 'खुट्टा दुख्छ') == 1.5                    # 完全一致＋重要語
    assert 0 < grpo.reward('खुट्टा दुख्छ', 'कुटा दुख्छ') < 1.0                   # 重要語を落とすとボーナスなし


def test_reward_push_is_bounded_and_in_proportion():
    """報酬の項の押す力: 群の中の報酬の差と、モデルがその候補を書く見込みに比例する（12-23 に「崩れた」原因と見ている、限りない押し下げを無くした）。"""
    import pytest
    torch = pytest.importorskip('torch')
    from asr import grpo

    def push(nll, r, rep=None):
        x = torch.tensor([nll], requires_grad=True)
        v = grpo.regret(x, torch.tensor([r]), None if rep is None else torch.tensor([rep]))
        v.sum().backward()
        return round(float(v.detach()), 4), [round(float(g), 4) for g in x.grad[0]]
    assert push([5., 9., 7.], [1., 1., 1.]) == (0.0, [0.0, 0.0, 0.0])          # 全員同じ報酬の群は 0（アンカーだけが効く）
    v, g = push([5., 5., 5.], [-2., -2., 1.], [False, True, False])            # 無音に何か書いた（2 つとも同じ文）
    assert v == 1.5 and g == [-0.75, 0.0, 0.75]                                # 書いた文は下げ、「書かない」は上げる（勾配は nll に対して）
    one = push([5., 5.], [0.97, 1.0])[1]                                       # 1 文字の違いは、その 100 分の 1 の強さ
    assert one == [-0.0075, 0.0075]
    far = push([60., 5.], [0.2, 1.0])                                          # もう書く見込みの無い候補は、押さない
    assert far == (0.0, [0.0, 0.0])
    done = push([25., 5.], [-2., 1.0])                                         # 良いほうが選ばれるようになったら、押すのをやめる
    assert done == (0.0, [0.0, 0.0])


def test_reward_anchor_weighs_empty_answers_like_the_first_stage(monkeypatch):
    """正解の手本: 正解が空の音と文が同じ損失なら、同じ重み（1 段目の「合計 ÷ トークン数の合計」と同じ）。"""
    import types
    import pytest
    torch = pytest.importorskip('torch')
    from asr import grpo
    nll = torch.tensor([[5., 5., 5.], [5., 5., 5.]], requires_grad=True)       # 2 件 × 候補 3 つ（どちらも全員正解）
    monkeypatch.setattr(grpo, 'nll_per_sample', lambda model, enc, enc_len, Y, yl: nll.view(-1))
    model = types.SimpleNamespace(forward=lambda input_signal, input_signal_length: (input_signal[:, None], input_signal_length))
    tok = types.SimpleNamespace(text_to_ids=lambda t: list(range(1, len(t.split()) + 1)))
    ref = ' '.join(['क'] * 29)
    loss, st = grpo.grpo_loss(model, (torch.zeros(2, 4), torch.tensor([4, 4])), [[ref] * 3, [''] * 3], [ref, ''], tok, {})
    loss.backward()
    assert st['pg'] == 0 and st['groups_flat'] == 1 and round(float(loss.detach()), 4) == round(10 / 31, 4)
    assert torch.allclose(nll.grad, torch.tensor([[0., 0., 1 / 31]] * 2))


def test_resumed_download(monkeypatch):
    """配布元が途中で切る・止まっている・続きからの読み出しに対応していない、が混ざっても、元と同じ中身を読み切る。"""
    import http.server
    import threading
    import pytest
    pytest.importorskip('soundfile')
    from asr import rl_data
    monkeypatch.setattr(rl_data.time, 'sleep', lambda s: None)
    data = os.urandom(3_000_000)

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            r = self.headers.get('Range')
            pos, end = (int(x) for x in r.split('=')[1].split('-'))
            if self.path == '/down':
                return self.send_error(503)
            if self.path == '/norange':  # 続きからと言われても、いつも頭から返す
                pos, end, r = 0, len(data) - 1, None
            self.send_response(206 if r else 200)
            if r:
                self.send_header('Content-Range', f'bytes {pos}-{end}/{len(data)}')
            self.send_header('Content-Length', str(end + 1 - pos))
            self.end_headers()
            self.wfile.write(data[pos:min(end + 1, pos + 700_000)])  # 途中で切る

    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{srv.server_port}'
    monkeypatch.setenv('no_proxy', '127.0.0.1')
    try:
        s = rl_data.Resumed([base + p for p in ('/down', '/cut', '/norange')], len(data), part=1_300_000, ahead=2)
        got = b''.join(iter(lambda: s.read(65536), b''))
        assert got == data and s.pos == len(data)
        with pytest.raises(OSError):
            rl_data.Resumed([base + '/down'], len(data), tries=3).read(10)
    finally:
        srv.shutdown()


def test_count_round_mix_and_gate(tmp_path):
    """数の学習: 数を言う声は全部、介護の文は同じ本数、数字のある録音は先に全部。合否は、数が良くなれば採用、本物の声の数が悪くなれば不採用。"""
    import collections
    import json

    import pytest
    for x in ('numpy', 'soundfile', 'torch', 'scipy'):
        pytest.importorskip(x)
    from asr import eval_asr as ev, train_asr as ta

    def put(root, name, rows):
        (tmp_path / root / 'manifests').mkdir(parents=True, exist_ok=True)
        (tmp_path / root / 'manifests' / name).write_text('\n'.join(json.dumps(
            {'shard': 's', 'off': 0, 'len': 1, 'dur': 2.0, 'text': t.format(i), 'src': src}) for src, t, n in rows for i in range(n)))
    put('base', 'train_real.jsonl', [('openslr54', 'कति {}', 50), ('openslr54', 'घर', 900), ('fleurs_train', 'नदी', 20)])
    put('rl', 'rl_pos.jsonl', [('care', 'हात', 300)])
    put('rl', 'rl_neg.jsonl', [('ja', '', 500)])
    put('count', 'train_count.jsonl', [('tts_count', 'पल्स {}', 60)])
    got, mix = ta.build_entries_rl(str(tmp_path / 'base'), str(tmp_path / 'rl'), 1, count=str(tmp_path / 'count'))
    n = collections.Counter(e['src'] for e in got)
    assert n == {'tts_count': 60, 'care': 60, 'ja': 60, 'fleurs_train': 20, 'openslr54': 180, 'silence': 20}
    assert sum(e['text'].startswith('कति') for e in got) == 50 and mix['count_voice'] == 60 and mix['count_real'] == 50
    put('talk', 'train_talk.jsonl', [('talk', 'अनि त्यसपछि', 70)])                                             # 話し声は、短い読み上げの枠に入る
    got, mix = ta.build_entries_rl(str(tmp_path / 'base'), str(tmp_path / 'rl'), 1, neg_frac=0.10, count=str(tmp_path / 'count'), talk=str(tmp_path / 'talk'))
    n = collections.Counter(e['src'] for e in got)
    assert n['talk'] == mix['talk'] == 70 and n['fleurs_train'] == mix['fleurs'] == 20 and n['ja'] == 34
    assert n['talk'] + n['fleurs_train'] + n['openslr54'] == 171 and all(e['root'] == f'{tmp_path}/talk/shards' for e in got if e['src'] == 'talk')

    with open(tmp_path / 'rl' / 'manifests' / 'rl_pos.jsonl', 'a') as f:                                       # 3 等分に近い混ぜ方: 1 語だけの声は全部
        f.write('\n' + '\n'.join(json.dumps({'shard': 's', 'off': 0, 'len': 1, 'dur': 1.0, 'text': 'खुट्टा', 'src': 'word', 'short': True}) for _ in range(45)))
    got, mix = ta.build_entries_rl(str(tmp_path / 'base'), str(tmp_path / 'rl'), 1, count=str(tmp_path / 'count'), count_max=50)
    n = collections.Counter(e['src'] for e in got)
    assert (n['tts_count'], n['word'], n['care']) == (50, 45, 50) and mix['single_words'] == 45 and mix['rl_pos'] == 145

    ents = [{'text': 'ज्वरो ३७ दशमलव ५ छ', 'side': 'confirm'}, {'text': 'पल्स १ सय १० छ', 'side': 'confirm'}] * 20
    real = [{'text': 'सन् १९ सय ९० मा', 'side': 'confirm'}] * 40

    def res(count, plain):
        return {'eval_confirm': ev.score_set('eval_confirm', real, plain), 'eval_silence': {'hallucination_rate': 0.0},
                'eval_count': ev.score_set('eval_count', ents, count)}
    old = res(['ज्वरो ३७ छ', 'पल्स ११० छ'] * 20, ['सन् १९९० मा'] * 40)                                     # 書き方が違うだけの年は、誤りに数えない
    assert old['eval_confirm']['cer'] == 0 and old['eval_count']['by_side']['confirm']['numbers'] == 0.5
    new = res([e['text'] for e in ents], [e['text'] for e in real])
    assert ev.decide(new, old)['adopt'] and not ev.decide(old, old)['adopt'] and not ev.decide(old, new)['adopt']
    bad = res([e['text'] for e in ents], [e['text'] for e in real[:38]] + ['सन् १९ सय ९१ मा'] * 2)
    assert '数（本物の声）' in ev.decide(bad, old)['reason'].split('悪化: ')[1]
