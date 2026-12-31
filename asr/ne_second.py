"""v2 が何も書かない声・自信の低い声だけを、元のモデル（parakeet-ne-base-v1）にも聞かせると当たりが増えるか（27-01-01、学習なし）。出すのは数だけ。

  python -m asr.ne_second run --ev ev --shard 0/4 --out s0.json               ネパール語（正しい文がある声）
  python -m asr.ne_second other --ja ev_ja --ja-model URL --shard 0/4 --out o0.json   日本語と雑音（何も書かないのが正しい）
  python -m asr.ne_second report [so]*.json

残すもの: v2、元のモデル、2 つの確率の平均で選んだ文（同じ 256 個の文字の部品なので、1 文字ごとに足せる）と、それぞれの点・CTC の確かさ。
"""
from __future__ import annotations

import argparse
import json
import zlib

import numpy as np

SR = 16000
BASE = 'https://github.com/ichirocc/ColabMagi/releases/download/parakeet-ne-base-v1/Parakeet_ne_base_v1.zip'


def logp(y):
    y = y - y.max()
    return y - np.log(np.exp(y).sum())


def both(ms, es, share):
    """2 つのモデルの、1 コマごとの対数確率を share : 1 - share で足して貪欲に選ぶ。"""
    c = ms[0].c
    blank = c['blank']
    z = np.zeros((c['pred_layers'], 1, c['pred_hidden']), np.float32)
    st = [m.dec.run(None, {'targets': np.array([[blank]], np.int32), 'h_in': z, 'c_in': z}) for m in ms]
    out, lp, t, same = [], [], 0, 0
    while t < min(e.shape[2] for e in es):
        y = sum(w * logp(m.joint.run(None, {'encoder_frame': e[:, :, t:t + 1].transpose(0, 2, 1), 'pred': s[0]})[0].reshape(-1)) for w, m, e, s in zip((share, 1 - share), ms, es, st))
        k = int(np.argmax(y))
        if k != blank:
            out.append(k)
            lp.append(float(y[k]))
            st = [m.dec.run(None, {'targets': np.array([[k]], np.int32), 'h_in': s[1], 'c_in': s[2]}) for m, s in zip(ms, st)]
            same += 1
        if k == blank or same >= 10:
            t += 1
            same = 0
    return out, float(np.mean(lp)) if lp else 0.0


def models():
    import onnxruntime as ort
    from asr.ja_compare import Parakeet
    from asr.ne_digits import V2
    first = ort.InferenceSession

    def one(f, so, **k):
        so.intra_op_num_threads = 1
        return first(f, so, **k)
    ort.InferenceSession = one
    ms = [Parakeet('v2_model', V2), Parakeet('base_model', BASE)]
    assert ms[0].vocab == ms[1].vocab
    return ms


def hear(ms, x, shares=()):
    x = np.concatenate([x, np.zeros(SR // 2, np.float32)])
    es, o = [], {}
    for name, m in zip(('v2', 'base'), ms):
        e = m.encode(m.mel(x))
        es.append(e)
        t = [i for i, _ in m.decode(e)]
        o[name] = {'t': m.text(t), 's': round(m.score, 3), 'n': len(t), 'sure': round(float(m.ctc(e[0].T).max(axis=1).sum()) / len(t), 3) if t else 0}
    for w in shares:
        t, s = both(ms, es, w)
        o[f'mix{w}'] = {'t': ms[0].text(t), 's': round(s, 3), 'n': len(t), 'sure': 0}
    return o


def run(a):
    from asr.ne_real import distance, form, said
    ms = models()
    L = json.load(open(a.ev + '/list.json', encoding='utf-8'))
    order = lambda r: zlib.crc32(r['file'].encode())
    todo = [r for kind, most in (('talk', 269), ('number', 1111), ('read', 160), ('phone', 78)) for r in sorted((r for r in L if r['kind'] == kind), key=order)[:min(most, a.most)]]
    k, n = map(int, a.shard.split('/'))
    out = []
    for r in todo[k::n]:
        o = hear(ms, np.fromfile(f"{a.ev}/{r['file']}", '<i2').astype(np.float32) / 32768)
        f = said if r['kind'] == 'number' else form
        w = f(r['ref'])
        for q in o.values():
            h = f(q['t'])
            q.update(w=distance(w.split(), h.split()), W=len(w.split()), c=distance(w.replace(' ', ''), h.replace(' ', '')), C=len(w.replace(' ', '')), empty=not h)
        out.append({'kind': r['kind'], 'file': r['file'], 'dur': r['dur'], **o})
    json.dump(out, open(a.out, 'w'), ensure_ascii=False)


def other(a):
    """日本語のモデルが先に聞く（アプリと同じ）。点が -0.16 より低いか空のときだけ、ネパール語のモデルに回る。"""
    import collections
    import soundfile as sf
    from asr.ja_compare import Parakeet
    ms = models()
    ja = Parakeet('ja_v5', a.ja_model)
    n, todo = collections.Counter(), []
    for e in sorted((json.loads(x) for x in open(a.ja + '/list.jsonl', encoding='utf-8')), key=lambda e: zlib.crc32((e['set'] + e['wav']).encode())):
        n[e['set']] += 1
        if n[e['set']] <= min(a.most, 400) and e['set'] != 'terms':
            todo.append(e)
    k, m = map(int, a.shard.split('/'))
    out = []
    for e in todo[k::m]:
        x = sf.read(f"{a.ja}/{e['wav']}", dtype='float32')[0][:15 * SR]
        t = ja.text([i for i, _ in ja.decode(ja.encode(ja.mel(np.concatenate([x, np.zeros(SR // 2, np.float32)]))))]).strip()
        sure = bool(t) and ja.score >= -.16
        o = {} if sure else hear(ms, x, ())
        out.append({'kind': 'ja:' + e['set'], 'file': e['wav'], 'ja_sure': sure, **{w: {k: v for k, v in q.items() if k != 't'} for w, q in o.items()}})
    json.dump(out, open(a.out, 'w'))


def report(files):
    R = [r for f in files for r in json.load(open(f))]
    for r in R:
        r['half'] = zlib.crc32(r['file'].encode()) >> 9 & 1
    N = [r for r in R if not r['kind'].startswith('ja:')]
    J = [r for r in R if r['kind'].startswith('ja:')]
    sets = sorted({r['kind'] for r in J})
    print('日本語・雑音 本数', {s[3:]: sum(r['kind'] == s for r in J) for s in sets})
    print('ネパール語のモデルに回る', {s[3:]: sum(r['kind'] == s and not r['ja_sure'] for r in J) for s in sets})
    print('v2 が書く（今）', {s[3:]: sum(r['kind'] == s and not r['ja_sure'] and r['v2']['n'] > 0 for r in J) for s in sets})
    kinds = sorted({r['kind'] for r in N})
    for k in kinds:
        rs = [r for r in N if r['kind'] == k]
        print(k, len(rs), '本 v2 が空', sum(r['v2']['empty'] for r in rs), '誤り %.1f%%' % (100 * sum(r['v2']['w'] for r in rs) / sum(r['v2']['W'] for r in rs)))
    for L in (-9, -1.2, -1, -.8, -.7, -.6, -.5, -.4, -.3, -.2):
        ok = lambda q: q['n'] > 0 and q['s'] >= -.5 and q['sure'] >= L
        print(f'CTC の確かさ {L} から: 余計に書く', {s[3:]: sum(r['kind'] == s and not r['ja_sure'] and not r['v2']['n'] and ok(r['base']) for r in J) for s in sets})
        for k in kinds:
            o = []
            for h in (0, 1):
                rs = [r for r in N if r['kind'] == k and r['half'] == h]
                a = np.array([(r['base']['w'] if r['v2']['empty'] and ok(r['base']) else r['v2']['w'], r['v2']['w'], r['v2']['W']) for r in rs], float)
                i = np.random.default_rng(0).integers(0, len(a), (1000, len(a)))
                d = np.percentile(100 * (a[i, 0] - a[i, 1]).sum(1) / a[i, 2].sum(1), [2.5, 97.5])
                o.append(f'{100 * (a[:, 0] - a[:, 1]).sum() / a[:, 2].sum():+.2f} ({d[0]:+.2f}〜{d[1]:+.2f})')
            t = [r['base'] for r in N if r['kind'] == k and r['v2']['empty'] and ok(r['base'])]
            print(f'    {k}: 新しく書く {len(t)}、全部正しい {sum(q["w"] == 0 for q in t)}、誤りの差（点） 半分ずつ {" | ".join(o)}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('do', choices=('run', 'other', 'report'))
    p.add_argument('files', nargs='*')
    p.add_argument('--ja', default='ev_ja')
    p.add_argument('--ja-model', default='')
    p.add_argument('--ev', default='ev')
    p.add_argument('--shard', default='0/1')
    p.add_argument('--out', default='s.json')
    p.add_argument('--most', type=int, default=9999)
    a = p.parse_args()
    report(a.files) if a.do == 'report' else {'run': run, 'other': other}[a.do](a)
