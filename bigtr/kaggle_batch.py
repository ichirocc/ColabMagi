"""Kaggle のまとめ訳: 用件のファイルを読み、訳して、返事のファイルを書いて終わる。待ち続けない。入口も開かない。
  python3 bigtr/kaggle_batch.py <用件.jsonl> <返事.jsonl> [--gpus N]
用件のファイルは通信の取り決め v1 の「file」の形（1 行目が prepare。どのモデルかは、その行で利用者が決めた id）。
モデルは CPU の段でしまってある物だけを使う（MAGI_STORE）。会話の文は画面にも記録にも出さない（数だけ出す）。"""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import middle, filecarrier, engine_offline


def gpus_and_vram():
    try:
        mibs = [int(x) for x in subprocess.run(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'],
                                               capture_output=True, text=True, timeout=10).stdout.split()]
        return max(1, len(mibs)), sum(mibs) * 1.048576 / 1000 - 2.5 * (len(mibs) - 1)
    except Exception:
        return 1, 0.0


class Echo:
    """試し用: モデルも GPU も使わない。通り道（置く、動かす、受け取る）だけを確かめる。"""
    step = 0
    def download(self, m, progress): pass
    def load(self, m, progress): pass
    def unload(self): pass
    def translate_batch(self, items): return ['試し（%s→%s）: %s' % (s, t, x) for s, t, x, e in items]


def main(src, dst, engine=None, vram=None, wait_s=None):
    wait_s = wait_s or 60 * float(os.environ.get('MAGI_MAX_MIN') or 660)   # ここまでに終わらなければ、訳せた分だけ書いて終わる
    specs = {m['id']: m for m in json.load(open(HERE + '/models.json', encoding='utf-8'))['models'] if m.get('vllm') is not None or m.get('prompt')}
    n, v = gpus_and_vram()
    v = float(os.environ.get('MAGI_VRAM_GB') or v)
    echo = os.environ.get('MAGI_ECHO') == '1'
    engine = engine or (Echo() if echo else engine_offline.OfflineEngine(specs, gpus=n))
    if echo:
        specs, v = {'echo': {'name': '試し（訳さない）', 'size_gb': 0}}, 99.0
    mid = middle.Middle([{'id': i, 'name': m.get('name', i), 'score': m.get('score'), 'size_gb': m.get('size_gb', 0), 'caps': []} for i, m in specs.items()],
                        engine, boot='k%d' % int(time.time()), own=[('ja', 'ne', 'こんにちは')], carriers=('file',),
                        vram_gb=v if vram is None else vram)
    t0 = time.time()
    with open(src, encoding='utf-8') as f, open(dst, 'w', encoding='utf-8') as o:
        st = filecarrier.run(mid, [x for x in f.read().split('\n') if x.strip()], lambda s: o.write(s + '\n'), wait_s=wait_s)
    mid.close(); engine.unload()
    st['seconds'] = int(time.time() - t0)
    st['step'] = getattr(engine, 'step', 0)
    st['fast'] = bool(getattr(engine, 'fast', False))
    print(json.dumps(st))                            # 数だけ（行の数、こわれた行、残り、かかった秒）
    return st


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
