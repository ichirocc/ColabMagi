"""大きな翻訳モデルの訳の良さを、Kaggle の CPU（無料・時間の枠なし）で測る。速さは測れない（GPU と違うので）。

  python bigtr/kaggle_cpu.py <モデル> <入力.tsv> <出力フォルダ> [--shard k/n] [--limit 件数]

Kaggle の担当の cpu/RUN.json（kind cmd）から呼ぶ。入力（番号, 元の言語, 訳す言語, 文）は $IN に暗号で届き、
出力フォルダ（$OUT）は受け取る担当の公開鍵で暗号化される。文と訳は画面にもログにも出さない（数と秒だけ）。
モデルは配布元の GGUF（bigtr/models.json の gguf: repo・file・rev）。プロンプトは asr/colab_bigtr.py と同じ PFML3、貪欲。
途中で止まっても、訳せた分は 20 文ごとに書いてある（同じ出力フォルダで動かし直すと続きから）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NE_DIGITS = str.maketrans('०१२३४५६७८९', '0123456789')
STOP = ['<|plamo:tag|>', '<|plamo:bos|>']


def prompt(tgt: str, text: str) -> str:
    return (f'<|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>input<|plamo:msg|>{text.strip()}'
            f'<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>{tgt}<|plamo:msg|>')


def fix(tgt: str, text: str) -> str:
    text = re.split(r'<\|plamo:', text)[0].strip()
    return text.translate(NE_DIGITS) if tgt == 'ne' else text


def pick(rows: list, shard: str) -> list:
    k, n = (int(x) for x in shard.split('/'))
    return [r for i, r in enumerate(rows) if i % n == k]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('src')
    ap.add_argument('out')
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    with open(f'{HERE}/models.json', encoding='utf-8') as f:
        spec = next(m for m in json.load(f)['models'] if m['id'] == a.model)
    g = spec['gguf']
    assert spec.get('prompt') == 'plamo', 'いまは PFML3 のモデルだけ'
    with open(a.src, encoding='utf-8') as f:
        rows = pick([tuple(ln.rstrip('\n').split('\t')[:4]) for ln in f if ln.strip()], a.shard)
    if a.limit:
        rows = rows[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    tag = a.shard.replace('/', 'of')
    out, timing = f'{a.out}/out-{a.model}-{tag}.jsonl', f'{a.out}/time-{a.model}-{tag}.json'
    done = set()
    if os.path.exists(out):
        with open(out, encoding='utf-8') as f:
            done = {json.loads(ln)['id'] for ln in f if ln.strip()}
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama
    t = {'model': a.model, 'gguf': f"{g['repo']}@{g['rev'][:8]}/{g['file']}", 'shard': a.shard, 'machine': 'kaggle-cpu', 'rows': len(rows)}
    t0 = time.time()
    path = hf_hub_download(g['repo'], g['file'], revision=g['rev'], cache_dir='/tmp/hf')
    t['download_s'] = round(time.time() - t0)
    t0 = time.time()
    llm = Llama(path, n_ctx=1024, n_threads=os.cpu_count() or 4, seed=0, verbose=False)
    t['load_s'] = round(time.time() - t0)
    print(f"{a.model} {a.shard}: 落とす {t['download_s']} 秒、読み込み {t['load_s']} 秒、{len(rows)} 件（済み {len(done)}）", flush=True)
    t0, n, cut, toks = time.time(), 0, 0, 0
    with open(out, 'a', encoding='utf-8') as f:
        for r in rows:
            if r[0] in done:
                continue
            o = llm.create_completion(prompt(r[2], r[3]), max_tokens=400, temperature=0, stop=STOP)
            c = o['choices'][0]
            cut += c['finish_reason'] == 'length'
            toks += o['usage']['completion_tokens']
            f.write(json.dumps({'id': r[0], 'pred': fix(r[2], c['text']), 'model': f"{a.model}:{t['gguf']}"}, ensure_ascii=False) + '\n')
            n += 1
            if n % 20 == 0:
                f.flush()
                t.update(done=n, bulk_s=round(time.time() - t0), cut=cut, tok_per_s=round(toks / max(1e-9, time.time() - t0), 2))
                with open(timing, 'w') as tf:
                    json.dump(t, tf)
                print(f"  {n} 件 {t['bulk_s']} 秒 {t['tok_per_s']} tok/s", flush=True)
    t.update(done=n, bulk_s=round(time.time() - t0), cut=cut, tok_per_s=round(toks / max(1e-9, time.time() - t0), 2))
    with open(timing, 'w') as tf:
        json.dump(t, tf)
    print('計時 ' + json.dumps(t, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
