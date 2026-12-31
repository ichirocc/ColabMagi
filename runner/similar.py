"""学習データから、判定の問に似た行（文字の類似度 0.7 以上）を外す。

  python runner/similar.py <材料のフォルダ> <学習データのフォルダ> [...]

判定は reboot_v2_pipeline._distill_too_similar と同じ（tests/test_similar.py で確かめる）。先に全部の問の文字の数を一度に比べ、
0.7 に届きうる問だけを difflib で見るので、約 100 倍速い。外した数だけを表示し、文は表示しない。
"""
import collections
import difflib
import glob
import json
import multiprocessing
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'pipeline'))
import reboot_v2_pipeline as P  # noqa: E402

LEAST = 0.7
_sim = None


class Similar:
    def __init__(self, bench: dict, least: float = LEAST):
        self.least, self.tables = least, {}
        for lang, texts in bench.items():
            texts = list(texts)
            place = {c: i for i, c in enumerate(sorted({c for t in texts for c in t}))}
            counts = np.zeros((len(place), len(texts)), np.int16)
            for j, t in enumerate(texts):
                for c in t:
                    counts[place[c], j] += 1
            self.tables[lang] = texts, place, counts, np.array([len(t) for t in texts])

    def __call__(self, lang: str, text: str) -> bool:
        if lang not in self.tables:
            return False
        texts, place, counts, lengths = self.tables[lang]
        text = P._distill_norm(text)
        have = collections.Counter(text)
        known = [c for c in have if c in place]
        if not known:
            return False
        shared = np.minimum(counts[[place[c] for c in known]], np.array([have[c] for c in known], np.int16)[:, None]).sum(0)
        n = len(text)
        near = (2 * shared >= self.least * (lengths + n) - 1e-9) & (np.abs(lengths - n) <= np.maximum(lengths, n) * (1 - self.least) + 1e-9)
        where = {}
        for i, c in enumerate(text):
            where[c] = where.get(c, 0) | 1 << i
        return any(texts[j] == text or (self._common(where, n, texts[j]) >= self.least * (n + len(texts[j])) - 1e-9
                                        and difflib.SequenceMatcher(None, text, texts[j], autojunk=False).ratio() >= self.least) for j in np.nonzero(near)[0])

    @staticmethod
    def _common(where: dict, n: int, other: str) -> int:
        """最長共通部分列の長さの 2 倍（difflib の一致の上限）。ビットの並びで数えるので速い。"""
        full = left = (1 << n) - 1
        for c in other:
            u = left & where.get(c, 0)
            left = (left + u | left - u) & full
        return 2 * (n - bin(left).count('1'))


def _start(work: str) -> None:
    global _sim
    with open(os.path.join(work, 'reboot_v2_rules.json'), encoding='utf-8') as f:
        _sim = Similar(P._distill_bench_index(work, json.load(f)['pipeline']))


def _check(k: tuple) -> bool:
    return _sim(*k)


def drop(work: str, outs: list) -> dict:
    """学習データのファイルを、似た行を除いて書き直す。{ファイル: (もとの行, 残した行)}。"""
    files = {p: [json.loads(x) for x in open(p, encoding='utf-8') if x.strip()] for o in outs for p in sorted(glob.glob(os.path.join(o, '*_phase[12]_train.jsonl')))}
    keys = sorted({k for rows in files.values() for r in rows for k in ((r['src_lang'], r['source']), (r['tgt_lang'], r['target']))})
    with multiprocessing.Pool(min(32, os.cpu_count() or 1), _start, (work,)) as pool:
        bad = {k for k, x in zip(keys, pool.map(_check, keys, chunksize=200)) if x}
    done = {}
    for p, rows in files.items():
        keep = [r for r in rows if (r['src_lang'], r['source']) not in bad and (r['tgt_lang'], r['target']) not in bad]
        with open(p + '.new', 'w', encoding='utf-8') as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in keep)
        os.replace(p + '.new', p)
        done[p] = len(rows), len(keep)
    return done


if __name__ == '__main__':
    for path, (was, left) in drop(sys.argv[1], sys.argv[2:]).items():
        print(f'判定の問に似た行を外しました {os.path.basename(path)}: {was} → {left}', flush=True)
