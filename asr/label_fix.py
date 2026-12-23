"""保存済みラベルの直し表を作る（データ準備をやり直さずに、正規化の不具合だけを直す）。

12-21 までの正規化は ZWJ/ZWNJ（字形を指定するだけの見えない文字）を空白に置き換えていたため、गर्‍यो（した）のような語が
「गर् यो」と 2 語に割れた形で manifests に保存されている（OpenSLR54 の 942 文・FLEURS の 147 文）。データ準備をやり直すと
学習途中のチェックポイントが使えなくなるので、公開されている原文（OpenSLR54 の utt_spk_text.tsv と FLEURS の tsv。どちらも
小さい）から「古いラベル → 正しいラベル」の表を作り、読み込み時に直す（textnorm.repair が環境変数 ASR_LABEL_FIX の json を引く）。
桁区切りと小数点を空白にしていた数（6,500 → 「6 500」、37.5 → 「37 5」）も、原文を見ないと戻せないので、この表で直す（12-23）。
表が作れなくても、いちばん多い「र् य」の割れと、残りの数の書き方は textnorm の規則だけで直る。

  python label_fix.py --out /tmp/label_fix.json [--tmp /tmp/label_fix]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import textnorm  # noqa: E402

SOURCES = {  # 名前: (URL, 原文の列)
    'openslr54': ('https://www.openslr.org/resources/54/utt_spk_text.tsv', 2),
    'fleurs_train': ('https://huggingface.co/datasets/google/fleurs/resolve/main/data/ne_np/train.tsv', 2),
    'fleurs_dev': ('https://huggingface.co/datasets/google/fleurs/resolve/main/data/ne_np/dev.tsv', 2),
    'fleurs_test': ('https://huggingface.co/datasets/google/fleurs/resolve/main/data/ne_np/test.tsv', 2),
}


def from_texts(raws) -> dict:
    """原文の並びから {古いラベル: 正しいラベル}（違うものだけ）。"""
    m = {}
    for raw in raws:
        new = textnorm.label(raw)
        for old in (textnorm.normalize_v1(raw), textnorm.normalize(raw)):   # 保存した時期で、古い形は 2 通りある
            if old and old != new:
                m[old] = new
    return m


def _get(url: str, dst: str) -> bool:
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return True
    for i in range(3):
        if subprocess.call(['curl', '-sSL', '--fail', '-m', '300', '-o', dst + '.part', url]) == 0:
            os.replace(dst + '.part', dst)
            return True
        time.sleep(10 * (i + 1))
    return False


def build(tmp: str) -> tuple[dict, dict]:
    os.makedirs(tmp, exist_ok=True)
    m, rep = {}, {}
    for name, (url, col) in SOURCES.items():
        dst = os.path.join(tmp, name + '.tsv')
        if not _get(url, dst):
            rep[name] = 'download failed'
            continue
        raws = []
        with open(dst, encoding='utf-8') as f:
            for line in f:
                p = line.rstrip('\n').split('\t')
                if len(p) > col:
                    raws.append(p[col])
        part = from_texts(raws)
        rep[name] = {'rows': len(raws), 'fixed': len(part)}
        m.update(part)
    return m, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--tmp', default='/tmp/label_fix')
    a = ap.parse_args()
    m, rep = build(a.tmp)
    tmp = a.out + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(m, f, ensure_ascii=False)
    os.replace(tmp, a.out)
    print('ラベルの直し表:', len(m), '件', json.dumps(rep, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
