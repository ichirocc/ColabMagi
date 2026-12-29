"""いまの翻訳向け公開モデルを Hugging Face から調べる（アプリの「公開モデルを見る」の見本。ログイン不要、会話の文は送らない）。

  python bigtr/latest_models.py [日数=365]

翻訳を出している主な配布元ごとに、新しい順にモデルを取り、名前・作った日・大きさ・ライセンス・ログインの要否・
日本語/ネパール語/ベトナム語の対応（README の言語の欄と本文）を出す。量子化や変換の写しは除き、配布元の本体だけを見る。
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
import urllib.error
import urllib.request

API = 'https://huggingface.co/api'
PUBLISHERS = ['pfnet', 'tencent', 'google', 'xiaomi-research', 'facebook', 'Qwen', 'CohereLabs', 'Unbabel', 'ByteDance-Seed', 'nvidia', 'sarvamai', 'ai4bharat', 'meta-llama', 'mistralai']
WORD = re.compile(r'(translat|[-_]mt\d?\b|mt[-_]?\d|nllb|madlad|seed-x|tower|plamo-\d-translate)', re.I)
COPY = re.compile(r'(gguf|mlx|fp8|nvfp4|w4a|w8a|awq|gptq|int4|int8|onnx|ct2|pretrain|lora)', re.I)
NAMES = {'ja': ('Japanese', '日本語'), 'ne': ('Nepali', 'नेपाली'), 'vi': ('Vietnamese', 'Tiếng Việt')}


def get(url: str):
    import time
    for wait in (0, 5, 20, 60):   # 混んでいると 429 が返る: 待って 3 回まで
        time.sleep(wait)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'magi-model-list'}), timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
    raise RuntimeError('Hugging Face が混んでいます')


def langs(m: dict, readme: str) -> list:
    tags = set((m.get('cardData') or {}).get('language') or []) | {t.split(':')[1] for t in m.get('tags', []) if t.startswith('language:')}
    return [k for k, ws in NAMES.items() if k in tags or any(w in readme for w in ws)]


def main(days: int = 365) -> int:
    since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)
    out = []
    for pub in PUBLISHERS:
        for m in json.loads(get(f'{API}/models?author={pub}&sort=createdAt&direction=-1&limit=100' + ''.join(f'&expand[]={k}' for k in ('createdAt', 'cardData', 'gated', 'downloads', 'tags', 'safetensors')))):
            name = m['id'].split('/')[1]
            made = dt.datetime.fromisoformat(m['createdAt'].replace('Z', '+00:00'))
            if made < since or not WORD.search(name) or COPY.search(name):
                continue
            readme = ''
            if len(langs(m, '')) < 3:   # 言語の欄で分からないときだけ README を読む（呼ぶ回数を減らす）
                try:
                    readme = get(f'https://huggingface.co/{m["id"]}/resolve/main/README.md').decode('utf-8', 'ignore')
                except Exception:  # noqa: BLE001
                    pass
            params = (m.get('safetensors') or {}).get('total') or 0
            out.append({'repo': m['id'], 'created': m['createdAt'][:10], 'params_b': round(params / 1e9, 1), 'license': (m.get('cardData') or {}).get('license'),
                        'login': bool(m.get('gated')), 'langs': langs(m, readme), 'downloads': m.get('downloads')})
    out.sort(key=lambda x: x['created'], reverse=True)
    out = [x for x in out if 'ja' in x['langs'] and len(x['langs']) >= 2 or x['login']]   # 日本語ともう 1 つ（README が読めない要ログインのものは残す）
    for x in out:
        ok = '◎' if len(x['langs']) == 3 else ' '
        print(f"{ok} {x['created']} {x['repo']:55s} {x['params_b']:6.1f}B  {str(x['license'])[:16]:16s} login={'要' if x['login'] else '不要'} {','.join(x['langs'])}")
    return 0


if __name__ == '__main__':
    sys.exit(main(*map(int, sys.argv[1:2])))
