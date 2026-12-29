"""運び方「file」: 用件を並べたファイルを受け取り、返事を並べたファイルを返す（Kaggle のように外から呼べない機械で使う）。

用件のファイルは 1 行に 1 つ、橋（bridge）で送るのと同じ形 {"path": "/translate" | "/cmd", "body": {...}}。
返事のファイルは 1 行に 1 つ、取り決め v1 の返りそのまま（訳は終わった順。番号 id で照らす）。
中身は同じ取り決めなので、アプリの読み書きは橋と共通にできる。会話には使えない（1 回の往復が分単位）。

  run(middle, 行の並び, 書く関数)   … middle.py の Middle を渡す（push は使わずに作ること）
"""
from __future__ import annotations

import json
import time


def run(mid, lines, write, wait_s=3600.0, nap=0.01) -> dict:
    got = []
    mid.hub.push = lambda x: got.append(x) or True     # 訳は終わりしだい、ここへ届く
    inflight, n, bad, seq = set(), 0, 0, 0
    t_end = time.time() + wait_s

    def drain(room=1) -> bool:
        """届いた訳を書き、送れる空き（window）が room 以上になるまで待つ。"""
        while True:
            while got:
                r = got.pop(0).get('result') or {}
                inflight.discard(r.get('id'))
                write(json.dumps(r, ensure_ascii=False))
            with mid.lock:
                free = mid.hub.window - len(mid.hub.inflight) if mid.hub.phase == 'ready' else 0
                busy = mid.hub.phase in ('download', 'load', 'selftest') or mid.hub.job
                dead = mid.hub.phase in ('error', 'stopped') and not busy and not mid.hub.inflight
            if dead and inflight and not got:           # もう進まない（モデルが使えなくなった、止まった）: 残りは訳せなかったと書いて先へ
                for i in sorted(inflight):
                    write(json.dumps({'v': 1, 'error': 'not_ready', 'id': i}))
                inflight.clear()
            if (free >= room and not busy) or (not inflight and not busy):
                return True
            if time.time() > t_end:
                return False
            time.sleep(nap)

    for ln in lines:
        if not ln.strip():
            continue
        try:
            f = json.loads(ln)
            if 'magi' in f:                             # 先頭の名札（どの形の何版か）。版が違えば全部やめる
                if f.get('v') != 1:
                    write(json.dumps({'v': 1, 'error': 'bad_request'}))
                    break
                write(json.dumps({'magi': 'bigtr-file', 'v': 1, 'kind': 'res'}))
                continue
            path, body = f['path'], dict(f.get('body') or {}, v=1)
        except (ValueError, KeyError, TypeError):
            bad += 1
            write(json.dumps({'v': 1, 'error': 'bad_request'}))
            continue
        if not drain():
            break
        if path == '/translate':
            seq += 1
            body.update({'async': True, 'seq': seq})
            body.pop('deadline_ms', None)               # ファイルは急がない: 間に合わないから断る、をしない
        r = mid.handle(path, body, 'file')
        n += 1
        if path == '/translate' and r.get('state') == 'accepted':
            inflight.add(body.get('id'))
        else:
            write(json.dumps(r, ensure_ascii=False))    # コマンドの返り、すぐ返った訳、エラー
    drain(room=10 ** 9)                                 # 残りが全部届くまで
    return {'lines': n, 'bad': bad, 'left': len(inflight)}
