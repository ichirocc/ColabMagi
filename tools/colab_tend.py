"""見張りの通信が切れて残った学習の機械を、別のカーネルから見守り、終わったら返す（tools/colab_beside.json の action: tend）。

学習はカーネルから切り離して動いているので、見張りが切れても続いていることがある。slot の学習が入った機械だけを扱う。
結果が保存できた・学習が止まった・up_min（機械が付いてからの分）を過ぎた、のどれかで返す。様子が読めないうちは返さない。"""
from __future__ import annotations

import json
import os
import time

import colab_beside as b

HERE = os.path.dirname(os.path.abspath(__file__))


def look(a, slot: str, kernels: dict) -> dict:
    from colab_cli.runtime import ColabRuntime
    info = a.runtime_proxy_info
    rt = ColabRuntime(info.url, info.token, kernel_id=kernels.get(a.endpoint))
    try:
        kernels[a.endpoint] = rt.kernel_client.id
        with open(f'{HERE}/tend_cell.py', encoding='utf-8') as f:
            out = rt.execute_code(f.read().replace("SLOT = ''", f'SLOT = {slot!r}', 1), timeout=90)
    finally:
        rt.stop()
    got = [ln for o in out for ln in o.get('text', '').splitlines() if ln.startswith('BESIDE ')]
    if not got:
        raise RuntimeError('答えがありません: ' + str(out)[:500])
    return json.loads(got[-1][7:])


def tend(c: dict) -> int:
    kernels, mine, seen, lost = {}, '', False, 0
    while lost < 12:
        time.sleep(0 if not kernels else 120)
        try:
            got = [a for a in b.state().client.list_assignments() if (a.endpoint == mine if mine else a.accelerator.value == c['accelerator'])]
            b.keep('機械', [(a.endpoint, a.accelerator.value) for a in got])
            if not got:
                print('機械は、もう付いていません' if seen or not lost else '見つかりません', flush=True)
                return 0
            for a in got:
                s = look(a, c['slot'], kernels)
                b.keep(json.dumps(s, ensure_ascii=False))
                if s['ours']:
                    mine, seen, lost = a.endpoint, True, 0
                    break
            else:
                print('この学習の機械ではないので、触りません', flush=True)
                return 1
        except Exception as e:  # noqa: BLE001  通信の失敗では、返さずにもう一度見る
            lost += 1
            b.keep(type(e).__name__, str(e)[:500])
            print('様子が読めません:', type(e).__name__, flush=True)
            time.sleep(20)
            continue
        print(f"学習 {'動いている' if s['alive'] else '止まっている'}、全体の {s['pct'] or '?'}、保存 {'済み' if s['saved'] else 'まだ'}、機械が付いて {s['up_min']} 分", flush=True)
        if s['saved'] or not s['alive'] or s['up_min'] >= c['up_min']:
            b.state().client.unassign(mine)
            left = [a.endpoint for a in b.state().client.list_assignments()]
            print('機械を返しました' if mine not in left else '機械がまだ残っています', f'（ほかに {len([x for x in left if x != mine])} 台）', flush=True)
            return int(mine in left)
    print('様子が読めないまま終わります。機械は返していません', flush=True)
    return 1
