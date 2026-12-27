"""Kaggle の TPU の実行を操作する（GitHub Actions の kaggle-tpu-train.yml から）。

  python tools/tpu_ctl.py inspect <kernel>     状態と、取り消しに使う実行番号を調べる（中身や秘密の値は表示しない）
  python tools/tpu_ctl.py cancel <kernel>      自分で並ばせた実行を取り消す（TPU は 1 人 1 つしか並べないため、並び直すときに使う）
  python tools/tpu_ctl.py delete <kernel>      番号が分からず取り消せないとき、お試し用のノートブックごと消す（名前が magi-tpu- で始まるものだけ）
  python tools/tpu_ctl.py logs <kernel> [秒]   実行中の記録を読む（終わった後は全部の記録）
  python tools/tpu_ctl.py fetch <kernel> <置き場所> [名前の正規表現]   終わった実行の出力を取る（省くと、点の表と上位の重みをまとめた top.tar）
"""
import json
import os
import re
import sys
import time


# この記録は公開される。tpu_train.py が点だけを書いた行（時刻つき）と、エラーの場所だけを見せる
SHOW = re.compile(r'\d\d:\d\d:\d\d |TPU_BOOT|TPU の|学習の準備|コードを取れません|Traceback|  File "|[\w.]*(Error|Exception)\b')
SAFE = re.compile(r'[^\x20-\x7e]+')  # エラーの行は、文が混ざらないよう英数字だけにする


def _api():
    from kaggle.api.kaggle_api_extended import KaggleApi
    a = KaggleApi()
    a.authenticate()
    return a


def _raw(client, method: str, body: dict) -> dict:
    """kagglesdk が捨てる項目（実行番号など）も見えるように、返ってきた JSON をそのまま読む。"""
    http = client._http_client
    http._init_session()
    url = http._get_request_url('kernels.KernelsApiService', method)
    r = http._session.post(url, json=body, headers=http._session.headers, auth=http._session.auth, timeout=60)
    try:
        return {'http': r.status_code, 'json': r.json()}
    except ValueError:
        return {'http': r.status_code, 'text': r.text[:300]}


def session_ids(client, user: str, slug: str) -> tuple:
    st = _raw(client, 'GetKernelSessionStatus', {'userName': user, 'kernelSlug': slug})
    gk = _raw(client, 'GetKernel', {'userName': user, 'kernelSlug': slug})
    out = _raw(client, 'ListKernelSessionOutput', {'userName': user, 'kernelSlug': slug, 'pageSize': 5})
    meta = (gk.get('json') or {}).get('metadata') or {}
    print('status', st.get('http'), json.dumps(st.get('json') or st.get('text'), ensure_ascii=False)[:600])
    print('metadata', gk.get('http'), json.dumps({k: v for k, v in meta.items() if isinstance(v, (int, str, bool))}, ensure_ascii=False)[:900])
    print('output', out.get('http'), 'keys', list((out.get('json') or {}).keys()))
    text = json.dumps(st) + json.dumps(out)
    # 並んでいる間は番号が返らないことがある。記録の入口・一覧・1 つ前の版からも探す
    http = client._http_client
    base = http._endpoint.rstrip('/')
    for path in (f'/v1/kernels/logs/stream/{user}/{slug}', f'/v1/kernels/status/{user}/{slug}', f'/v1/kernels/output/{user}/{slug}?pageSize=1'):
        try:
            r = http._session.get(base + path, headers=http._session.headers, auth=http._session.auth, timeout=25, stream=True)
            t = next(r.iter_content(1500), b'').decode('utf-8', 'ignore')
        except Exception as e:  # noqa: BLE001
            r, t = None, f'{type(e).__name__}: {str(e)[:120]}'
        print('  ', path.split('/')[3], getattr(r, 'status_code', '-'), re.sub(r'https?://\S+', '<url>', t)[:500].replace('\n', ' '))
        text += t
    ids = {int(x) for x in re.findall(r'kf/(\d+)', text)} | {int(x) for x in re.findall(r'"\w*[sS]ession\w*[iI]d"\s*:\s*"?(\d+)', text)}
    return st, sorted(ids)


def fetch(a, kernel: str, dst: str, pattern: str = r'(^|/)(top\.tar|state\.json|tpu_boot\.json)$') -> None:
    files, _ = a.kernels_output(kernel, dst, file_pattern=pattern, force=True, quiet=True)
    for p in sorted(files):
        print(os.path.relpath(p, dst), os.path.getsize(p))


def main(argv: list) -> int:
    cmd, slug = argv[0], argv[1]
    user = os.environ['KAGGLE_USERNAME']
    a = _api()
    if cmd == 'fetch':
        fetch(a, f'{user}/{slug}', *argv[2:4])
        return 0
    with a.build_kaggle_client() as c:
        if cmd == 'logs':
            t0, limit = time.time(), float(argv[2]) if len(argv) > 2 else 60
            try:
                for ev in a.kernels_logs_stream(f'{user}/{slug}'):
                    for ln in (ev.get('data') or '').splitlines():
                        if SHOW.match(ln):
                            print(ln[:600] if ln[2:3] == ':' or 'TPU' in ln[:4] else SAFE.sub('?', ln)[:300], flush=True)
                    if time.time() - t0 > limit:
                        break
            except Exception as e:  # noqa: BLE001
                print(f'記録を読めません: {type(e).__name__}: {str(e)[:300]}')
            return 0
        st, ids = session_ids(c, user, slug)
        print('実行番号の候補', ids)
        if cmd in ('cancel', 'delete'):
            for i in ids:
                r = _raw(c, 'CancelKernelSession', {'kernelSessionId': i})
                print('取り消し', i, r.get('http'), json.dumps(r.get('json') or r.get('text'), ensure_ascii=False)[:300])
            time.sleep(8)
            now = str(a.kernels_status(f'{user}/{slug}').status)
            print('取り消し後', now)
            if cmd == 'delete' and slug.startswith('magi-tpu-') and ('QUEUED' in now or 'RUNNING' in now):
                a.kernels_delete(f'{user}/{slug}', no_confirm=True)
                time.sleep(10)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
