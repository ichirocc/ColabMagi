"""もう動いている Colab の機械に、2 つ目のカーネルで相乗りして、空いている CPU で音声を文字にする（.github/workflows/colab-beside.yml）。

  python tools/colab_beside.py link   # 学習の機械を見つけて用意を始め、ドライブの許可のページを作る（$DIR/link.txt）
  python tools/colab_beside.py go     # ご本人が許可するのを待ってつなぎ、終わるまで見守る
  python tools/colab_beside.py end    # test のとき、自分で開けた機械を返す

条件は tools/colab_beside.json。action: test = 自分で安い CPU の機械を開けて試す / beside = 動いている TPU の機械に相乗りする。
学習の機械は作り直さない・返さない・学習のカーネルに触らない。許可のページと細かい記録は暗号にして渡し、公開の記録には進みだけを出す。
使う道具は、翻訳の側の colab_permit.py（許可）と、Google 公式の google-colab-cli。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.environ.get('BESIDE_DIR', '/tmp/beside')
AT = f'{DIR}/at.json'


def conf() -> dict:
    with open(f'{HERE}/colab_beside.json', encoding='utf-8') as f:
        return json.load(f)


def keep(*a) -> None:
    """暗号にして渡す記録にだけ書く。"""
    with open(f'{DIR}/detail.log', 'a', encoding='utf-8') as f:
        print(time.strftime('%H:%M:%S'), *a, file=f)


def state():
    from colab_cli.auth import AuthProvider
    from colab_cli.common import state as s
    s.auth_provider, s.config_path = AuthProvider.ADC, f'{DIR}/sessions.json'
    os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = f'{DIR}/adc.json'
    return s


def find(endpoint: str = ''):
    """動いている機械。endpoint が無ければ TPU の機械（1 台のときだけ）。"""
    got = state().client.list_assignments()
    hit = [a for a in got if (a.endpoint == endpoint if endpoint else a.accelerator.value.startswith('V'))]
    if len(hit) > 1:
        raise SystemExit('TPU の機械が 2 台あり、どちらか決められません')
    return hit[0] if hit else None


def propagate(endpoint: str, dry: bool) -> dict:
    """ドライブの許可を機械に渡す（google-colab-cli の drivemount と同じやりとり）。dry = 許可が済んでいるかをたずねるだけ。"""
    from colab_cli.auth import get_credentials
    from colab_cli.commands.automation import _parse_propagation_response as parse
    s = state()
    http, url = get_credentials(provider=s.auth_provider), f'{s.client.colab_domain}/tun/m/credentials-propagation/{endpoint}'
    p = {'authuser': '0', 'authtype': 'dfs_ephemeral', 'version': '2', 'dryrun': 'true', 'propagate': 'true', 'record': 'false'}
    r = http.request('GET', url, params=p)
    token = parse(r).get('token')
    if r.status_code != 200 or not token:
        keep('propagate GET', r.status_code, r.text[:300])
        return {}
    r = http.request('POST', url, params={**p, 'dryrun': str(dry).lower()}, headers={'x-goog-colab-token': token}, files={'file_id': (None, 'empty.ipynb')})
    if r.status_code != 200:
        keep('propagate POST', r.status_code, r.text[:300])
        return {}
    return {'success': True} if not dry else parse(r)


def cell(step: str, timeout: float = 120) -> dict:
    """自分のカーネルでセルを 1 つ動かす。学習のカーネルと同じものにつながったら、何も送らずに止まる。"""
    from colab_cli.commands.automation import _send_colab_reply
    from colab_cli.runtime import ColabRuntime
    with open(AT) as f:
        at = json.load(f)
    a = find(at['endpoint'])
    if not a:
        return {'gone': True}
    info = a.runtime_proxy_info
    rt = ColabRuntime(info.url, info.token, kernel_id=at.get('kernel'))
    try:
        if not at.get('kernel'):
            from jupyter_kernel_client.manager import KernelHttpManager
            old = {k['id'] for k in KernelHttpManager(server_url=info.url, token=info.token, headers={'X-Colab-Client-Agent': 'colab-cli', 'X-Colab-Runtime-Proxy-Token': info.token}).list_kernels()}
            keep('前からあるカーネル', len(old))
            at['kernel'] = rt.kernel_client.id
            if at['kernel'] in old or not old:
                raise SystemExit('学習と別のカーネルを作れたことを確かめられません')
            with open(AT, 'w') as f:
                json.dump(at, f)

        def hook(msg, ws):
            if msg.get('content', {}).get('request', {}).get('authType') != 'dfs_ephemeral':
                return False
            keep('許可を渡した', propagate(at['endpoint'], False))
            _send_colab_reply(ws, msg, msg.get('metadata', {}).get('colab_msg_id'))
            return True

        rt.colab_request_hook = hook
        with open(f'{HERE}/beside_cell.py', encoding='utf-8') as f:
            code = f.read().replace("STEP, C = 'check', {}", f'STEP, C = {step!r}, {at["conf"]!r}', 1)
        out = rt.execute_code(code, allow_stdin=True, timeout=timeout)
    finally:
        rt.stop()
    text = ''.join(o.get('text', '') for o in out)
    keep(step, text[-6000:], *[f"{o.get('ename')}: {o.get('evalue')}" for o in out if o.get('output_type') == 'error'])
    ans = [ln for ln in text.splitlines() if ln.startswith('BESIDE ')]
    return json.loads(ans[-1][7:]) if ans else {'error': step}


def try_cell(step: str, timeout: float = 120) -> dict:
    """見守りの途中の通信の失敗では止まらない。"""
    try:
        return cell(step, timeout)
    except Exception as e:  # noqa: BLE001
        keep(step, type(e).__name__, str(e)[:300])
        return {'error': type(e).__name__}


def colab(*a: str) -> subprocess.CompletedProcess:
    r = subprocess.run(['colab', '--auth=adc', '--config', f'{DIR}/sessions.json', *a], capture_output=True, text=True, env=dict(os.environ, GOOGLE_APPLICATION_CREDENTIALS=f'{DIR}/adc.json'))
    keep('colab', a[0], r.returncode, (r.stdout + r.stderr)[-1500:])
    return r


def open_test() -> str:
    """試し: 自分の CPU の機械を開け、学習のふりをするプロセスと、ふさがったカーネルを作る。"""
    if colab('new', '-s', 'beside-test', '--high-mem').returncode:
        raise SystemExit('試しの機械が取れません')
    with open(f'{DIR}/sessions.json') as f:
        end = json.load(f)['beside-test']['endpoint']
    code = "import subprocess, time\np = subprocess.Popen(['sleep', '2400'], start_new_session=True)\nopen('/content/magi_runner.pid', 'w').write(str(p.pid))\nprint('WATCH', flush=True)\ntime.sleep(2400)\n"
    with open(f'{DIR}/busy.py', 'w') as f:
        f.write(code)
    subprocess.Popen(['colab', '--auth=adc', '--config', f'{DIR}/sessions.json', 'exec', '-s', 'beside-test', '-f', f'{DIR}/busy.py', '--timeout', '0'],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True, env=dict(os.environ, GOOGLE_APPLICATION_CREDENTIALS=f'{DIR}/adc.json'))
    time.sleep(25)
    return end


def link() -> int:
    import colab_permit
    c, t0 = conf(), time.time()
    os.makedirs(DIR, exist_ok=True)
    if colab_permit.main(['restore', f'{DIR}/adc.json']):
        return 1
    end = open_test() if c['action'] == 'test' else ''
    while not end:
        a = find()
        if a:
            end = a.endpoint
        elif time.time() - t0 > 60 * c['wait_min']:
            print('学習の機械が付きませんでした')
            return 1
        else:
            time.sleep(45)
    print(f'学習の機械が見つかりました（{(time.time() - t0) / 60:.0f} 分）', flush=True)
    with open(AT, 'w') as f:
        json.dump({'endpoint': end, 'conf': {k: c[k] for k in ('branch', 'name', 'out', 'plan', 'max_hours', 'train_min', 'sample')}}, f)
    for _ in range(20):   # 機械が付いてから学習が始まるまで、少しかかる
        s = cell('check')
        if s.get('train'):
            break
        time.sleep(30)
    else:
        print('学習が動いていません')
        return 1
    print(f"学習を確認。CPU {s['cpus']} 個のうち学習が使っているのは {s['busy']}、空きメモリ {s['MemAvailable']} GB", flush=True)
    if s['MemAvailable'] < 12 or not s['ffmpeg'] or not s['uv']:
        print('相乗りの条件を満たしません')
        return 1
    print('用意を始めました', cell('launch').get('launched'), flush=True)
    r = propagate(end, True)
    with open(f'{DIR}/link.txt', 'w') as f:
        f.write(r.get('unauthorized_redirect_uri') or ('済み' if r.get('success') else 'なし'))
    print('許可のページ:', 'できました' if r.get('unauthorized_redirect_uri') else '許可は済み' if r.get('success') else '作れませんでした', flush=True)
    return 0


def go() -> int:
    c, t0 = conf(), time.time()
    with open(AT) as f:
        end = json.load(f)['endpoint']
    if c['action'] == 'test':
        got = try_cell('sample', 300)
    else:
        n = 0
        while not propagate(end, True).get('success'):
            n += 1
            if n % 15 == 0:
                s = try_cell('watch')
                print(f"許可を待っています（{(time.time() - t0) / 60:.0f} 分）", flush=True)
                if s.get('gone') or s.get('train') is False:
                    print('許可の前に学習が終わりました')
                    return 1
            time.sleep(20)
        print('許可を受け取りました', flush=True)
        got = try_cell('drive', 900)
    print('音声のファイル:', f"{got['copied_mb']} MB を写しました（{got['sec']} 秒）" if 'copied_mb' in got else '写せませんでした', flush=True)
    if 'copied_mb' not in got:
        return 1
    lost = 0
    while True:
        s = try_cell('watch')
        lost = lost + 1 if 'error' in s else 0
        if s.get('gone') or lost > 10:
            print('機械が返されました（保存はドライブに 1 分ごとに済んでいます）' if s.get('gone') else '機械につながらなくなりました')
            return 0
        st = s.get('status') or {}
        if not lost:
            print(f"文字起こし {st.get('done', 0)}/{st.get('total', '?')} 件（{st.get('setting') or '用意中'}、残り約 {st.get('left_min')} 分）、学習の CPU {s['busy']}、空きメモリ {s['free_gb']} GB", flush=True)
            if not s['mine']:
                break
        time.sleep(60 if c['action'] == 'test' else 240)
    if c['action'] != 'test':
        print('ドライブを外しました' if try_cell('close', 300).get('mounted') is False else 'ドライブを外せませんでした')
    print('終わり:', st.get('state'))
    return 0 if st.get('state') in ('finished', 'stopped') else 1


def end() -> int:
    if conf()['action'] == 'test' and os.path.exists(f'{DIR}/adc.json'):
        r = colab('stop', '-s', 'beside-test').returncode
        print('試しの機械を返しました' if not r else '試しの機械を返せませんでした')
        return r
    return 0


if __name__ == '__main__':
    try:
        rc = {'link': link, 'go': go, 'end': end}[sys.argv[1]]()
    except Exception as e:  # noqa: BLE001  公開の記録に、接続先の入った文を出さない
        import traceback
        os.makedirs(DIR, exist_ok=True)
        keep(traceback.format_exc())
        print('止まりました:', type(e).__name__)
        rc = 1
    raise SystemExit(rc)
