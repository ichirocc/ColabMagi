#!/usr/bin/env python3
"""Colab キーパーの動作確認。エミュレーターに開発版を入れ、ボタン・ページからの問い・落ちたときの開き直し・裏での継続を実際に動かして見る。
使い方（.github/workflows/keeper-test.yml から）: python3 keeper/test/emulator_test.py <x86_64 の debug APK> <画面の保存先>"""
import http.server
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET

APK, OUT = sys.argv[1], sys.argv[2]
PKG = 'cc.ichiro.colabkeeper'
HOST = 'http://10.0.2.2:8000'       # エミュレーターから見た、この機械
JA, ASR = r'読み込み開始 .*magi_colab_run', r'読み込み開始 .*asr_colab_run'

LOCAL = 'http://localhost:8000'     # 同じもの（adb reverse）。カメラは、安全とみなされる場所のページだけが使える

# ---- 試験用のページ: 1 秒ごとに知らせを送る。?bu = 離れる前に問いを出す、?hang = 押すと固まる、?in = 下の端に入力欄、?cam = 押すとカメラを使う ----
PAGE = '''<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width"><title>test</title>
<body style="margin:0;min-height:90vh;font:28px sans-serif;background:#cde"><p id=p>試験用のページ</p><script>
const id=Math.random().toString(36).slice(2,8), q=new URLSearchParams(location.search); let n=0;
if(q.has('in')) document.body.insertAdjacentHTML('beforeend','<input style="position:fixed;bottom:0;left:0;width:90%;font-size:28px">');
const send=(k,x='')=>fetch('/'+k+'?id='+id+'&v='+document.visibilityState+'&h='+Math.round(visualViewport.height)+'&x='+encodeURIComponent(x),{cache:'no-store'}).catch(()=>{});
if(q.has('cam')) document.body.insertAdjacentHTML('beforeend','<video id=v autoplay muted playsinline style="width:70%"></video>');
const cam=()=>navigator.mediaDevices.getUserMedia({video:true}).then(s=>{v.srcObject=s; v.onplaying=()=>{p.textContent='カメラ '+v.videoWidth+'x'+v.videoHeight; send('cam',s.getVideoTracks()[0].label)}}).catch(e=>{p.textContent=e.name; send('nocam',e.name)});
send('load'); setInterval(()=>{n++; send('tick')},1000);
addEventListener('click',()=>{p.textContent='押した'; send('tap'); if(q.has('cam')) cam(); if(q.has('hang')) setTimeout(()=>{for(;;);},300)});
if(q.has('bu')) addEventListener('beforeunload',e=>{e.preventDefault(); e.returnValue='x'});
</script>'''.encode()
SEEN = []       # (時刻, 種類, ページの印, 見えているか, 見えている高さ, 添え書き)


class Page(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = dict(urllib.parse.parse_qsl(u.query, keep_blank_values=True))
        kind = u.path.strip('/')
        if kind != 'page':
            SEEN.append((time.time(), kind, q.get('id'), q.get('v'), int(q.get('h') or 0), q.get('x')))
        body = PAGE if kind == 'page' else b'ok'
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def seen(kind, since):
    return [s for s in list(SEEN) if s[1] == kind and s[0] >= since]


def wait_seen(kind, since, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        got = seen(kind, since)
        if got:
            return got[-1]
        time.sleep(0.3)
    return None


# ---- 端末の操作 ----
def adb(*a, timeout=120):
    r = subprocess.run(['adb', *a], capture_output=True, timeout=timeout)
    return (r.stdout + r.stderr).decode('utf-8', 'replace')


def sh(cmd):
    return adb('shell', cmd)


def log():
    return [x.split(': ', 1)[1] for x in adb('logcat', '-d', '-v', 'tag', '-s', 'ColabKeeper').splitlines() if 'ColabKeeper: ' in x]


def wait_log(pattern, since, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if any(re.search(pattern, x) for x in log()[since:]):
            return True
        time.sleep(0.5)
    return False


def nodes():
    sh('rm -f /sdcard/u.xml; uiautomator dump /sdcard/u.xml')
    try:
        return list(ET.fromstring(adb('exec-out', 'cat', '/sdcard/u.xml')).iter('node'))
    except ET.ParseError:
        return []


def find(text, timeout=15):
    """画面の文字（ちょうど同じ、または含む）の位置。"""
    end = time.time() + timeout
    while True:
        for same in (True, False):
            for n in nodes():
                for t in (n.get('text') or '', n.get('content-desc') or ''):
                    if t == text or (not same and text in t):
                        x = list(map(int, re.findall(r'\d+', n.get('bounds'))))
                        return (x[0] + x[2]) // 2, (x[1] + x[3]) // 2
        if time.time() > end:
            return None
        time.sleep(0.5)


def tap(at):
    if at:
        sh('input tap %d %d' % at)
    return bool(at)


def shot(name):
    with open(os.path.join(OUT, name + '.png'), 'wb') as f:
        f.write(subprocess.run(['adb', 'exec-out', 'screencap', '-p'], capture_output=True, timeout=60).stdout)


def launch(url=None):
    sh('am start -n %s/.MainActivity%s' % (PKG, " --es url '%s'" % url if url else ''))


def pids():
    """{処理の名前: 番号}。"""
    got = {}
    for x in sh('ps -A -o PID,NAME').splitlines():
        f = x.split()
        if len(f) == 2 and f[1].startswith(PKG):
            got[f[1][len(PKG):].replace('_disable_art_image_', '') or '本体'] = f[0]
    return got


def tabs():
    """ページの処理だけ。"""
    return {k: v for k, v in pids().items() if re.match(r':(sandboxed_tab|isolatedTab|zygoteTab)', k)}


BAD = []


def check(name, ok, note=''):
    print(('✓ ' if ok else '✗ ') + name + ('（%s）' % note if note else ''), flush=True)
    if not ok:
        BAD.append(name)
        shot('failed-%d' % len(BAD))


def main():
    os.makedirs(OUT, exist_ok=True)
    srv = http.server.ThreadingHTTPServer(('0.0.0.0', 8000), Page)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    adb('root')
    adb('wait-for-device')
    sh('logcat -G 8M; settings put global window_animation_scale 0; settings put global transition_animation_scale 0')
    print(adb('install', APK).strip().splitlines()[-1])

    # 1. 入れて最初に開く: 通知と電池の許可を順に聞き、翻訳のページを開く
    launch()
    a = tap(find('Allow', 40))
    time.sleep(1)
    shot('1-battery')
    b = tap(find('Allow', 20))
    end = time.time() + 15
    while PKG not in sh('dumpsys deviceidle whitelist') and time.time() < end:
        time.sleep(0.5)
    check('最初に通知と電池の許可を順に聞く', a and b and PKG in sh('dumpsys deviceidle whitelist'))
    check('翻訳のページを読み込み始める', wait_log(JA, 0, 60))
    wait_log('読み込み完了', 0, 120)
    time.sleep(8)
    shot('1-translate')
    check('「維持中」と版を出す', find('維持中') is not None and any('v0.' in (n.get('text') or '') for n in nodes()))
    bar = {t: find(t) for t in ('翻訳', '音声', '再読込', 'メニュー')}
    check('ボタンが並んでいる', all(bar.values()), str(bar))
    check('常駐している', 'isForeground=true' in sh('dumpsys activity services ' + PKG))

    # 2. 音声・再読込（本物の Colab のページ）
    m = len(log())
    tap(bar['音声'])
    check('「音声」で音声のページを読み込み始める', wait_log(ASR, m, 20))
    wait_log('読み込み完了', m, 120)
    time.sleep(8)
    shot('2-asr')
    m = len(log())
    tap(bar['再読込'])
    check('「再読込」で読み込み始める', wait_log(ASR, m, 20))
    wait_log('読み込み完了', m, 120)
    time.sleep(8)
    m = len(log())
    tap(bar['音声'])
    check('開いているページのボタンをもう一度押しても開き直す', wait_log(ASR, m, 20))
    wait_log('読み込み完了', m, 120)

    # 3. 離れる前の問い（Colab は、保存していない変更があると出す。0.1.0 で押しても反応しなかった原因）
    t = time.time()
    launch(HOST + '/page?bu=1')
    wait_seen('tick', t)
    time.sleep(1)
    centre = tuple(map(int, re.findall(r'(\d+)x(\d+)', sh('wm size'))[-1]))
    centre = (centre[0] // 2, centre[1] // 2)
    tap(centre)         # 一度も触っていないページは、問いを出せない決まり
    check('試験用のページに触れる', wait_seen('tap', t) is not None)
    m = len(log())
    tap(bar['翻訳'])
    no = find('やめる')
    shot('3-ask')
    check('離れる前の問いを出す', no is not None)
    t = time.time()
    tap(no)
    time.sleep(8)
    check('「やめる」なら今のページのまま', not any('読み込み開始' in x or '作り直' in x for x in log()[m:]) and len(seen('tick', t)) >= 5, '%d 回/8 秒' % len(seen('tick', t)))
    m = len(log())
    tap(bar['翻訳'])
    yes = find('開き直す')
    time.sleep(6)
    check('答えるまで窓を作り直さない', yes is not None and not any('読み込み開始' in x or '作り直' in x for x in log()[m:]))
    tap(yes)
    check('「開き直す」で翻訳のページへ移る', wait_log(JA, m, 20))

    # カメラ（Google のログインで、顔を映す本人確認を求められることがある）
    adb('reverse', 'tcp:8000', 'tcp:8000')
    t = time.time()
    launch(LOCAL + '/page?cam=1')
    wait_seen('tick', t)
    tap(centre)
    a = tap(find('While using the app', 20))
    no = find('許可しない')
    shot('3-camera-ask')
    check('カメラの許可を、Android とアプリが順に聞く', a and no is not None and find('localhost がカメラを使おうとしています') is not None)
    tap(no)
    got = wait_seen('nocam', t, 10)
    check('「許可しない」なら、ページはカメラを使えない', got is not None and not seen('cam', t), got and got[5])
    tap(centre)
    tap(find('許可'))
    got = wait_seen('cam', t, 20)
    time.sleep(2)
    shot('3-camera-on')
    check('「許可」なら、前のカメラが映る', got is not None and 'front' in got[5].lower(), got and got[5])

    # 4. 固まったページ
    t = time.time()
    launch(HOST + '/page?hang=1')
    wait_seen('tick', t)
    tap(centre)
    wait_seen('tap', t)
    time.sleep(3)
    m, t = len(log()), time.time()
    tap(bar['音声'])
    ok = wait_log(ASR, m, 60)
    check('ページが固まっていても「音声」で開ける', ok, '%.0f 秒' % (time.time() - t))
    wait_log('読み込み完了', m, 120)

    # 5. ページの処理が落ちる・止められる → 同じ「音声」のページを開き直す
    m = len(log())
    print('  動いている処理:', ' '.join(pids()))
    got = tabs()
    sh('kill -9 ' + ' '.join(got.values()))
    check('ページの処理が落ちたら、同じページを開き直す', bool(got) and wait_log(ASR, m, 40), ' '.join(got) + ' → ' + ' / '.join(log()[m:m + 3]))
    wait_log('読み込み完了', m, 120)
    time.sleep(5)
    shot('5-after-crash')

    # 6. 画面の作り直し（文字の大きさを変えたとき）でも、ページはそのまま
    t = time.time()
    launch(HOST + '/page')
    first = wait_seen('tick', t)
    sh('settings put system font_scale 1.15')
    time.sleep(6)
    t = time.time()
    time.sleep(5)
    now = seen('tick', t)
    check('画面が作り直されてもページは続く', bool(first and now) and {x[2] for x in now} == {first[2]}, '%d 回/5 秒' % len(now))
    shot('6-recreated')
    sh('settings put system font_scale 1.0')
    time.sleep(4)

    # 7. 裏で続くか: 別のアプリへ → 画面を消す → 端末が深く眠る（Doze）
    def beat(name, seconds):
        t = time.time()
        time.sleep(seconds)
        got = seen('tick', t)
        adj = {k: sh('cat /proc/%s/oom_score_adj' % v).strip() for k, v in {'本体': pids().get('本体'), **tabs()}.items()}
        check(name + 'も続く', len(got) >= seconds * 0.8 and {x[2] for x in got} == {first[2]} and {x[3] for x in got} == {'visible'},
              '%d 回/%d 秒、%s、止められにくさ %s' % (len(got), seconds, {x[3] for x in got}, adj))
    sh('input keyevent KEYCODE_HOME')
    beat('別のアプリに移って', 30)
    sh('input keyevent KEYCODE_SLEEP')
    beat('画面を消して', 40)
    sh('dumpsys battery unplug; dumpsys deviceidle force-idle')
    print('  深い眠り:', sh('dumpsys deviceidle get deep').strip())
    beat('端末が深く眠って', 60)
    sh('dumpsys deviceidle unforce; dumpsys battery reset; input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard')
    launch()
    time.sleep(3)
    shot('7-back')
    t = time.time()
    tap(centre)
    check('戻ったあとも、同じページを操作できる', (wait_seen('tap', t, 10) or (0, 0, 0))[2] == first[2])

    # 文字を入れるとき（Google へのログインなど）、キーボードの分だけページが縮む
    sh('settings put secure show_ime_with_hard_keyboard 1')
    t = time.time()
    launch(HOST + '/page?in=1')
    tall = (wait_seen('tick', t) or (0,) * 5)[4]
    size = tuple(map(int, re.findall(r'(\d+)x(\d+)', sh('wm size'))[-1]))
    y = size[1] - 63 - 60       # 下の端（操作の帯の上）の入力欄
    tap((size[0] // 3, y))
    time.sleep(6)
    t = time.time()
    small = (wait_seen('tick', t) or (0,) * 5)[4]
    shot('7-keyboard')
    check('キーボードを出すと、ページが上に収まる', 0 < small < tall * 0.8, '高さ %d → %d、%s' % (tall, small, sh('dumpsys input_method | grep -o mInputShown=[a-z]*').split()))
    sh('input keyevent KEYCODE_BACK')
    time.sleep(1)

    # 8. アプリごと止められる → 常駐が起き直し、最後の Colab のページを開き直して知らせる
    sh('input keyevent KEYCODE_HOME')
    time.sleep(2)
    m = len(log())
    sh('kill -9 ' + pids()['本体'])
    check('アプリごと止められても、自動で「音声」を開き直す', wait_log('アプリごと止められたので再開: 「音声」', m, 90) and wait_log(ASR, m, 60), ' / '.join(log()[m:m + 3]))
    wait_log('読み込み完了', m, 120)
    time.sleep(1)
    check('開き直したことを通知する', '開き直しました' in sh('dumpsys notification --noredact'))
    m = len(log())
    launch()
    time.sleep(6)
    check('画面を開いても、二重には読み込まない', not any('読み込み開始' in x for x in log()[m:]))
    shot('8-reopened')

    # 9. 電波が切れているとき
    m = len(log())
    sh('cmd connectivity airplane-mode enable')
    time.sleep(3)
    tap(bar['再読込'])
    check('つながらないことを画面に出す', wait_log('読み込めませんでした', m, 30) and find('ネットにつながりません') is not None)
    shot('9-offline')
    sh('cmd connectivity airplane-mode disable')
    n = len(log())
    check('つながったら自動で開き直す', wait_log('ネットにつながりました', n, 40) and wait_log(ASR, n, 20))
    wait_log('読み込み完了', n, 120)

    # 10. 記録・上書きの更新・終了
    tap(bar['メニュー'])
    tap(find('記録'))
    check('記録を見られる', find('共有') is not None)
    shot('10-log')
    tap(find('閉じる'))
    print(adb('install', '-r', APK).strip().splitlines()[-1])
    m = len(log())
    launch()
    check('上書きで更新しても、最後のページから始まる', wait_log('「音声」を開きます', m, 30) and wait_log(ASR, m, 30))
    m = len(log())
    sh('am startservice -n %s/.KeepService -a %s.STOP' % (PKG, PKG))
    time.sleep(4)
    check('通知の「終了」で常駐と画面を閉じる', wait_log('終了します', m, 5) and 'isForeground=true' not in sh('dumpsys activity services ' + PKG)
          and PKG not in sh('dumpsys activity activities | grep -i topResumedActivity'))
    m = len(log())
    launch()
    check('終了のあとも、また開ける', wait_log(ASR, m, 30))

    print('--- 記録 ---')
    print('\n'.join(log()[-160:]))
    fatal = [x for x in adb('logcat', '-d', '-v', 'tag', '-s', 'AndroidRuntime:E').splitlines() if PKG in x or 'FATAL' in x or 'Exception' in x]
    check('アプリの異常終了なし', not fatal, ' / '.join(fatal[:4]))
    print('結果: ' + ('すべて OK' if not BAD else '%d 件だめ: %s' % (len(BAD), '、'.join(BAD))))
    return 1 if BAD else 0


if __name__ == '__main__':
    code = main()
    sys.stdout.flush()
    os._exit(code)
