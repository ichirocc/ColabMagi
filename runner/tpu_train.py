"""Kaggle の TPU（8 チップ）で、条件の違う学習を 8 本同時に走らせる。runner/tpu_boot.py が最新のコードを取ってから呼ぶ。
Colab の GPU（1 台）でも動く（runner/colab_lab.py が呼ぶ）。そのときは、条件を 1 つずつ順に動かす。

流れ: TPU と部品の確認 → 保管場所（読むだけ）から材料を取り出す → 字幕ふうの悪い対訳を外したデータを作る →
      8 本を 1 歩ずつそろえて学習（Phase 1 → Phase 2）→ 開発用の問題（判定には入れていない）を訳して採点 → 重みと点を残す。
何を試すかは tools/tpu_train.json の runs。run ごとに別のプロセスで動かすので、1 つが失敗しても次へ進む。run が全部終わると
GitHub の今の計画を読み直し、足された run があれば続ける（失敗した run も、n を増やして push すればやり直す）。なければ idle_min 分で終わる
（失敗が残っているときは、直す時間として fix_min 分まで待つ）。
記録には点だけを出し、問題文や訳は出さない。本番にも保管場所にも書き込まない。

  python runner/tpu_train.py             全体（親。JAX は読み込まない）
  python runner/tpu_train.py run <id>    1 つの run（子）

環境変数: TPU_PLAN = 計画のファイル（tools/ の中の名前）、TPU_GPU=1 = GPU を使う、TPU_PACK = 保管場所の store.pack の場所（Kaggle では自動で探す）
"""
import collections
import functools
import glob
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, 'pipeline')]
os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')   # Colab の TPU の torch は、読み込むときに自分で TPU につなごうとして止まる（TPU は JAX が使う）
OUT = os.environ.get('TPU_OUT', '/kaggle/working')
TMP = os.environ.get('TPU_TMP', '/tmp/tpu')
WORK, BUILD, BIG, HF = (os.path.join(TMP, d) for d in ('work', 'build', 'build_big', 'hf'))
ALT_BACK = 'pivot_human_alt_vi_ja.jsonl'  # ALT（日→越の人の訳）を逆向きにしたもの
MINED = 'distill_cpo_mined.jsonl'  # 本番が実際にまちがえた文の対（正 = 人の訳、誤 = 本番の訳。保管場所だけに置く）
KEPT = 'own_kept_rows.jsonl'  # 学習のあとも訳を変えたくない自作の文と、その訳（hold と一緒に使う。保管場所だけに置く）
HINTED = 'app_path_rows.jsonl'  # アプリが言い換えたりヒントを付けたりする文（helped の材料。保管場所だけに置く）
FETCH_TRIES = 8  # 保管場所に足したばかりのファイルが届くのを待つ回数（1 回に 2 分ほど）
MODEL, REV = 'pfnet/plamo-3-translate-0.8b', '81cf269eda669a128657aae7337fe6518eda772a'
GGUF_REV = '7de4409f'
LANES, LENGTH = 8, 384  # 1 歩で見る量 = 8 列 × 384 語 ≒ 32 文（GPU の学習の実効バッチと同じ）
BUCKETS = (96, 160, 256, 448)  # 訳すときの入力の長さ（決まった長さにそろえるほどコンパイルが少ない）
# bare = ネ→日の行のうち、原文の句読点を外して見せる割合（アプリのネパール語の音声認識は「।」「,」「?」を書かない）
# answers = 強化学習の対の「正しい訳」（数・日・禁止など、現場の誤りの型の文）を、訳の学習（p1）の行にも足す回数。一から学ぶと、この型だけが本番に大きく負けるため
DEFAULT = {'init': 'new', 'scale': 1.0, 'form': 'mix', 'general': 'human', 'ctx': 0.0, 'bare': 0.0, 'answers': 0, 'base': 'bf16', 'seed': 1,
           'p1': {'epochs': 2, 'lr': 1.2e-4, 'ratio': 4.0, 'warm': 0.06, 'wd': 0.03, 'drop': 0.05, 'neft': 5.0, 'clip': 1.0},
           'p2': {'epochs': 2, 'lr': 2e-5, 'ratio': 2.0, 'warm': 0.1, 'wd': 0.03, 'drop': 0.05, 'neft': 0.0, 'clip': 0.5},
           'cpo': None, 'ann': None}
# 強化学習（正しい訳と誤った訳の対）と仕上げ。どちらもパイプラインの Phase 3・4 と同じ値。条件に "cpo": {} のように書くと使う
# usual = パイプラインと同じ対（候補集・合成・いまの誤訳）を使う。mined = 本番が実際にまちがえた文の対（MINED）も使う。rank = 自分の訳を並べて作る対も使う（RANK の値を上書きする辞書。None なら使わない）
# hard = 正しい訳と誤った訳の差（1 語あたりの対数確率）がこの値より小さい対、つまりまだ見分けられていない対だけを学ばせる（毎回選び直す。残りは easy の割合だけ混ぜる）。
# hold = 対と一緒に「変えたくない文」（学習用の人の訳から hold_rows 文）を流し、その文での語の確率を学習前の重みに近いままにする力の強さ（KL）。0 なら使わない。
#   kept = 自作の文（KEPT: 珍しい言葉・曜日・順番・否定の文）も「変えたくない文」に足す。人の訳だけでは、教えていない珍しい言葉（血便・卵など）や「忘れなかった」の訳がくずれた（12-24）
#   苦手な型だけを hard で学ばせて hold で残りを守るのが、12-23 に手元で本番の訳をいちばん良くした学ばせ方（一般文 +1.5・現場の型も本番より上）
#   もう見分けられる対まで何周も学ばせると、正しい訳そのものの丸暗記が進んで、一般文と介護文の訳が悪くなる（12-22 の候補: 学習の前より、開発用の 3 セットとも意味の近さが悪化）
OPTIONAL = {'cpo': {'passes': 2, 'epochs': 2, 'lr': 6e-6, 'ratio': 1.0, 'warm': 0.1, 'wd': 0.01, 'drop': 0.05, 'neft': 0.0, 'clip': 1.0, 'beta': 1.5, 'nll': 1.0,
                    'usual': True, 'mined': False, 'rank': None, 'helped': None, 'hard': None, 'easy': 0.1, 'hold': 0.0, 'hold_rows': 2000, 'kept': False},
            'ann': {'epochs': 1, 'lr': 1.5e-5, 'ratio': 1.0, 'warm': 0.1, 'wd': 0.02, 'drop': 0.05, 'neft': 0.0, 'clip': 0.5, 'forgot': 1500}}
# 自分の訳を並べて作る対: 方向ごとに src 文を、1 文 n 通りずつ抽選で訳し、人の訳に近いものを正・遠いものを誤にする。by = 近さの測り方（both / chrf / mx）。
# 誤が「いまの訳」の対はすべて使い（合わせて most 組まで）、「遠い訳」の対はその far 倍まで足す。val_up = 検証損失の悪化の上限（adoption を見よ）。
# digits = 数字の対も方向ごとにこの組まで足す（written を見よ）。numbers = 訳させる文のうち、数字の入った文から選ぶ割合。
# temp: いまの本番で試すと（学習用の介護 48 文）、いまの訳より良い訳が見つかる文は 0.6 で 38%、1.0 で 23%（1.0 は崩れた訳が増える）
RANK = {'src': 3000, 'n': 8, 'temp': 0.6, 'top_p': 0.95, 'seed': 1, 'by': 'both', 'gap': 0.1, 'far': 1.0, 'most': 8000, 'val_up': 0.06, 'digits': 0, 'numbers': 0.0}
# helped = アプリの道で訳したものを手本にする対。材料（HINTED）の 1 行 = 原文 source・アプリが言い換えた文 read・ヒント glossary・人の訳 target（自作の文では空）。
# told: ヒントを付けた形（アプリがいつも渡す形）で n ＋ 1 通りに訳し、人の訳に近いものを正にする。plain: それを手本に、原文だけを見ても同じ訳が出るように教える（ヒントの言葉を覚えさせる）
# words = 言葉の授業: 材料の行に word（覚えさせたい言葉の訳）があれば src とは別に全部訳し、ヒントを付けるとその言葉が出て、付けないと出ない文だけを、この組まで手本にする
HELPED = {'src': 1000, 'n': 4, 'temp': 0.6, 'top_p': 0.95, 'seed': 1, 'by': 'both', 'gap': 0.1, 'most': 4000, 'told': True, 'plain': True, 'words': 6000}
PHASES = ('p1', 'p2', 'cpo', 'ann')
PAIRS = 16  # CPO の 1 歩で見る組の数（GPU の実効バッチと同じ）
HOLD_LANES = 4  # 「変えたくない文」を 1 歩に流す量（列の数）
VIEWS = (('train', 'bf16'), ('app', 'q4'))  # 採点のしかた: 判定と同じ形、スマホと同じ形（アプリの書き方 ＋ 4 ビットの重み）
# 総合点での重み。問題が少なくて点がぶれやすいセットは軽くする。care（val）は学習データに似た文が多いので、新しく書いた介護の文（care_new）を重くみる
WEIGHT = {'general': 0.25, 'app': 0.25, 'field': 0.15, 'care': 0.1, 'care_new': 0.25}
# 強化学習の対の「正しい訳」（answers）と文字 3 つ組がこの割合以上重なる問題は、採点に使わない。似た文を学んだ条件だけが得をするため
# （12-23 の n3: 現場の型の問題が +17.9 に見えたが、似た文のない 48 問では本番と同じだった）
NEAR = 0.3
# 数字落ち・禁止の反転（致命）が本番より 1 問多いごとに、総合点から引く点。判定は 1,841 問で本番と並ばないと通らないので、ほかが良くても候補にならない
FATAL = 0.1
# 日→ベの訳の、人のまちがい（own_subject.person）。日本語に無い人を足すのと、書いてある「私」を落とすのを、同じ重さ（FATAL）で引く。片方だけ引くと、もう片方に寄った候補が選ばれる
WHO = {'me': '足した私', 'other': '足したほかの人', 'lost': '落とした私'}
BASE = '元のモデル'  # 追加学習なし。本番とだけ比べると、一般文が元のモデルより悪くなっていくのに気づけないので、必ず測る
BELOW = 0.5  # 一般文の点（文字と意味の平均）が元のモデルよりこれだけ低ければ、記録に印を付ける


def digest(path: str) -> str:
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


ME = digest(os.path.abspath(__file__))


def log(*a):
    print(time.strftime('%H:%M:%S', time.gmtime(time.time() + 9 * 3600)), *a, flush=True)


# ---------------------------------------------------------------- 親: 部品の確認と run の順番

def pip(*pkgs) -> bool:
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *pkgs], capture_output=True, text=True)
    if r.returncode:
        log('pip に失敗', pkgs, (r.stderr or '')[-400:])
    return r.returncode == 0


def tpu_env() -> dict | None:
    """8 台の TPU（TPU_GPU=1 なら GPU）が見える環境変数を返す。最初から入っている JAX で見えなければ、合う部品を入れ直して試す。"""
    want = 'gpu' if os.environ.get('TPU_GPU') else 'tpu'
    code = 'import jax; d = jax.devices(); print("OK", d[0].platform, len(d), jax.__version__)'
    env = {k: v for k, v in os.environ.items() if k not in ('PJRT_DEVICE', 'JAX_PLATFORMS')}
    clean = {k: v for k, v in env.items() if k != 'TPU_LIBRARY_PATH'}
    tries = ((None, env), (None, clean), ('jax[tpu]==0.11.0', clean), ('jax[tpu]', clean))
    if want == 'gpu' or os.environ.get('COLAB_RELEASE_TAG'):  # Colab に最初から入っている JAX は古いことがあるので、試験したものと同じ版を先に入れる
        kind = 'cuda12' if want == 'gpu' else 'tpu'
        tries = ((f'jax[{kind}]==0.11.0', clean), (f'jax[{kind}]', clean), (None, env))
    for pkg, e in tries:
        if pkg and not pip('-U', pkg):
            continue
        try:
            r = subprocess.run([sys.executable, '-c', code], env=e, capture_output=True, text=True, timeout=240)
        except subprocess.TimeoutExpired:
            log(f'{want} の確認が時間切れ', pkg)
            continue
        log(f'{want} の確認', pkg or 'そのまま', (r.stdout.strip() or r.stderr.strip()[-500:]))
        if f'OK {want}' in r.stdout:
            return e
    return None


def read_plan(root: str = ROOT) -> dict:
    with open(os.path.join(root, 'tools', os.environ.get('TPU_PLAN', 'tpu_train.json')), encoding='utf-8') as f:
        return json.load(f)


def supervise() -> int:
    """run を順番に子で動かす。直したコードや足した計画は、動いている間でも GitHub から取り直して続ける。
    TPU が使えない・run が失敗したときは、直す時間として fix_min 分だけ枠を手放さずに待つ（並び直すと 1 日以上かかるため）。"""
    import lab_share
    import tpu_boot
    t0, fake = float(os.environ.setdefault('TPU_T0', str(time.time()))), bool(os.environ.get('TPU_FAKE'))
    limit = float(os.environ.get('TPU_LIMIT_H', '7.6')) * 3600
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    if not fake:
        for pkg in ('transformers==5.27.1', 'gguf', 'sacrebleu', 'sentencepiece', 'safetensors', 'numba', 'torch'):  # 1 つが失敗しても、ほかは入れる。torch は重みのファイルを読むだけ（入っていれば何もしない）
            pip(pkg)
    env = {**os.environ, 'JAX_PLATFORMS': 'cpu'} if fake else tpu_env()
    if env is None:
        log('TPU が使えません。直したコードが届くのを待ちます')
    path, state = os.path.join(OUT, 'state.json'), {'done': [], 'failed': {}}
    if os.path.exists(path):  # 途中でコードを入れ替えたとき
        with open(path, encoding='utf-8') as f:
            state = json.load(f)
    root, idle = ROOT, time.time()
    while time.time() - t0 < limit - 600:
        plan = read_plan(root)
        todo = [r for r in plan.get('runs', []) if r['id'] not in state['done'] and state['failed'].get(r['id']) != plan.get('n')] if env else []
        if todo and lab_share.share() and lab_share.needs(todo[0]):  # 前の run の、ほかの台の分がそろってから選ぶ
            lack = lab_share.wait_for(OUT, lab_share.needs(todo[0]), lab_share.tag(plan), 60 * float(plan.get('share_wait_min', 120)))
            if lack:
                log(f'⚠️ ほかの台の結果が届きません（計画の partial_ok が無ければ、次の run は選ばずに止まります）: {lack}')
        if todo:
            rid, began = todo[0]['id'], time.time()
            log(f'===== run {rid} を始めます')
            with open(os.path.join(OUT, f'log_{rid}.txt'), 'a', encoding='utf-8') as lf:
                p = subprocess.Popen([sys.executable, '-u', os.path.join(root, 'runner', 'tpu_train.py'), 'run', rid], env=env, cwd=root,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                stop = threading.Timer(min(3600 * float(plan.get('run_max_h', 2.5)), t0 + limit - time.time()), p.kill)  # 固まったら打ち切って次へ
                stop.start()
                for ln in p.stdout:
                    lf.write(ln)
                    if '\r' not in ln:
                        print(ln, end='', flush=True)
                rc = p.wait()
                stop.cancel()
            log(f'===== run {rid} 終了コード {rc}')
            if rc == 0:
                state['done'].append(rid)
                if lab_share.share():
                    try:
                        lab_share.publish(OUT, state['done'], lab_share.tag(plan))
                    except Exception as e:  # noqa: BLE001  渡せなくても学習は続ける（次の run のあとに全部まとめて渡し直す）
                        log(f'⚠️ ほかの台へ結果を渡せませんでした: {type(e).__name__}: {str(e)[:300]}')
                note_unfinished(root)
                bundle(state['done'])
            elif time.time() - began < 1800 and state.setdefault('again', {}).get(rid) != plan.get('n'):
                state['again'][rid] = plan.get('n')  # 早い失敗は、通信や TPU の後片付けの遅れかもしれないので 1 回だけやり直す
                log('1 回だけやり直します')
                time.sleep(0 if fake else 30)
            else:
                state['failed'][rid] = plan.get('n')
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(state, f)
            idle = time.time()
        else:
            stuck = env is None or any(r not in state['done'] for r in state['failed'])
            if fake or time.time() - idle > 60 * float(plan.get('fix_min', 180) if stuck else plan.get('idle_min', 20)):
                break
            time.sleep(120)
        if not fake and tpu_boot.fetch(TMP + '/cm'):  # 動いている間に足された計画と直されたコードを取る
            root = TMP + '/cm'
            code = os.path.join(root, 'runner', 'tpu_train.py')
            if digest(code) != ME:
                log('コードが新しくなったので、入れ替えて続けます')
                os.execve(sys.executable, [sys.executable, '-u', code], dict(os.environ))
    lack = note_unfinished(root)
    if lack:
        log('⚠️ 終わっていない組があります。点の順位で候補を選ばないでください:', json.dumps(lack, ensure_ascii=False))
    log('終わり', json.dumps(state))
    return 0 if state['done'] else 1


def unfinished(runs: list) -> dict:
    """{run の id: 自分の最後の段の点がまだ無い条件}。空なら全部終わっている。
    run は組ごと・段ごとに result.json を書くので、途中で切れても点の表は残る。その表の順位は、いちばん良い条件が抜けていたり、途中の段の重みだったりする。"""
    import lab_share
    out = {}
    for rid in runs:
        files = lab_share.results(os.path.join(OUT, rid))
        lack = [] if files else ['（点がありません）']
        for p in files:
            with open(p, encoding='utf-8') as f:
                x = json.load(f)
            for v in x['run']['variants']:
                todo = ('mix',) if v.get('mix') else [ph for ph in PHASES if merged(v)[ph] is not None]
                order = list(PHASES) + ['mix']
                if todo and not any(v['name'] in x['result'].get(ph, {}) for ph in order[order.index(todo[-1]):]):
                    lack.append(v['name'])
        if lab_share.share():
            lack += [f'台 {j} の分' for _, j in lab_share.missing(OUT, [rid])]
        if lack:
            out[rid] = lack
    return out


def note_unfinished(root: str = ROOT) -> dict:
    """計画の run のうち終わっていないものを unfinished.json に書く（受け取る側が、途中の順位を最後のものと取り違えないように）。"""
    lack = unfinished([r['id'] for r in read_plan(root).get('runs', [])])
    with open(os.path.join(OUT, 'unfinished.json'), 'w', encoding='utf-8') as f:
        json.dump(lack, f, ensure_ascii=False)
    return lack


def bundle(runs: list, top: int = 8) -> None:
    """受け取り用に、点の表と上位の重みを 1 つのファイルにまとめる（run が終わるたびに作り直す）。"""
    path = os.path.join(OUT, 'top.tar')
    with tarfile.open(path + '.part', 'w') as t:
        for p in (os.path.join(OUT, fn) for fn in ('own_rows.json', 'unfinished.json')):
            if os.path.exists(p):
                t.add(p, os.path.basename(p))
        for rid in runs:
            for p in sorted(glob.glob(os.path.join(OUT, rid, '*.json'))):
                t.add(p, os.path.relpath(p, OUT))
        for _, rid, v in ranking(runs)[:top]:
            t.add(os.path.join(OUT, rid, v['name']), f"{rid}/{v['name']}")
    os.replace(path + '.part', path)


def partial(rid: str) -> None:
    """動いている途中の run も入れて、受け取り用のファイルを作り直す（終わった条件だけが入る）。"""
    path, done = os.path.join(OUT, 'state.json'), []
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            done = json.load(f)['done']
    note_unfinished()
    bundle([r for r in done if r != rid] + [rid])


# ---------------------------------------------------------------- 子: 材料の用意

def download(url: str, dst: str) -> str:
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        for i in range(8):  # 配り元の「1 度に取りすぎ」（429）は数分で直る
            try:
                urllib.request.urlretrieve(url, dst + '.part')
                os.replace(dst + '.part', dst)
                return dst
            except Exception as e:  # noqa: BLE001
                log(f'ダウンロードをやり直します {os.path.basename(dst)}: {type(e).__name__}: {str(e)[:100]}')
                time.sleep(min(60, 10 * (i + 1)))
        raise OSError(f'受け取れません: {url}')  # 用意が済んだことにしない（prepare の印）。次のやり直しで、残りだけを取りに行く
    return dst


def clean_rules(cfg: dict, big: int = 0) -> dict:
    """学び直し用のデータの決まり（README「学習データの書き方」）: 人の一般文を混ぜ、字幕ふう・機械翻訳の対訳を使わない。
    big = 人の訳を（ほぼ）全部使うときの、方向ごとの行数。0 ならふつうの量。"""
    prep = cfg['data_prep']
    if big:
        prep['human_general'].update(max_share=0.85, files=prep['human_general']['files'] + [ALT_BACK])
        prep['target_per_direction'] = {d: big for d in prep['target_per_direction']}
    prep['human_general']['enabled'] = True
    prep['opus_filter']['clean_style'] = True
    prep['opus_sources']['ja-ne'] = [s for s in prep['opus_sources']['ja-ne'] if s['name'].startswith('TED')]
    return cfg


def write_rules(big: int) -> dict:
    with open(os.path.join(ROOT, 'pipeline', 'reboot_v2_rules.json'), encoding='utf-8') as f:
        cfg = clean_rules(json.load(f), big)
    with open(os.path.join(WORK, 'reboot_v2_rules.json'), 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False)
    return cfg


def renew() -> None:
    """動いている間に保管場所へ足した材料を使えるように、取り直す（Colab だけ。Kaggle の TPU では、始めに渡された版しか読めない）。"""
    import store
    fresh = os.path.join(TMP, 'fresh')
    store.pull(fresh)
    os.environ['TPU_PACK'] = os.path.join(store._side(fresh), store.PACK)
    for p in (WORK, BUILD, BIG, os.path.join(TMP, 'own.json'), *glob.glob(os.path.join(TMP, 'ref_*.json'))):  # 開発用の問題も変わりうるので、物差しも測り直す
        shutil.rmtree(p) if os.path.isdir(p) else os.path.exists(p) and os.remove(p)


def expect_store(work: str) -> None:
    """保管場所の版が、名前を除いた材料を入れたあとのものかを確かめる（2026-12-28）。違えば学習せずに止まる。
    一覧 = tools/tpu_store_expect.json（ファイル名 → sha256）。無ければ何もしない。"""
    p = os.path.join(ROOT, 'tools', 'tpu_store_expect.json')
    if not os.path.exists(p):
        return
    with open(p, encoding='utf-8') as f:
        want = json.load(f)
    bad = [n for n, h in want.items() if sha256(os.path.join(work, n)) != h]
    if bad:
        raise SystemExit(f'保管場所の版が古い（名前を除く前の材料）: {len(bad)} ファイルが合いません。学習しません: {bad[:5]}')
    log(f'保管場所の版を確かめました: {len(want)} ファイル一致')


DROP_FIELDS = ('source', 'target', 'chosen', 'rejected', 'src', 'tgt', 'prompt', 'read')


def drop_rows(work: str, listing: str) -> None:
    """持ち主が学習から外すと決めた行を、材料のファイルから除く（2026-12-27）。listing = 外す文の SHA-256（norm した文）。
    測るための問題（own_subject.MEASURE）と訳の控え（*_cache.json）は変えない。"""
    import gzip
    import own_subject
    with open(listing, encoding='utf-8') as f:
        bad = {x.strip() for x in f if x.strip()}
    gone = 0
    for p in sorted(glob.glob(os.path.join(work, '**', '*.jsonl'), recursive=True) + glob.glob(os.path.join(work, '**', '*.jsonl.gz'), recursive=True)):
        if os.path.basename(p).startswith(own_subject.MEASURE):
            continue
        op = gzip.open if p.endswith('.gz') else open
        with op(p, 'rt', encoding='utf-8') as f:
            lines = [x for x in f if x.strip()]
        keep = []
        for x in lines:
            r = json.loads(x)
            if isinstance(r, dict) and any(isinstance(r.get(k), str) and sha(r[k]) in bad for k in DROP_FIELDS):
                continue
            keep.append(x if x.endswith('\n') else x + '\n')
        if len(keep) != len(lines):
            gone += len(lines) - len(keep)
            with op(p, 'wt', encoding='utf-8') as f:
                f.writelines(keep)
    log(f'外すと決めた行を除きました: {gone} 行')
    assert gone > 0, '外す行が見つかりません（一覧か材料の版がちがう）'


def public_pairs(cfg: dict) -> None:
    """一般文の公開の対訳（TED・ALT）を先に受け取る。受け取れなければ止める（材料作りの中では、受け取れない対訳は知らせるだけで飛ばすので、一般文の無いまま学習してしまう）。"""
    import zipfile
    for s in (s for v in cfg['data_prep']['opus_sources'].values() for s in v if 'ALT' in s['name'] or 'TED2020' in s['name']):  # 書き方の決まり clean_style が使う対訳
        p = os.path.join(TMP, 'opus_cache', s['name'] + '.zip')
        if os.path.exists(p) and not zipfile.is_zipfile(p):
            os.remove(p)
        if not zipfile.is_zipfile(download(s['url'], p)):
            raise OSError(f"対訳のファイルが壊れています: {s['name']}")


def prepare() -> None:
    """保管場所の材料とモデルをそろえ、学習データを作る（1 回だけ。2 つ目の run からは使い回す）。計画の pull の数を変えると、保管場所から取り直して作り直す。"""
    mark, turn = os.path.join(TMP, 'prepared'), str(read_plan().get('pull', 0))
    if os.path.exists(mark):
        with open(mark, encoding='utf-8') as f:
            if (f.read() or '0') == turn:
                return
        renew()
    t0 = time.time()
    if not os.path.isdir(WORK):
        packs = [os.environ['TPU_PACK']] if os.environ.get('TPU_PACK') else glob.glob('/kaggle/input/**/store.pack', recursive=True)
        assert packs, '保管場所の store.pack が見つかりません'
        os.makedirs(WORK + '.new', exist_ok=True)
        with tarfile.open(packs[0]) as t:
            for m in t:
                if m.isfile() and not re.search(r'\.gguf$|^build/|backup|_cache', m.name):
                    t.extract(m, WORK + '.new', filter='data')
        expect_store(WORK + '.new')
        if read_plan().get('drop_rows'):
            drop_rows(WORK + '.new', os.path.join(ROOT, 'tools', read_plan()['drop_rows']))
        if read_plan().get('subject_fix'):  # 外す行を除いたあとに。先に直すと、外すと決めた文が「私は」付きの別の文になって残る
            import own_subject
            own_subject.apply(WORK + '.new', read_plan()['subject_fix'])
        os.replace(WORK + '.new', WORK)
    base = f'https://huggingface.co/{MODEL}/resolve/{REV}/'
    for fn in ('config.json', 'generation_config.json', 'modeling_plamo.py', 'special_tokens_map.json', 'tokenization_plamo.py', 'tokenizer.jsonl',
               'tokenizer_config.json', 'model.safetensors'):
        download(base + fn, os.path.join(HF, fn))
    download(f'https://huggingface.co/{MODEL}-GGUF/resolve/{GGUF_REV}/plamo-3-translate-0.8b-Q4_K_M.gguf', os.path.join(HF, 'q4km.gguf'))
    log(f'材料とモデルをそろえました {time.time() - t0:.0f} 秒')
    import own_rows
    import reboot_v2_pipeline as P
    with open(os.path.join(WORK, 'pivot_human_alt_ja_vi.jsonl'), encoding='utf-8') as f, open(os.path.join(WORK, ALT_BACK), 'w', encoding='utf-8') as g:
        for r in map(json.loads, filter(str.strip, f)):  # 人の訳なので、逆向きにも使える
            g.write(json.dumps({**r, 'src_lang': r['tgt_lang'], 'tgt_lang': r['src_lang'], 'source': r['target'], 'target': r['source']}, ensure_ascii=False) + '\n')
    own = {}
    for big in (read_plan().get('big_rows', 12000), 0):  # 決まりのファイルは、ふつうの量のものを最後に残す
        cfg, out = write_rules(big), BIG if big else BUILD
        name = f'方向ごとに {big} 行' if big else 'ふつうの量'
        if all(os.path.exists(os.path.join(out, fn)) for fn in (cfg['pipeline']['val_jsonl_name'], own_rows.NAME)):
            own[name] = own_rows.check(out, read_plan(), f'（{name}）')  # 前に止まったあとの作り直しでも、必ず確かめる
            continue
        public_pairs(cfg)
        os.makedirs(out, exist_ok=True)
        if not os.path.exists(os.path.join(out, 'opus_cache')):
            os.symlink(os.path.join(TMP, 'opus_cache'), os.path.join(out, 'opus_cache'))
        P.prepare_reboot_v1_data(WORK, os.path.join(TMP, 'x'), out)
        made = own_rows.count(WORK, cfg, out)
        subprocess.run([sys.executable, os.path.join(ROOT, 'runner', 'similar.py'), WORK, out], check=True)
        own_rows.save(WORK, cfg, out, made)
        own[name] = own_rows.check(out, read_plan(), f'（{name}）')
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, own_rows.NAME), 'w', encoding='utf-8') as f:  # 候補を渡すときの「残った行の数・教えた型の一覧」
        json.dump(own, f, ensure_ascii=False, indent=1)
    with open(mark, 'w', encoding='utf-8') as f:
        f.write(turn)
    log(f'学習データを作りました {time.time() - t0:.0f} 秒')


def read_jsonl(p: str) -> list:
    with open(p, encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]


# ---------------------------------------------------------------- 子: 文を語の番号の列にする

def is_general(r: dict) -> bool:
    return str(r.get('domain') or '').startswith('opus')


def spoken(ne: str, end: bool) -> str:
    """音声認識が書く形のネパール語: 句読点なし。end = アプリが文の終わりにだけ「।」を足した形。数の中の点とコンマは残す。"""
    t = re.sub(r'(?<!\d)[.,:]|[.,:](?!\d)|[।॥;!?…"“”‘’()]', ' ', ne)
    return ' '.join(t.split()) + ('।' if end else '')


class Encoder:
    """学習の行 → (語の番号, プロンプトの長さ)。形は train（判定の形）・app（アプリの形）。同じ文字列は 1 度だけ変換する。"""

    def __init__(self, P, tok, rows: list):
        self.P, self.tok, self.memo = P, tok, {}
        self.bank = None
        pool = {}
        for r in rows:
            if 'vi' not in (r['src_lang'], r['tgt_lang']) and len(r['source']) <= 40 and len(r['target']) <= 80:
                pool.setdefault((r['src_lang'], r['tgt_lang']), []).append((r['source'], r['target']))
        self.pool = pool

    def ids(self, text: str, special: bool) -> list:
        k = (text, special)
        if k not in self.memo:
            self.memo[k] = self.tok(text, add_special_tokens=special).input_ids
        return self.memo[k]

    def prefix(self, r: dict, form: str, drop: bool, turns=()) -> str:
        self.P._PROMPT['form'] = form
        p = self.P._build_pfml3_prefix({**r, 'history': list(turns)}, drop_glossary=drop)
        if form == 'app' and r['tgt_lang'] == 'ja' and not self.P._polite_ja(r['target']):  # アプリは日本語への訳に必ずこの印を付けるので、ていねいでない訳には付けない
            p = p.replace('<|plamo:key|>form<|plamo:val|>polite<|plamo:msg|>', '<|plamo:msg|>')
        return p

    def row(self, r: dict, form: str, parity: int | None, turns=()) -> tuple | None:
        # 用語あり・なしの両方で学ぶ（パイプラインと同じ分け方。parity が None なら用語を落とさない = 検証用）
        drop = parity is not None and int(hashlib.md5(r['source'].encode('utf-8')).hexdigest()[:8], 16) % 2 == parity % 2
        t = self.ids(r['target'] + '<|plamo:tag|>', False)
        for tr in (turns, ()) if turns else ((),):
            p = self.ids(self.prefix(r, form, drop, tr), True)
            if len(p) + len(t) <= LENGTH:
                return p + t, len(p)
        return None  # 長すぎる行は途中で切らずに外す

    def epoch(self, rows: list, form: str, parity: int, ep: int, ctx: float, seed: int, bare: float = 0.0) -> list:
        """1 周ぶん。mix は行ごとに 2 つの形を半々にし、次の周で入れ替える。ctx = 日ネの行のうち、前の会話や似た例文を付ける割合（アプリの形だけ）。
        くだけた日本語の訳（介護・会話の行）は、ていねいの印が無いと分かるアプリの形だけで見せる（判定の形に混ぜると、介護の訳まで「〜だよ」に寄る）。"""
        rng, out, ear = random.Random(seed * 1000 + ep), [], random.Random(seed * 1000 + ep + 500)
        for r in rows:
            if bare and r['src_lang'] == 'ne' and ear.random() < bare:
                r = {**r, 'source': spoken(r['source'], ear.random() < 0.5) or r['source']}
            f = form
            if form == 'mix':
                f = 'app' if (int(hashlib.md5(('f' + r['source']).encode('utf-8')).hexdigest()[:8], 16) + ep) % 2 else 'train'
            if f == 'train' and r['tgt_lang'] == 'ja' and not is_general(r) and self.P._casual_ja(r['target']):
                if form == 'train':
                    continue
                f = 'app'
            turns = ()
            if ctx and f == 'app' and 'vi' not in (r['src_lang'], r['tgt_lang']) and rng.random() < ctx:
                turns = self.context(r, rng)
            e = self.row(r, f, parity + ep, turns)
            if e:
                out.append(e)
        return out

    def context(self, r: dict, rng) -> list:
        """前の会話 0〜2 組 ＋（日→ネなら）いちばん似た例文 1 件。並びはアプリと同じで、例文が後ろ。"""
        ps = self.pool.get((r['src_lang'], r['tgt_lang'])) or []
        hist = [x for x in rng.sample(ps, min(len(ps), rng.randint(0, 2))) if x[0] != r['source']]
        ex = []
        if r['src_lang'] == 'ja' and ps:
            if self.bank is None:
                self.bank = Bank(self.pool[('ja', 'ne')])
            ex = self.bank.best(r['source'])
        return hist + ex


class Bank:
    """アプリの ExampleBank と同じ選び方: 文字 2 つ組の Dice 係数が 0.3 以上で、いちばん似た例文（同じ文は除く）。"""

    def __init__(self, pairs: list):
        self.pairs, self.idx = [], collections.defaultdict(list)
        for s, t in dict(pairs).items():
            k = self.key(s)
            if len(k) >= 8:
                g = {k[i:i + 2] for i in range(len(k) - 1)}
                for x in g:
                    self.idx[x].append(len(self.pairs))
                self.pairs.append((k, g, s, t))
        self.cap = len(self.pairs) / 4 + 50

    @staticmethod
    def key(s: str) -> str:
        import unicodedata
        return ''.join(c for c in unicodedata.normalize('NFKC', s).lower() if unicodedata.category(c)[0] not in 'PZSC')

    def best(self, src: str, lo: float = 0.3) -> list:
        k = self.key(src)
        if len(k) < 8:
            return []
        g, hit = {k[i:i + 2] for i in range(len(k) - 1)}, collections.Counter()
        for x in g:
            if len(self.idx.get(x, ())) <= self.cap:
                hit.update(self.idx.get(x, ()))
        best = max(((2 * len(g & self.pairs[i][1]) / (len(g) + len(self.pairs[i][1])), -i) for i, _ in hit.most_common(40) if self.pairs[i][0] != k), default=(0, 0))
        return [self.pairs[-best[1]][2:4]] if best[0] >= lo else []


# ---------------------------------------------------------------- 子: 8 台を 1 歩ずつそろえて動かす

class Chips:
    """先頭の軸が「台」の配列どうしを、1 台ずつ別々に計算する。1 台に 1 つの条件を割り当てる。"""

    def __init__(self):
        import jax
        import jax.numpy as jnp
        import jax_plamo as M
        self.jax, self.jnp, self.M = jax, jnp, M
        if os.environ.get('TPU_TINY'):  # 試験用の小さなモデル
            M.configure(**json.loads(os.environ['TPU_TINY']))
        jax.config.update('jax_compilation_cache_dir', os.path.join(TMP, 'xla'))  # 次の run ではコンパイルを使い回す
        self.devs = jax.devices()
        self.n = len(self.devs)
        self.sh = jax.sharding.NamedSharding(jax.sharding.Mesh(self.devs, ('d',)), jax.sharding.PartitionSpec('d'))
        self.ropes = self.put([M.rope_tables(max(LENGTH, BUCKETS[-1] + 256))] * self.n)
        self.fns = {}

    def put(self, trees: list):
        jax = self.jax
        import numpy as np

        def one(*xs):
            parts = [jax.device_put(np.asarray(x)[None], d) for x, d in zip(xs, self.devs)]
            return jax.make_array_from_single_device_arrays((self.n, *parts[0].shape[1:]), self.sh, parts)
        return jax.tree.map(one, *trees)

    def each(self, name: str, f):
        if name not in self.fns:
            jax = self.jax

            def g(*a):
                return jax.tree.map(lambda x: x[None], f(*jax.tree.map(lambda x: x[0], a)))
            s = jax.sharding.PartitionSpec('d')
            self.fns[name] = jax.jit(jax.shard_map(g, mesh=self.sh.mesh, in_specs=s, out_specs=s, check_vma=False))
        return self.fns[name]

    # ---- 学習の 1 歩（kind: sft = 訳の損失、cpo = 正しい訳と誤った訳の対、cpo_hold = 対 ＋ 変えたくない文）
    def step(self, kind, base, lora, opt, b, hp, s):
        jax, jnp, M = self.jax, self.jnp, self.M
        name, args = 'step_' + kind, (base, lora, opt, self.ropes, b, hp, s)
        if name in self.fns:
            return self.fns[name](*args)

        def f(remat, base, lora, opt, ropes, b, hp, s):
            key = jax.random.fold_in(jax.random.key(hp['seed'], impl='rbg'), s)

            def loss(l):
                nll = M.pack_nll(base, l, hp['scale'], ropes, {k: x for k, x in b.items() if k[:2] != 'a_'}, key, hp['drop'], hp['neft'], remat, chunk=128)
                if kind == 'cpo':
                    return M.cpo_loss(nll, b, PAIRS, hp['beta'], hp['nll'])[0]
                if kind == 'cpo_hold':
                    a = {k[2:]: x for k, x in b.items() if k[:2] == 'a_'}
                    kl = M.pack_kl(base, l, hp['ref'], hp['scale'], ropes, a, remat)
                    return M.cpo_loss(nll, b, PAIRS, hp['beta'], hp['nll'])[0] + hp['hold'] * (kl * a['w']).sum() / jnp.maximum(a['w'].sum(), 1.0)
                return (nll * b['w']).sum() / jnp.maximum(b['w'].sum(), 1.0)
            v, g = jax.value_and_grad(loss)(lora)
            r = M.lr_at(s, hp['total'], hp['warm'])
            lora, opt, gn = M.adamw(lora, g, opt, hp['lr'] * r, hp['lr'] * hp['ratio'] * r, hp['wd'], hp['clip'], on=(s < hp['total']).astype(jnp.float32))
            return lora, opt, v
        # 途中の値を残すほど速い。空いているメモリに収まる作りのうち、いちばん速いものを使う（全部残すと 16GB を超えるので、16GB の台では試さない）
        st = [d.memory_stats() or {} for d in self.devs]
        free = min(m.get('bytes_limit', 1 << 60) - m.get('bytes_in_use', 0) for m in st)
        for remat in ('', 'dots', 'full') if free > 20 * 2**30 else ('dots', 'full'):
            t = time.time()
            try:
                fn = self.each(name + remat, functools.partial(f, remat)).lower(*args).compile()
            except Exception as e:  # noqa: BLE001  TPU は、メモリに収まらない計算をコンパイルの時点で断る
                if remat == 'full' or 'RESOURCE_EXHAUSTED' not in str(e):
                    raise
                log(f'[{kind}] 作り方 {remat or "none"}: メモリに収まらない')
                continue
            need = getattr(fn.memory_analysis(), 'temp_size_in_bytes', None) or 1 << 60  # 分からないときは、いちばん控えめな作りにする
            log(f"[{kind}] 作り方 {remat or 'none'}: 作業用 {min(need / 2**30, 999):.1f} GB・空き {min(free / 2**30, 999):.1f} GB・コンパイル {time.time() - t:.0f} 秒")
            if need < 0.9 * free or remat == 'full':
                self.fns[name] = fn
                return fn(*args)

    def feed(self, batches: list, i: int):
        """i 番目の束を各台へ。束が尽きた台には空の束を渡す。"""
        import numpy as np
        one = next(b for b in batches if b)[0]
        zero = {k: np.zeros_like(v) for k, v in one.items() if k != 'rows'}
        return self.put([{k: v for k, v in b[i].items() if k != 'rows'} if i < len(b) else zero for b in batches])

    def over(self, name: str, f, base, lora, scale, batches: list) -> list:
        """f(損失 [列, 長さ], 束) を全部の束で計算し、束の順に numpy で返す（学習はしない）。"""
        import numpy as np
        M = self.M

        def g(base, lora, scale, ropes, b):
            return f(M.pack_nll(base, lora, scale, ropes, b, chunk=128), b)
        outs = [self.each(name, g)(base, lora, scale, self.ropes, self.feed(batches, i)) for i in range(max(map(len, batches)))]
        return [self.jax.tree.map(np.asarray, o) for o in outs]

    def val(self, base, lora, scale, batches: list) -> list:
        """検証用の束の損失（1 語あたり）を台ごとに。batches[台] = 束のリスト。"""
        import numpy as np
        o = self.over('val', lambda nll, b: ((nll * b['w']).sum(), b['w'].sum()), base, lora, scale, batches)
        return [float(x) for x in np.sum([a for a, _ in o], 0) / np.maximum(np.sum([w for _, w in o], 0), 1)]

    def gaps(self, base, lora, scale, batches: list) -> list:
        """組ごとの差（正しい訳 − 誤った訳 の平均対数確率。プラス = 正しい訳のほうを高く見ている）を台ごとに。並びは、束にしたときの組の順。"""
        import numpy as np
        o = self.over('gaps', lambda nll, b: self.M.row_logp(nll, b, 2 * PAIRS)[0], base, lora, scale, batches) if any(batches) else []
        out = [np.zeros(sum(len(b['rows']) for b in bs) // 2) for bs in batches]
        for d, bs in enumerate(batches):
            for i, b in enumerate(bs):
                k, lp = np.array(b['rows'][0::2], int) // 2, o[i][d][:len(b['rows'])]
                out[d][k] = lp[0::2] - lp[1::2]
        return out

    def row_loss(self, base, lora, scale, encs: list) -> list:
        """行ごとの損失（1 語あたり）。encs[台] = 行の一覧。戻り値[台] = 損失の一覧。"""
        import numpy as np
        batches = [self.M.pack(e, LENGTH, LANES, None) for e in encs]
        most = 256
        o = self.over('rows', lambda nll, b: self.M.row_logp(nll, b, most)[0], base, lora, scale, batches)
        out = [np.zeros(len(e)) for e in encs]
        for d, bs in enumerate(batches):
            for i, b in enumerate(bs):
                assert len(b['rows']) <= most
                out[d][b['rows']] = -o[i][d][:len(b['rows'])]
        return out

    def translate(self, base, lora, scale, prompts: list, stops: list, max_new: int = 256, bs: int = 64, draw: tuple | None = None) -> list:
        """prompts[台] = 語の番号の列のリスト。戻り値[台] = 訳の語の番号のリスト。長さの近いものどうしでまとめる。
        draw = (温度, top_p, 種) なら、確率に従って抽選で訳す（同じ文でも行ごとに違う訳になる）。None なら貪欲。"""
        import numpy as np
        jnp, M = self.jnp, self.M
        order = [sorted(range(len(p)), key=lambda i: len(p[i])) for p in prompts]
        out = [[None] * len(p) for p in prompts]
        st = np.asarray(sorted(stops), np.int32)
        jobs = []
        k, most = 0, max(map(len, prompts))
        while k < most:
            part = [o[k:k + bs] for o in order]
            fit = lambda: next(b for b in BUCKETS if b >= max((len(prompts[d][i]) for d in range(self.n) for i in part[d]), default=1))
            if fit() > 256 and bs > 32:  # 長い入力はメモリを使うので、1 度に訳す数を半分にする（以降はずっと長い）
                bs //= 2
                part = [o[k:k + bs] for o in order]
            P_ = fit()
            k += bs
            x = [M.left_pad([prompts[d][i] for i in part[d]] + [[int(st[0])]] * (bs - len(part[d])), P_) for d in range(self.n)]
            temp, top_p, seed = draw or (0.0, 1.0, 0)
            fn = self.each(f'gen{P_}_{max_new}_{bs}_{temp}_{top_p}', lambda base, lora, scale, ropes, ids, n, r: M.generate(
                base, lora, scale, ropes, ids, n, jnp.asarray(st), max_new, self.jax.random.key(r, impl='rbg') if draw else None, temp, top_p))
            rs = self.put([np.uint32(seed * 1000003 + k * self.n + d) for d in range(self.n)])
            jobs.append((part, fn(base, lora, scale, self.ropes, self.put([a for a, _ in x]), self.put([b for _, b in x]), rs)))
            if len(jobs) > 2:  # 先の束を待たせすぎない
                self._take(jobs.pop(0), out)
        for j in jobs:
            self._take(j, out)
        return out

    @staticmethod
    def _take(job, out):
        import numpy as np
        part, res = job
        res = np.asarray(res)
        for d, ix in enumerate(part):
            for row, i in enumerate(ix):
                out[d][i] = [int(t) for t in res[d][row] if t >= 0]


def text_of(tok, ids: list) -> str:
    return re.split(r'<\|plamo:|\n', tok.decode(ids, skip_special_tokens=True).strip())[0].strip()  # パイプラインと同じ切り方


def merged(v: dict) -> dict:
    out = {**DEFAULT, **v}
    for p in PHASES:
        if v.get(p) is not None:
            out[p] = {**(DEFAULT[p] or OPTIONAL[p]), **v[p]}
    return out


def untrained(x: dict, v: dict) -> str:
    """result.json の中身 x で、条件 v の学習が全部捨てられて始めの重みのままなら、その理由。1 段でも学んでいれば ''。"""
    did = [x['result'].get(ph, {}).get(v['name'], {}).get('undone', '') for ph in PHASES if merged(v)[ph] is not None] if not v.get('mix') else []
    return ' / '.join(did) if did and all(did) else ''


def ranking(runs: list, by: str = 'score', skip=()) -> list:
    """終わった run の条件を点の高い順に。[(点, run の id, 条件の中身), ...]。by = plain なら、致命の数を引く前の点で並べる。skip = 並べない (run の id, 条件の名前)。
    学習が全部捨てられた条件は、始めの重みも runs にあれば並べない（同じ重みを何度も混ぜないように）。"""
    import lab_share
    cands = []
    for rid in runs:
        for p in lab_share.results(os.path.join(OUT, rid)):  # 何台かで分けて回したときは、ほかの台の点も（runner/lab_share.py）
            with open(p, encoding='utf-8') as f:
                x = json.load(f)
            for v in x['run']['variants']:
                if untrained(x, v) and v.get('scale', 1.0) == 1.0 and str(v.get('init')).split('/')[0] in runs:
                    continue
                last = [r[v['name']] for r in x['result'].values() if v['name'] in r][-1:]  # その条件の、いちばん後の段の点
                cands += [(r.get(by, r['score']), rid, v) for r in last if (rid, v['name']) not in skip]
    return sorted(cands, key=lambda c: -c[0])


def ready(run: dict) -> set:
    """選ぶ元の run（from_best・from）が、全部の組を最後の段まで終えていなければ止める。計画の run に "partial_ok": true があれば、知らせて続け、
    選んではいけない途中の条件 (run の id, 条件の名前) を返す。"""
    import lab_share
    lack = unfinished(lab_share.needs(run))
    if not lack:
        return set()
    what = ' / '.join(f"{r}: {', '.join(v)}" for r, v in lack.items())
    if not run.get('partial_ok'):
        raise SystemExit(f'⛔ まだ終わっていない組があるので、run {run["id"]} の始まりの重みを選びません: {what}\n   終わった組だけから選んでよいと決めたら、計画のこの run に "partial_ok": true を書く')
    log(f'⚠️ 終わった組だけから選びます（partial_ok）: {what}')
    return {(r, n) for r, v in lack.items() for n in v}


def resolve(run: dict) -> dict:
    """from_best = 前の run でいちばん良かった条件の設定に、この run の条件を上書きする。init が @best なら、その重みから始める。
    条件に from があれば、その条件だけ from の run から選ぶ（例: 一から学んだものと、本番から続けたものの両方を育てる）。
    選ぶ重みが無ければ止める（黙って本番から始めない。本番は名前の入った材料を学んでいるので、候補にできない）。"""
    if not run.get('from_best'):
        return run
    skip = ready(run)
    top = ranking(run['from_best'], run.get('by', 'score'), skip)
    rid, best = top[0][1:] if top else (None, {})
    if top:
        log('ここまでの上位:', ' / '.join(f"{r}/{v['name']} {x:+.2f}" for x, r, v in top[:5]))
    if run.get('mixes'):  # 割合の表 → 条件。名前は割合そのもの。a = いちばん良い条件、b = 2 番目 …、run の id = その run でいちばん良い条件、p = 本番
        where = {'p': 'adapter_production_current', **{r: f"{r}/{v['name']}" for _, r, v in reversed(top)}, **{k: f"{r}/{v['name']}" for k, (_, r, v) in zip('abcdef', top)}}
        vs = [{**best, 'name': '+'.join(f'{k}{w:g}' for k, w in m.items()), 'mix': [[where[k], w] for k, w in m.items()]} for m in run['mixes'] if all(k in where for k in m)]
        return {**run, 'variants': vs, 'best': [rid, best.get('name')]}
    out, first = [], [rid, best.get('name')]
    for v in run['variants']:
        t = ranking(v['from'], skip=skip) if v.get('from') else top
        rid, best = t[0][1:] if t else (None, {})
        best = {k: x for k, x in best.items() if k != 'mix'}
        x = {**best, **v, **{p: ({**(best.get(p) or {}), **v[p]} if v.get(p) is not None else None) for p in PHASES if p in v}}
        for k in ('rank', 'helped'):
            if (v.get('cpo') or {}).get(k) is not None:
                x['cpo'][k] = {**((best.get('cpo') or {}).get(k) or {}), **v['cpo'][k]}
        if x.get('init') == '@best':
            if not rid:
                raise SystemExit(f"⛔ run {run['id']} の {v['name']} が始める重みがありません（{v.get('from') or run['from_best']} に点が無い）")
            x.update(init=f"{rid}/{best['name']}", scale=v.get('scale', 1.0))
        out.append(x)
    return {**run, 'variants': out, 'best': first}


def average(snaps: list, d: int, top: int = 3):
    """台 d の途中の重みのうち、検証損失が小さい top 個の平均（損失の逆数で重みづけ。パイプラインと同じ）。"""
    best = sorted(snaps, key=lambda s: s['val'][d])[:top]
    w = [1 / max(1e-4, s['val'][d]) for s in best]
    pick = lambda s: {m: tuple(x[d] for x in ab) for m, ab in s['lora'].items()}
    trees = [pick(s) for s in best]
    avg = {m: tuple(sum(t[m][j] * (x / sum(w)) for t, x in zip(trees, w)) for j in (0, 1)) for m in trees[0]}
    return trees[0], avg, best[0]['val'][d]


class Session:
    who, no_me = (), False  # 計画に無ければ、人のまちがいを数えず、「私」のある手本も外さない

    def __init__(self, run: dict):
        import numpy as np
        import reboot_v2_pipeline as P
        import lora_strength as LS
        from transformers import AutoTokenizer
        self.np, self.P, self.LS, self.run = np, P, LS, run
        self.dir = os.path.join(OUT, run['id'])
        os.makedirs(self.dir, exist_ok=True)
        self.cfg = P._load_rules_cfg(WORK)
        self.pipe = self.cfg['pipeline']
        self.tok = AutoTokenizer.from_pretrained(HF, trust_remote_code=True)
        self.stops = sorted({self.tok.eos_token_id, self.tok.convert_tokens_to_ids('<|plamo:tag|>')} - {None})
        self.rows = {k: read_jsonl(os.path.join(BUILD, self.pipe[f])) for k, f in (('p1', 'train_phase1_jsonl'), ('p2', 'train_phase2_jsonl'), ('val', 'val_jsonl_name'))}
        big = os.path.join(BIG, self.pipe['train_phase1_jsonl'])
        self.rows['big'] = read_jsonl(big) if os.path.exists(big) else self.rows['p1']
        if run.get('rows_max'):  # 手元の試験では行を減らす
            self.rows = {k: v[::max(1, len(v) // run['rows_max'])] for k, v in self.rows.items()}
        self.enc = Encoder(P, self.tok, self.rows['p1'])
        self.dev = LS.dev_items(P, WORK, BUILD, self.pipe, {**LS.DEFAULTS, **((self.cfg['training']).get('lora_strength') or {}), 'general_per_dir': 300})
        field = LS.field_held(P._load_cpo_pairs(WORK, self.pipe)[0])
        self.held = {(x['sl'], x['tl'], x['src']) for x in field}
        self.dev += field
        seen = {norm(x[k]) for x in self.dev for k in ('src', 'ref')}  # 開発用の問題と同じ文は学ばせない（ふつうの量のほうは、問題を選ぶときに除いてある）
        self.rows['big'] = [r for r in self.rows['big'] if not {norm(r['source']), norm(r['target'])} & seen]
        if run.get('dev_max'):  # 手元の試験では問題を減らす
            self.dev = self.dev[::max(1, len(self.dev) // run['dev_max'])]
        self.clean = unlike(self.dev, self.answers())
        self.no_me = bool(read_plan().get('subject_fix'))  # 材料と同じく、モデル自身の訳で足された「私」も手本にしない（own_subject.py）
        self.who = who_items(self.dev)
        self.max_new = int(run.get('max_new', 256))
        self.gen_bs = int(run.get('gen_bs', 64))  # 学習用の文を訳すとき 1 台で 1 度に訳す数。GPU 1 台で広げると速い（抽選の訳は束ごとの種で決まるので、64 のときと同じ訳にはならない）
        self.c = Chips()
        self.M = self.c.M
        self.all, self.made = [merged(v) for v in run['variants']], {}
        self.use(self.all[:self.c.n])
        jnp = self.c.jnp
        self.host = {'bf16': self.M.load_base(os.path.join(HF, 'model.safetensors'), jnp.bfloat16)}
        if any(v['base'] == 'q4' for v in self.all) or any(b == 'q4' for _, b in VIEWS):
            self.host['q4'] = self.M.load_base_gguf(os.path.join(HF, 'q4km.gguf'), jnp.bfloat16)
        self.base = {k: self.c.put([b] * self.c.n) for k, b in self.host.items()}
        log(f'{self.c.n} 台 | 開発用の問題', dict(collections.Counter(x['set'] for x in self.dev)), '| 採点に使う', dict(collections.Counter(self.dev[i]['set'] for i in self.clean)), f'| 人のまちがいを数える {len(self.who)} |', '学習', {k: len(v) for k, v in self.rows.items()})

    def use(self, vs: list) -> None:
        """いま動かす条件。台が余るときは 1 つ目と同じものを計算させ、使わない。"""
        self.vs, self.pad = vs, vs + [vs[0]] * (self.c.n - len(vs))

    # ---- 開発用の問題
    def dev_prompts(self, form: str) -> list:
        P = self.P
        ps = P._app_preprocess_fn((self.cfg.get('stat_eval') or {}).get('blind_promotion_gate') or {})
        P._PROMPT['form'] = form
        return [self.enc.ids(P._build_pfml3_prefix({'src_lang': x['sl'], 'tgt_lang': x['tl'], 'source': ps(x['sl'], x['src']), 'glossary': x.get('glossary')}), True) for x in self.dev]

    def score(self, names: list, loras: list, scales: list, tag: str) -> dict:
        """names[台] の重みで開発用の問題を訳して点をつける。訳は preds_<tag>.json に残す。"""
        preds = {}
        lora, scale = self.c.put(loras), self.c.put([self.np.float32(s) for s in scales])
        for form, bname in VIEWS:
            t = time.time()
            p = self.dev_prompts(form)
            gen = self.c.translate(self.base[bname], lora, scale, [p] * self.c.n, self.stops, self.max_new)
            for d, n in enumerate(names):
                if n is None:
                    continue
                preds.setdefault(n, {})[form] = [text_of(self.tok, g) for g in gen[d]]
            log(f'採点 {tag} {form}/{bname} {time.time() - t:.0f} 秒')
        with open(os.path.join(self.dir, f'preds_{tag}.json'), 'w', encoding='utf-8') as f:
            json.dump(preds, f, ensure_ascii=False)
        return self.grade(preds)

    def grade(self, preds: dict) -> dict:
        """{名前: {見方: 訳}} → 文字の近さ（chrF++、方向の平均）・意味の近さ・現場の型の正しい側に近い数（どれも clean の問題だけ）と、
        数字落ち・禁止の反転の数（全部の問題）、日→ベの訳の人のまちがいの数（WHO。who の問題）。"""
        import own_subject
        sb, res, inv = self.P._import_sacrebleu(), {}, self.cfg.get('audit_inversion_rules', [])
        near = lambda y, z: sb.sentence_chrf(y, [z], word_order=2).score
        dev = [self.dev[i] for i in self.clean]
        for n, r in preds.items():
            for form, pr in r.items():
                ys = [pr[i] for i in self.clean]
                row = self.LS.table_row(sb, dev, ys)
                who = collections.Counter(own_subject.person(self.dev[i]['src'], self.dev[i]['ref'], pr[i]) for i in self.who)
                res.setdefault(n, {})[form] = {
                    'table': row, 'mean': {s: round(sum(v.values()) / len(v), 3) for s, v in row.items()},
                    'fatal': sum(bool(self.P._faithfulness_issue(x['sl'], x['tl'], x['src'], y, inv)) for x, y in zip(self.dev, pr)),
                    **({k: who[k] for k in WHO} if self.who else {}),
                    'right': sum(near(y, x['ref']) > near(y, x['bad']) for x, y in zip(dev, ys) if x.get('bad'))}  # 誤った訳より正しい訳に近い
        self.meaning(res, preds)
        return res

    def regrade(self) -> None:
        """採点に使う問題が変わったあと、終わった run の点を、残してある訳から付け直す（重みは作り直さない）。"""
        for path in sorted(glob.glob(os.path.join(OUT, '*', 'result.json'))):
            with open(path, encoding='utf-8') as f:
                x = json.load(f)
            if x.get('graded') == len(self.clean):
                old = [r for ph in x['result'].values() for r in ph.values() if 'plain' not in r]  # 問題は同じで、致命の数を引いていないころの点
                for r in old:
                    r.update(plain=r['score'], score=round(r['score'] - worse({f: {'fatal': n} for f, n in r['fatal'].items()}, x['ref']['production']), 3))
                if old:
                    with open(path, 'w', encoding='utf-8') as f:
                        json.dump(x, f, ensure_ascii=False, indent=1)
                continue
            saved = {ph: [] for ph in x['result']}  # 段の順番は変えない（順位は最後の段の点で決まる）
            for ph in saved:
                for p in glob.glob(os.path.join(os.path.dirname(path), f'preds_{ph}.json')) + glob.glob(os.path.join(os.path.dirname(path), f'preds_{ph}_*.json')):
                    with open(p, encoding='utf-8') as f:
                        saved[ph].append(json.load(f))
            if any(len(y) != len(self.dev) for ps in saved.values() for q in ps for v in q.values() for y in v.values()):
                log('⚠️ 開発用の問題を増やす前の run なので、点はそのまま', x['run']['id'])
                continue
            log('点を付け直します', x['run']['id'])
            ref, got = self.reference(), {ph: {} for ph in saved}
            for ph, ps in saved.items():
                for q in ps:
                    got[ph].update(self.show(self.grade(q), ref['production'], ref.get(BASE)))
            x.update(result=got, ref=ref, graded=len(self.clean))
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(x, f, ensure_ascii=False, indent=1)

    def meaning(self, res: dict, preds: dict) -> None:
        """意味の近さ（採点モデル。0 = 誤りなし 〜 25）を、セットごとに方向の平均で足す。動かなければ、文字の近さだけで続ける。"""
        try:
            keys = list(dict.fromkeys((i, pr[i]) for r in preds.values() for pr in r.values() for i in self.clean))
            got = dict(zip(keys, self.judge([(self.dev[i]['src'], y, self.dev[i]['ref']) for i, y in keys])))
        except Exception as e:  # noqa: BLE001
            return log(f'⚠️ 意味の近さは測れませんでした: {type(e).__name__}: {str(e)[:200]}')
        for n, r in preds.items():
            for form, pr in r.items():
                by = {}
                for i in self.clean:
                    x = self.dev[i]
                    by.setdefault(x['set'], {}).setdefault((x['sl'], x['tl']), []).append(got[(i, pr[i])])
                res[n][form]['mx'] = {s: round(sum(sum(v) / len(v) for v in ds.values()) / len(ds), 4) for s, ds in by.items()}

    def show(self, res: dict, ref: dict, base: dict | None = None) -> dict:
        """本番（ref）との差を 1 行ずつ。総合 = 文字の近さと意味の近さの平均。どちらもセットごとの点の重みつき平均（WEIGHT）を 2 つの見方で平均したもので、
        意味の近さは採点モデルの 1 点を 10 点とみる（良い方向をプラスにする）。型 = 現場の誤りの型の問題のうち、誤った訳より正しい訳に近い数。
        順位に使う点（score）は、総合（plain）から、本番より多い致命の数と人のまちがいの数（WHO）の分（FATAL）を引いたもの。before = 致命だけを引いた前の式の点。
        base（元のモデル）があれば、それとの差も 1 行ずつ出す。順位には使わない。"""
        out, whole = {}, lambda d: sum(sum(WEIGHT[s] * x for s, x in v.items()) / sum(WEIGHT[s] for s in v) for v in d.values()) / len(d)

        def gap(r, z):
            d = {f: {s: round(r[f]['mean'][s] - z[f]['mean'][s], 2) for s in r[f]['mean']} for f in r}
            m = {f: {s: round(10 * (z[f]['mx'][s] - x), 2) for s, x in r[f]['mx'].items()} for f in r if 'mx' in r[f] and 'mx' in z[f]}
            a, b = whole(d), whole(m) if len(m) == len(d) else None
            return d, m, a, b, a if b is None else (a + b) / 2
        for n, r in res.items():
            d, m, a, b, plain = gap(r, ref)
            out[n] = {'diff': d, 'mx': m, 'score': round(plain - worse(r, ref), 3), 'plain': round(plain, 3), 'chrf': round(a, 3), 'fatal': {f: r[f]['fatal'] for f in r}}
            if all(k in x for x in r.values() for k in WHO):
                out[n].update(before=round(plain - worse(r, ref, ('fatal',)), 3), who={f: {k: r[f][k] for k in WHO} for f in r})
            log(f"  {n:22} 総合 {plain:+.2f}（文字 {a:+.2f} 意味 {'なし' if b is None else f'{b:+.2f}'}）| " + ' | '.join(
                f'{f} ' + ' '.join(f'{s} {x:+.2f}' + (f'/{m[f][s]:+.2f}' if f in m else '') for s, x in v.items()) + f" 致命 {r[f]['fatal']} 型 {r[f]['right']}" + ''.join(f' {t} {r[f][k]}' for k, t in WHO.items() if k in r[f]) for f, v in d.items()))
            if base and base is not r:
                d, m, _, _, all_ = gap(r, base)
                part = [sum(x[f]['general'] for f in x) / len(x) for x in (d, m) if x and all('general' in v for v in x.values())]
                gen = round(sum(part) / len(part), 3) if part else None
                out[n]['base'] = {'plain': round(all_, 3), 'general': gen}
                log(f'    元のモデルとの差 総合 {all_:+.2f}' + ('' if gen is None else f" 一般文 {gen:+.2f}（{'/'.join(f'{x:+.2f}' for x in part)}）" + (' ⚠️ 一般文が元のモデルより悪い' if gen < -BELOW else '')))
        return out

    # ---- 学習
    def general_rows(self, ph: str, mode: str, own: dict) -> list:
        """一般文の扱い。TED を human = 人の訳のまま / self = 元のモデル自身の訳に置き換え / none = 使わない / both = 両方。
        more = 人の訳（会話集・ALT・SMOL）をほぼ全部足す / pure = more から TED を外す（どちらも Phase 1 の行を増やす）。人の訳でも、日本語に無い「私」がある行は使わない。"""
        import own_subject
        rows = self.rows['big' if ph == 'p1' and mode in ('more', 'pure') else ph]
        good = lambda r: not (self.no_me and is_general(r) and own_subject.adds(r, r['target']))
        if mode in ('human', 'more'):
            return [r for r in rows if good(r)]
        out = []
        for r in rows:
            if not is_general(r):
                out.append(r)
                continue
            if mode == 'both' and good(r):
                out.append(r)
            y = own.get((r['src_lang'], r['tgt_lang'], r['source']))
            if mode in ('self', 'both') and y:
                out.append({**r, 'target': y})
        return out

    def answers(self) -> list:
        """強化学習の対の「正しい訳」を、訳の学習の行にしたもの（開発用の問題に取り分けた文は除く）。"""
        return list({(r['src_lang'], r['tgt_lang'], r['source']): {**{k: r[k] for k in ('src_lang', 'tgt_lang', 'source')}, 'target': r['chosen'], 'domain': 'answer_' + str(r.get('domain') or '')}
                     for r in self.P._load_cpo_pairs(WORK, self.pipe)[0] if (r['src_lang'], r['tgt_lang'], r['source']) not in self.held}.values())

    def own_targets(self) -> dict:
        """一般文を、追加学習なしの元のモデルに訳させる（8 台で手分け）。壊れた訳と、日本語に無い「私」を足した訳は使わない。"""
        import own_subject
        P, path = self.P, os.path.join(TMP, 'own.json')
        if os.path.exists(path):
            return {tuple(k): v for k, v in json.load(open(path, encoding='utf-8'))}
        src = list({(r['src_lang'], r['tgt_lang'], r['source']) for k in ('p1', 'p2') for r in self.rows[k] if is_general(r)})
        src.sort()
        P._PROMPT['form'] = 'app'
        ids = [self.enc.ids(P._build_pfml3_prefix({'src_lang': a, 'tgt_lang': b, 'source': s}), True) for a, b, s in src]
        zero, t = self.M.lora_init(0), time.time()
        gen = self.c.translate(self.base['bf16'], self.c.put([zero] * self.c.n), self.c.put([self.np.float32(0)] * self.c.n), [ids[d::self.c.n] for d in range(self.c.n)], self.stops, self.max_new)
        inv, own, bad, me = self.cfg.get('audit_inversion_rules', []), {}, 0, collections.Counter()
        for d in range(self.c.n):
            for k, g in zip(src[d::self.c.n], gen[d]):
                y = text_of(self.tok, g)
                if not y or len(g) >= self.max_new or P._has_repetition_loop(y) or P._messy_target(k[1], y) or P._faithfulness_issue(k[0], k[1], k[2], y, inv) or y == k[2]:
                    bad += 1
                elif self.no_me and own_subject.adds(dict(zip(('src_lang', 'tgt_lang', 'source'), k)), y):
                    me[k[:2]] += 1
                else:
                    own[k] = y
        json.dump([[list(k), v] for k, v in own.items()], open(path, 'w', encoding='utf-8'), ensure_ascii=False)
        log(f'元のモデル自身の訳 {len(own)} 文（使わない {bad}、「私」を足したので使わない {sum(me.values())}）{time.time() - t:.0f} 秒')
        asked, used = (collections.Counter(k[:2] for k in ks) for ks in (src, own))
        log('   向きごとに、使う数 / 訳させた数:', ' '.join(f"{a}>{b} {used[a, b]}/{n}{f'（「私」で外した {me[a, b]}）' if me[a, b] else ''}" for (a, b), n in sorted(asked.items())))
        return own

    def run_steps(self, tag: str, kind: str, base, loras: list, batches: list, hs: list, off: int, every: int = 0, hook=None, ref: list | None = None):
        """8 本を 1 歩ずつそろえて学習する。hs[台] = 学習の強さ。束が先に尽きた台は待つ。ref[台] = 「変えたくない文」の手本にする重み。戻り値 = 最後の重み（台の配列）。"""
        np, c, M = self.np, self.c, self.M
        total = [len(b) for b in batches]
        longest = max(total)
        num = lambda h, k: np.float32(h.get(k, 0.0))
        hp = c.put([{**{k: num(h, k) for k in ('lr', 'ratio', 'wd', 'drop', 'neft', 'clip', 'beta', 'nll', 'hold')}, **({'ref': ref[d]} if ref else {}), 'seed': np.int32(v['seed'] * 10 + off), 'scale': np.float32(2),
                     'total': np.int32(n), 'warm': np.float32(max(1, round(n * h['warm'])))} for d, (v, h, n) in enumerate(zip(self.pad, hs, total))])
        lora, opt, losses, t = c.put(loras), c.put([M.adamw_init(l) for l in loras]), [], time.time()
        for s in range(longest):
            lora, opt, loss = c.step(kind, base, lora, opt, c.feed(batches, s), hp, c.put([np.int32(s)] * c.n))
            losses.append(loss)
            if s in (0, 20):
                np.asarray(loss)
                log(f'[{tag}] {s + 1} 歩目まで {time.time() - t:.0f} 秒')
            if s + 1 == longest or (s + 1) % (every or max(50, longest // 4)) == 0:
                tr = np.stack([np.asarray(x) for x in losses])
                live = np.arange(s + 1 - len(losses), s + 1)[:, None] < np.array(total)[None]  # 先に終わった条件の 0 は数えない
                tr, losses = (tr * live).sum(0) / np.maximum(live.sum(0), 1), []
                log(f'[{tag}] {s + 1}/{longest} 残り {(time.time() - t) / (s + 1) * (longest - s - 1) / 60:.1f} 分 | 学習', self.row_of(tr, '.3f'), hook(s + 1, lora) if hook else '')
        return lora

    def row_of(self, xs, fmt: str) -> str:
        return ' '.join('-' if x is None else format(float(x), fmt) for x in list(xs)[:len(self.vs)])

    def on_host(self, lora) -> list:
        """台の配列 → 台ごとの重みのリスト。"""
        h = self.c.jax.device_get(lora)
        return [{m: tuple(x[d] for x in ab) for m, ab in h.items()} for d in range(self.c.n)]

    def bases(self):
        """学習で土台にする重み（条件ごとに、元のまま か スマホの 4 ビット版）。"""
        kinds = [v['base'] for v in self.pad]
        return self.base[kinds[0]] if len(set(kinds)) == 1 else self.c.put([self.host[k] for k in kinds])

    def vals(self) -> list:
        """検証用の行（val）の束。書き方は条件に合わせる（mix は半々）。"""
        form = lambda v, i: ('app', 'train')[i % 2] if v['form'] == 'mix' else v['form']
        return [self.M.pack([e for i, r in enumerate(self.rows['val']) for e in [self.enc.row(r, form(v, i), None)] if e], LENGTH, LANES, None) for v in self.pad]

    def twos(self):
        return self.c.put([self.np.float32(2)] * self.c.n)

    def sft(self, ph: str, loras: list, own: dict) -> list:
        """Phase 1・2（訳の学習）。戻り値 = 台ごとの重み（検証損失が良い 3 つの途中の重みの平均、または最良の 1 つ）。"""
        np, c, t0, off = self.np, self.c, time.time(), {'p1': 0, 'p2': 1}[ph]
        batches = []
        for v in self.pad:
            h, bs = v[ph], []
            rows = self.general_rows(ph, v['general'], own) if h else []
            if h and ph == 'p1' and v['answers']:
                rows = rows + self.answers() * int(v['answers'])
            for ep in range(int(h['epochs']) if h else 0):
                bs += self.M.pack(self.enc.epoch(rows, v['form'], off, ep, v['ctx'], v['seed'], v['bare']), LENGTH, LANES, random.Random(v['seed'] * 100 + ep))
            batches.append(bs)
        fill = np.mean([(b['seg'] > 0).mean() for bs in batches for b in bs[:50]])
        log(f'[{ph}] 束 {[len(b) for b in batches]} | 詰まり具合 {fill:.2f} | 用意 {time.time() - t0:.0f} 秒')
        base, vals, two, snaps = self.bases(), self.vals(), self.twos(), []
        first = c.val(base, c.put(loras), two, vals)

        def hook(step, lora):
            snaps.append({'val': c.val(base, lora, two, vals), 'lora': c.jax.device_get(lora)})
            return '| 検証 ' + self.row_of(snaps[-1]['val'], '.4f')
        self.run_steps(ph, 'sft', base, loras, batches, [v[ph] or {'warm': 0.1} for v in self.pad], off, max(10, max(map(len, batches)) // 8), hook)
        best, avg, low = zip(*[average(snaps, d) for d in range(c.n)])
        after = c.val(base, c.put(list(avg)), two, vals)
        out = [a if x <= y + 0.001 else b for a, b, x, y in zip(avg, best, after, low)]
        log(f'[{ph}] 検証損失', self.row_of(first, '.4f'), '→ 最良', self.row_of(low, '.4f'), '→ 平均', self.row_of(after, '.4f'), f'| {time.time() - t0:.0f} 秒')
        return [o if v[ph] else l for o, v, l in zip(out, self.pad, loras)]

    # ---- 強化学習（Phase 3 CPO）
    def translate_all(self, lora: dict, texts: list, draw: tuple | None = None) -> list:
        """1 つの重みで、たくさんの文を 8 台で手分けして訳す（draw は Chips.translate と同じ）。長すぎる入力は空の訳。"""
        c, ids = self.c, [self.enc.ids(p, True) for p in texts]
        ok = [i for i, x in enumerate(ids) if len(x) <= BUCKETS[-1]]
        out = [''] * len(ids)
        gen = c.translate(self.base['bf16'], c.put([lora] * c.n), self.twos(), [[ids[i] for i in ok[d::c.n]] for d in range(c.n)], self.stops, self.max_new, bs=self.gen_bs, draw=draw)
        for d in range(c.n):
            for i, g in zip(ok[d::c.n], gen[d]):
                out[i] = text_of(self.tok, g)
        return out

    def draw_sources(self, per_dir: int, seed: int, numbers: float = 0.0) -> list:
        """自分の訳を並べるための学習用の文。方向ごとに per_dir 文: 人の一般文 5 割・介護と会話 3 割 5 分・TED 1 割 5 分（足りなければほかで埋める）。
        numbers > 0 なら、その割合は、種類を問わず数字の入った文から先に選ぶ。"""
        by = {}
        for r in self.rows['big'] + self.rows['p2']:
            if 12 <= len(r['source']) <= 200 and len(r['target']) >= 6:
                k = 'human' if str(r.get('domain') or '').startswith('human') else 'ted' if is_general(r) else 'care'
                by.setdefault((r['src_lang'], r['tgt_lang']), {}).setdefault(k, {})[norm(r['source'])] = r
        out = []
        for _, kinds in sorted(by.items()):
            qs = {k: sorted(v.values(), key=lambda r: hashlib.md5((f'rank{seed}' + r['source']).encode('utf-8')).hexdigest()) for k, v in kinds.items()}
            first = [r for q in qs.values() for r in q if re.search('[0-9]', r['source'])]
            first = sorted(first, key=lambda r: hashlib.md5((f'rank{seed}' + r['source']).encode('utf-8')).hexdigest())[:int(per_dir * numbers)]
            m, used = per_dir - len(first), {id(r) for r in first}
            qs = {k: [r for r in q if id(r) not in used] for k, q in qs.items()}
            got = [r for k, w in (('human', 0.5), ('care', 0.35), ('ted', 0.15)) for r in qs.get(k, [])[:int(m * w)]]
            rest = [r for k, w in (('human', 0.5), ('care', 0.35), ('ted', 0.15)) for r in qs.get(k, [])[int(m * w):]]
            out += first + got + rest[:m - len(got)]
        return out

    def judge(self, trios: list) -> list:
        """(原文, 訳, 人の訳) の組に採点モデル（jax_metricx.py）で点をつける（0 = 誤りなし 〜 25）。重みは使うときだけ TPU に置く。"""
        import jax_metricx as X
        c, np, t = self.c, self.np, time.time()
        if not hasattr(self, 'mxw'):  # 重みはパソコン側のメモリに置いておき、使うときだけ TPU に写す
            pt, spm = X.fetch(os.path.join(TMP, 'metricx'), download)
            self.mxw = X.load(pt), X.Tokens(spm)
        (w, tok), out, by = self.mxw, [0.0] * len(trios), {}
        for b in X.batches([tok(*x) for x in trios]):
            by.setdefault(b[1].shape, []).append(b)
        p = c.put([w] * c.n)
        for bs in by.values():
            for k in range(0, len(bs), c.n):
                part = bs[k:k + c.n]
                full = part + [part[0]] * (c.n - len(part))
                s = np.asarray(c.each('metricx', X.score)(p, c.put([b[1] for b in full]), c.put([b[2] for b in full])))
                for d, (ix, _, _) in enumerate(part):
                    for j, i in enumerate(ix):
                        out[i] = float(s[d][j])
        log(f'[rank] 採点モデルで {len(trios)} 訳 {time.time() - t:.0f} 秒')
        return out

    def drawn(self, lora: dict, form: str, how: dict) -> list:
        """学習用の文を、いまの重みに訳させる（貪欲 1 つ ＋ 抽選 n 通り）。戻り値 = [(行, [(訳, chrF++, 採点モデルの点, 決まりに反するか), ...]), ...]。先頭が貪欲。"""
        P, t = self.P, time.time()
        rows = self.draw_sources(int(how['src']), int(how['seed']), float(how['numbers']))
        f = lambda r: form if form != 'mix' else ('app', 'train')[int(hashlib.md5(r['source'].encode('utf-8')).hexdigest()[:8], 16) % 2]
        ps = [self.enc.prefix(r, f(r), True) for r in rows]
        n = int(how['n'])
        ys = [self.translate_all(lora, ps)]
        many = self.translate_all(lora, ps * n, (float(how['temp']), float(how['top_p']), int(how['seed'])))
        ys += [many[k * len(ps):(k + 1) * len(ps)] for k in range(n)]
        sb = P._import_sacrebleu()
        uniq = [(i, y) for i in range(len(rows)) for y in dict.fromkeys(z[i] for z in ys) if y]
        log(f'[rank] {len(rows)} 文 × {n} 通り → 違う訳 {len(uniq)} | {time.time() - t:.0f} 秒')
        mx = self.judge([(rows[i]['source'], y, rows[i]['target']) for i, y in uniq])
        out = [(r, []) for r in rows]
        for (i, y), m in zip(uniq, mx):
            r = rows[i]
            out[i][1].append(self.scored(sb, r, r['target'], y, m))
        return out

    def scored(self, sb, r: dict, human: str, y: str, m: float) -> tuple:
        """best_pair に渡す (訳, chrF++, 採点モデルの点, 決まりに反するか)。人の訳と向き（する・しない）が反対の訳は、30 点低くみて、正にもしない。"""
        if self.run.get('rank_any'):  # 手元の試験で、小さなモデルのでたらめな訳からも対を作る
            return y, sb.sentence_chrf(y, [human], word_order=2).score, m, False
        t = turned(r['tgt_lang'], human, y)
        return y, sb.sentence_chrf(y, [human], word_order=2).score - 30 * t, m, t or self.broken(r, y)

    def broken(self, r: dict, y: str) -> bool:
        """訳が決まりに反するか: くり返し・別の文字・数字落ち・禁止の反転。"""
        P = self.P
        return bool(P._has_repetition_loop(y) or P._messy_target(r['tgt_lang'], y) or P._faithfulness_issue(r['src_lang'], r['tgt_lang'], r['source'], y, self.cfg.get('audit_inversion_rules', [])))

    def pairs(self, lora: dict, form: str) -> list:
        """パイプラインの Phase 3 と同じ順番・同じ種で、対照ペア（いまの重みの誤訳・合成・候補集）を作る。"""
        P, cfg, cc = self.P, self.cfg, self.cfg['training']['phase3_cpo']
        seed, t = int(cc['seed']), time.time()

        class Stub:  # パイプラインの関数がモデルに触るのは学習・評価の切り替えだけ。訳すところは下で差し替える
            training = False
            eval = train = lambda self, *a: self
        P._translate_batched_safe = lambda model, tok, prompts, stop_ids, **kw: self.translate_all(lora, prompts)
        P._PROMPT['form'] = 'train' if form == 'train' else 'app'
        src = P._pair_sources(*(os.path.join(BUILD, self.pipe[k]) for k in ('train_phase2_jsonl', 'train_phase1_jsonl')))
        rows = [r for r in P._load_cpo_pairs(WORK, self.pipe)[0] if (r['src_lang'], r['tgt_lang'], r['source']) not in self.held]
        rows, op = P._build_on_policy_cpo_rows(Stub(), self.tok, rows, cfg)
        rows, pool = P._select_cpo_pool(rows, cc.get('claude_pool') or {}, seed + 53)
        have = lambda: {(r['src_lang'], r['tgt_lang'], r['source']) for r in rows}
        n = [len(rows)]
        rows = rows + P._build_synthetic_cpo_pairs(src, cfg.get('audit_inversion_rules', []), max_per_kind=int(cc['synthetic_pairs']['max_per_kind']), seed=seed + 11, exclude_keys=have())[0]
        n.append(len(rows))
        rows = rows + P._build_onpolicy_cpo_pairs(Stub(), self.tok, src, cfg, self.stops, init_bs=64, max_sources=int(cc['onpolicy_negatives']['max_sources']), seed=seed + 23, exclude_keys=have())[0]
        n.append(len(rows))
        rows = rows + P._care_focus_cpo_pairs(src, max_per_kind=int(P._care_focus_cfg(cfg.get('data_prep') or {}).get('cpo_per_kind', 60)), seed=seed + 41, exclude_keys=have())[0]
        n.append(len(rows))
        rc = cc['repetition_pairs']
        more = P._synth_repetition_pairs(src, max_per_kind=int(rc['synth_per_kind']), seed=seed + 31, exclude_keys=have())[0]
        rows = rows + more
        rows = rows + P._build_repetition_onpolicy_pairs(Stub(), self.tok, src, self.stops, init_bs=64, max_sources=int(rc['onpolicy_max_sources']), seed=seed + 37, exclude_keys=have())[0]
        n.append(len(rows))
        real = [r for r in rows if not P._is_synthetic_chosen(r)]
        syn = sorted((r for r in rows if P._is_synthetic_chosen(r)), key=lambda r: -float(r.get('bt_chrf') or 0))
        rows = real + syn[:int(float(cc.get('max_synthetic_chosen_ratio', 4.0)) * len(real))]
        log(f"[cpo] 対の用意: 候補集 {pool} 誤訳へ差し替え {op['replaced']}/{op['total']} | 積み上げ {n} → {len(rows)} 組 | {time.time() - t:.0f} 秒")
        return rows

    def ranked(self, drawn: list, how: dict) -> list:
        """自分の訳どうしの対（自己蒸留の強化学習）: 人の訳にいちばん近い訳を正、いま出している訳（貪欲。それが良ければ、いちばん遠い訳）を誤にする。"""
        kinds = {'いまの訳': [], '遠い訳': []}
        for r, hy in drawn:
            p = best_pair(hy, how['by'], float(how['gap']))
            if p:
                kinds[p[2]].append((-p[3], len(kinds[p[2]]), {'src_lang': r['src_lang'], 'tgt_lang': r['tgt_lang'], 'source': r['source'], 'chosen': p[0], 'rejected': p[1], 'domain': 'rank_self'}))
        now, far = (sorted(kinds[k]) for k in ('いまの訳', '遠い訳'))  # 差の大きい順
        rows = [x[2] for x in (now + far[:int(len(now) * float(how['far']))])[:int(how['most'])]]
        log(f"[rank] 対 {len(rows)} 組（いまの訳が誤 {len(now)}・遠い訳が誤 {len(far)} から）方向 {dict(collections.Counter(r['src_lang'] + '>' + r['tgt_lang'] for r in rows))}")
        return rows + (self.digit_pairs(drawn, int(how['digits'])) if how['digits'] else [])

    def digit_pairs(self, drawn: list, most: int) -> list:
        """数字を数字のまま書く対（方向ごとに most 組まで）: いまの訳が数字を言葉で書いていれば、数字に直したものを正に。数字で書けていれば、言葉に変えたものを誤に。"""
        by, fixed = {}, 0
        for r, hy in drawn:
            p = written(r['tgt_lang'], r['source'], hy[0][0]) if hy else None
            if p and (self.run.get('rank_any') or not self.broken(r, p[0])):
                by.setdefault((r['src_lang'], r['tgt_lang']), []).append((p[1] != hy[0][0], {'src_lang': r['src_lang'], 'tgt_lang': r['tgt_lang'], 'source': r['source'], 'chosen': p[0], 'rejected': p[1], 'domain': 'rank_digits'}))
                fixed += p[1] == hy[0][0]
        rows = [x for v in by.values() for _, x in sorted(v, key=lambda t: t[0])[:most]]  # いまの訳が言葉だったものを先に
        log(f"[rank] 数字の対 {len(rows)} 組（いまの訳が数字を言葉で書いていた文 {fixed}）方向 {dict(collections.Counter(r['src_lang'] + '>' + r['tgt_lang'] for r in rows))}")
        return rows

    def helped(self, lora: dict, form: str, how: dict) -> list:
        """アプリの道（言い換え ＋ ヒント）で訳したものを手本にする対（HELPED を見よ）。"""
        by, words, t, n = {}, [], time.time(), int(how['n'])
        for r in read_jsonl(os.path.join(WORK, HINTED)):
            (words if r.get('word') else by.setdefault((r['src_lang'], r['tgt_lang']), [])).append(r)
        order = lambda r: hashlib.md5((f"help{how['seed']}" + r['source']).encode('utf-8')).hexdigest()
        rows = [r for _, v in sorted(by.items()) for r in sorted(v, key=order)[:int(how['src'])]] + (words if how['words'] else [])
        told = [{'src_lang': r['src_lang'], 'tgt_lang': r['tgt_lang'], 'source': r['read'], 'glossary': r['glossary'], 'target': r['target'] or 'です。', 'told': True} for r in rows]  # 自作の文は、ていねいの印を付ける
        ps = [self.enc.prefix(r, 'app', False) for r in told]
        f = lambda r: form if form != 'mix' else ('app', 'train')[int(hashlib.md5(r['source'].encode('utf-8')).hexdigest()[:8], 16) % 2]
        own = self.translate_all(lora, [self.enc.prefix({**w, 'source': r['source']}, f(r), True) for r, w in zip(rows, told)])
        ys = self.translate_all(lora, ps)
        human = [i for i, r in enumerate(rows) if r['target']]  # 何通りも訳して選ぶのは、人の訳がある文だけ
        many = self.translate_all(lora, [ps[i] for i in human] * n, (float(how['temp']), float(how['top_p']), int(how['seed']))) if human else []
        hyps = {i: list(dict.fromkeys([ys[i]] + many[j::len(human)])) for j, i in enumerate(human)}
        sb, any_ok = self.P._import_sacrebleu(), self.run.get('rank_any')
        uniq = [(i, y) for i in human for y in dict.fromkeys(hyps[i] + [own[i]]) if y]
        near = {(i, y): self.scored(sb, told[i], rows[i]['target'], y, m) for (i, y), m in zip(uniq, self.judge([(rows[i]['source'], y, rows[i]['target']) for i, y in uniq]))}
        kinds = {'told': [], 'plain': [], 'words': []}
        for i, (r, w) in enumerate(zip(rows, told)):
            hy, one = [near[i, y] for y in hyps.get(i, ()) if (i, y) in near], {k: w[k] for k in ('src_lang', 'tgt_lang')}
            if hy:
                p = best_pair(hy, how['by'], float(how['gap']))
                if p:
                    kinds['told'].append((-p[3], i, {**one, 'source': r['read'], 'glossary': r['glossary'], 'told': True, 'chosen': p[0], 'rejected': p[1], 'domain': 'helped_told'}))
                q = best_pair([near[i, own[i]]] + hy, how['by'], float(how['gap'])) if (i, own[i]) in near else None
                if q and q[2] == 'いまの訳':
                    kinds['plain'].append((-q[3], i, {**one, 'source': r['source'], 'chosen': q[0], 'rejected': q[1], 'domain': 'helped_plain'}))
            elif not r['target'] and ys[i] and own[i] and ys[i] != own[i] and (any_ok or not self.broken(w, ys[i])):  # 自作の文: アプリの道の訳を、そのまま手本にする
                pair = {**one, 'source': r['source'], 'chosen': ys[i], 'rejected': own[i]}
                if not r.get('word'):
                    kinds['plain'].append((sb.sentence_chrf(own[i], [ys[i]], word_order=2).score / 100 - 1, i, {**pair, 'domain': 'helped_plain'}))
                elif shows(r['word'], ys[i]) and not shows(r['word'], own[i]):
                    kinds['words'].append((order(r), i, {**pair, 'domain': 'helped_word'}))
        out = [x[2] for k in ('told', 'plain', 'words') if how[k] for x in sorted(kinds[k], key=lambda x: x[:2])[:int(how['words' if k == 'words' else 'most'])]]
        log(f"[helped] {len(rows)} 文 → 対 {dict(collections.Counter(x['domain'] for x in out))} 方向 {dict(collections.Counter(x['src_lang'] + '>' + x['tgt_lang'] for x in out))} | {time.time() - t:.0f} 秒")
        return out

    def allowed(self, rows: list) -> list:
        """対のうち、正しい訳に、日本語に無い「私」があるもの（足すほうを教えてしまう）を外す。"""
        import own_subject
        out = [r for r in rows if not (self.no_me and own_subject.teaches(r))]
        if len(out) < len(rows):
            log(f'[cpo] 「私」を足すほうを教える対 {len(rows) - len(out)} 組を外しました')
        return out

    def pair_ids(self, rows: list, form: str, ep: int) -> list:
        """[(組, (正しい訳の文, 誤った訳の文)), ...]。長すぎる組は外す。told の組は、いつもアプリの形で、ヒントを付けて見せる。turns = 前のやり取り（自作の会話）。"""
        out = []
        for r in rows:
            f = form if form != 'mix' else ('app', 'train')[(int(hashlib.md5(r['source'].encode('utf-8')).hexdigest()[:8], 16) + ep) % 2]
            p = self.enc.ids(self.enc.prefix({**r, 'target': r['chosen']}, 'app' if r.get('told') else f, not r.get('told'), r.get('turns', ())), True)
            two = [(p + self.enc.ids(r[k].strip() + '<|plamo:tag|>', False), len(p)) for k in ('chosen', 'rejected')]
            if max(len(x) for x, _ in two) <= LENGTH:
                out.append((r, two))
        return out

    def pair_batches(self, rows: list, form: str, ep: int, seed: int | None) -> list:
        enc = [x for _, two in self.pair_ids(rows, form, ep) for x in two]
        return self.M.pack(enc, LENGTH, LANES, random.Random(seed) if seed is not None else None, group=2, max_groups=PAIRS)

    def held_still(self, n: int, form: str, avoid: set, own: bool = False) -> list:
        """「変えたくない文」の束。学習用の人の訳から、一般文・会話・介護を取り混ぜて n 文（対に使う文は除く）。own = 自作の文（KEPT）も全部足す。"""
        rows = [r for r in {(r['src_lang'], r['tgt_lang'], r['source']): r for ph in ('p1', 'p2') for r in self.rows[ph]}.values() if r['source'] not in avoid and 8 <= len(r['source']) <= 150]
        rows = random.Random(5).sample(rows, min(n, len(rows))) + ([r for r in read_jsonl(os.path.join(WORK, KEPT)) if r['source'] not in avoid] if own else [])
        enc = [self.enc.row(r, form if form != 'mix' else ('app', 'train')[i % 2], None) for i, r in enumerate(rows)]
        return self.M.pack([x for x in enc if x], LENGTH, HOLD_LANES, random.Random(6))

    def cpo(self, loras: list) -> list:
        """passes 回まで、1 回ごとに採否を決めながら進める（採否の決まりはパイプラインと同じ。落ちたらその回の前の重みに戻して終わる）。"""
        P, c, cc = self.P, self.c, self.cfg['training']['phase3_cpo']
        rows = []

        def once(k, make):  # 同じ重みから作るものは、条件の間で使い回す（1 台で条件を順に動かすときも）
            if k not in self.made:
                self.made[k] = make()
            return self.made[k]
        for v, l in zip(self.pad, loras):
            h, rs = v['cpo'], []
            if h:
                me = hashlib.sha1(b''.join(x.tobytes() for ab in l.values() for x in ab)).hexdigest()
                rs = once((me, v['form'] == 'train'), lambda: self.pairs(l, v['form'])) if h['usual'] else []
                if h['mined']:
                    rs = rs + read_jsonl(os.path.join(WORK, MINED))
                if h['rank'] is not None:
                    how = {**RANK, **h['rank'], **({'src': self.run['rank_src']} if self.run.get('rank_src') else {}), **({'gap': -1} if self.run.get('rank_any') else {})}
                    rs = rs + self.ranked(once((me, v['form'], *(how[k] for k in ('src', 'n', 'temp', 'top_p', 'seed', 'numbers'))), lambda: self.drawn(l, v['form'], how)), how)
                if h['helped'] is not None:
                    how = {**HELPED, **h['helped'], **({'src': self.run['rank_src']} if self.run.get('rank_src') else {}), **({'gap': -1} if self.run.get('rank_any') else {})}
                    rs = rs + once((me, v['form'], 'helped', *how.values()), lambda: self.helped(l, v['form'], how))
            rs = self.allowed(rs)
            rows.append(rs[::max(1, len(rs) // self.run['pairs_max'])] if self.run.get('pairs_max') else rs)  # 手元の試験では対を減らす
        seed = int(cc['seed'])
        hold = []
        for rs in rows:  # 禁止・数字の対の 2 割は学習に使わず、採否の確認に回す
            ix = [i for i, r in enumerate(rs) if P._is_faith_domain(r.get('domain', ''))]
            random.Random(seed + 7).shuffle(ix)
            hold.append(set(ix[:max(5, min(300, int(len(ix) * float(cc['faith_holdout_frac']))))]) if len(ix) >= 25 else set())
        train = [[r for r, _ in self.pair_ids([r for i, r in enumerate(rs) if i not in h], v['form'], 0)] for rs, h, v in zip(rows, hold, self.pad)]
        held = [[r for i, r in enumerate(rs) if i in h] for rs, h in zip(rows, hold)]
        base, vals, two = self.bases(), self.vals(), self.twos()
        tb = [self.pair_batches(r, v['form'], 0, None) for r, v in zip(train, self.pad)]
        hb = [self.pair_batches(r, v['form'], 0, None) for r, v in zip(held, self.pad)]
        share = lambda gs: [float((g > 0).mean()) if len(g) else None for g in gs]

        def measure(ls):
            g = c.gaps(base, ls, two, tb)
            return share(g), share(c.gaps(base, ls, two, hb)), c.val(base, ls, two, vals), g
        alive, now = [bool(v['cpo'] and t) for v, t in zip(self.pad, train)], measure(c.put(loras))  # 対が 1 つも作れなかった条件は、そのまま返す
        start = now[2]
        first, still = list(loras), [[] for _ in self.pad]  # first = 「変えたくない文」の手本（この段の始めの重み）
        lost = {v['name']: '学ばせる対が無い' for v in self.vs if v['cpo']}
        if any(v['cpo'] and v['cpo'].get('hold') for v in self.pad):
            used, size = frozenset(r['source'] for rs in rows for r in rs), lambda v: int((v['cpo'] or {}).get('hold_rows') or OPTIONAL['cpo']['hold_rows'])
            own = lambda v: bool((v['cpo'] or {}).get('kept'))
            still = [once(('hold', v['form'], size(v), own(v), used), lambda: self.held_still(size(v), v['form'], used, own(v))) for v in self.pad]
            log(f"[cpo] 変えたくない文 {self.row_of([sum(len(b['rows']) for b in s) for s in still], '.0f')}")
        for k in range(max(v['cpo']['passes'] for v in self.pad if v['cpo'])):
            learn = [unlearned(r, g, v['cpo'], seed + k) if a and k < v['cpo']['passes'] else [] for a, r, g, v in zip(alive, train, now[3], self.pad)]
            alive = [bool(r) for r in learn]
            if not any(alive):
                break
            log(f'[cpo{k + 1}] 学ばせる対', self.row_of(list(map(len, learn)), '.0f'))
            batches = [[b for ep in range(v['cpo']['epochs']) for b in self.pair_batches(r, v['form'], ep, seed + v['seed'] * 100 + k * 10 + ep)] if a else [] for a, r, v in zip(alive, learn, self.pad)]
            if any(still):  # 1 歩ごとに「変えたくない文」を 1 束ずつ付ける（足りなければ繰り返す）
                batches = [[{**b, **{'a_' + n: x for n, x in s[i % len(s)].items() if n != 'rows'}} for i, b in enumerate(bs)] for bs, s in zip(batches, still)]
            new = self.run_steps(f'cpo{k + 1}', 'cpo_hold' if any(still) else 'cpo', base, loras, batches, [v['cpo'] or {'warm': 0.1} for v in self.pad], 2 + k, ref=first if any(still) else None)
            got, new = measure(new), self.on_host(new)
            for d in range(c.n):
                if alive[d]:
                    ok, why = adoption(P, self.pad[d]['cpo'], cc, [x[d] for x in now[:3]], [x[d] for x in got[:3]], start[d] if k == 0 else now[2][d], len(held[d]) or None)
                    alive[d], before = ok, now[0][d]
                    if ok:
                        loras[d] = new[d]
                        for x, y in zip(now, got):
                            x[d] = y[d]
                    if d < len(self.vs):
                        if ok:
                            lost.pop(self.vs[d]['name'], None)
                        elif self.vs[d]['name'] in lost:
                            lost[self.vs[d]['name']] = why
                        log(f"[cpo{k + 1}] {self.vs[d]['name']}: {'採用' if ok else '見送り ' + why} | 対の正解 {before:.3f} → {got[0][d]:.3f} 取り置き {got[1][d]} 検証 {got[2][d]:.4f}")
        self.undone['cpo'] = lost
        return loras

    # ---- 仕上げ（Phase 4）
    def ann(self, loras: list) -> list:
        """人手の実対訳と「忘れた文」（本番より損失が大きい介護の行）を、小さい学習率で 1 周。検証損失が上限より悪くなった条件は元に戻す。"""
        P, c, ac, t0 = self.P, self.c, self.cfg['training']['phase4_annealing'], time.time()
        leak = P.leak_keys_for_annealing(WORK, self.pipe)
        fresh = lambda r: (r['src_lang'], r['tgt_lang'], norm(r['source'])) not in leak and (r['tgt_lang'], r['src_lang'], norm(r['target'])) not in leak
        core = [r for r in read_jsonl(os.path.join(WORK, self.pipe['annealing_file'])) if r.get('source') and r.get('target') and fresh(r)] + P._annealing_extra_rows(WORK, ac, leak)
        if self.run.get('pairs_max'):  # 手元の試験では行を減らす
            core = core[::max(1, len(core) // self.run['pairs_max'])]
        base, vals, two = self.bases(), self.vals(), self.twos()
        cur = c.put(loras)
        care = [r for r in {(r['src_lang'], r['tgt_lang'], norm(r['source'])): r for r in self.rows['p2'] if not is_general(r) and fresh(r)}.values() if self.enc.row(r, 'train', None)
                and self.enc.row(r, 'app', None)]
        enc = {f: [self.enc.row(r, f, None) for r in care] for f in ('train', 'app')}
        prod = self.M.lora_load(os.path.join(WORK, 'adapter_production_current', 'adapter_model.safetensors'))
        was = c.row_loss(self.base['bf16'], c.put([prod] * c.n), two, [enc['train'][d::c.n] for d in range(c.n)])
        ref = self.np.zeros(len(care))
        for d in range(c.n):
            ref[d::c.n] = was[d]
        now = c.row_loss(base, cur, two, [enc['train' if v['form'] == 'train' else 'app'] for v in self.pad])
        batches, count = [], []
        for d, v in enumerate(self.pad):
            h = v['ann']
            back = forgotten(care, now[d] - ref, int(h['forgot']), float((ac.get('recover') or {}).get('min_gap', 0.05))) if h else []
            count.append(len(back))
            batches.append([b for ep in range(h['epochs']) for b in self.M.pack(self.enc.epoch(core + back, v['form'], 1, ep, v['ctx'], v['seed'] + 77, v['bare']), LENGTH, LANES, random.Random(v['seed'] * 100 + 50 + ep))] if h else [])
        log(f'[ann] 実対訳 {len(core)} 行 ＋ 忘れた文 {count[:len(self.vs)]} | 用意 {time.time() - t0:.0f} 秒')
        pre = c.val(base, cur, two, vals)
        new = self.run_steps('ann', 'sft', base, loras, batches, [v['ann'] or {'warm': 0.1} for v in self.pad], 9)
        post, new = c.val(base, new, two, vals), self.on_host(new)
        log('[ann] 検証損失', self.row_of(pre, '.4f'), '→', self.row_of(post, '.4f'))
        up = float(ac['max_val_loss_increase'])
        self.undone['ann'] = {v['name']: f'検証損失 {x:.4f} → {y:.4f}' for v, x, y in zip(self.vs, pre, post) if v['ann'] and not y <= x + up}
        return [n if v['ann'] and y <= x + up else l for n, l, v, x, y in zip(new, loras, self.pad, pre, post)]

    # ---- 全体
    def start_lora(self, v: dict) -> dict:
        if v['init'] == 'new':
            return self.M.lora_init(v['seed'])
        return self.M.lora_mix([(self.M.lora_load(adapter_path(v['init'])), v['scale'])])[0]

    def reference(self) -> dict:
        """物差し: 本番・元のモデル・本番を弱めたもの・前回の Phase 1（GPU で学習したもの）の点。1 回だけ測る。本番と元のモデルは、refs がいくつでも必ず測る。"""
        path, c = os.path.join(TMP, f'ref_{len(self.dev)}_{len(self.clean)}.json'), self.c  # 問題の数が違うときの点を、本番の比べに使わない
        ref = {}
        if os.path.exists(path):
            with open(path, encoding='utf-8') as f:
                ref = json.load(f)
        if not {'production', BASE} <= set(ref):
            prod, old = (self.M.lora_load(p) if os.path.exists(p) else None for p in (os.path.join(WORK, d, 'adapter_model.safetensors') for d in ('adapter_production_current', 'adapter_reboot_v2_phase1')))
            cand = [('production', prod, 2.0), (BASE, prod, 0.0), ('本番x0.8', prod, 1.6)] + ([('GPUのPhase1', old, 2.0)] if old else [])
            cand, ref = cand[:max(2, self.run.get('refs', c.n))], {}
            for i in range(0, len(cand), c.n):
                ref.update(self.score(*map(list, zip(*(cand[i:i + c.n] + [(None, prod, 2.0)] * c.n)[:c.n])), f'ref{i or ""}'))
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(ref, f, ensure_ascii=False)
        return ref

    def keep(self, res: dict, loras: list, ref: dict) -> None:
        for v, l in zip(self.vs, loras):
            self.M.lora_save(l, os.path.join(self.dir, v['name']), os.path.join(WORK, 'adapter_production_current', 'adapter_config.json'))
        with open(os.path.join(self.dir, 'result.json'), 'w', encoding='utf-8') as f:
            json.dump({'run': self.run, 'result': res, 'ref': ref, 'graded': len(self.clean)}, f, ensure_ascii=False, indent=1)

    def go(self) -> None:
        ref, res = self.reference(), {}
        self.show(ref, ref['production'], ref[BASE])
        for i in range(0, len(self.all), self.c.n):  # 条件が台の数より多いときは、順に分けて動かす
            self.use(self.all[i:i + self.c.n])
            self.part(ref, res, f'_{i}' if i else '')
            if i + self.c.n < len(self.all):  # 条件を順に動かすとき: 終わった条件の点と重みを、run が打ち切られても受け取れるようにする
                partial(self.run['id'])

    def part(self, ref: dict, res: dict, tag: str) -> None:
        c, self.undone = self.c, {}

        def judged(ph):
            res.setdefault(ph, {}).update(self.show(self.score(names, loras, [2.0] * c.n, ph + tag), ref['production'], ref[BASE]))
            for n, why in self.undone.get(ph, {}).items():
                res[ph][n]['undone'] = why
                log(f'⚠️ {n} の {ph} は捨てて、前の重みに戻しました（上の点は前の重みのもの）: {why}')
            self.keep(res, loras, ref)
        names = [v['name'] for v in self.vs] + [None] * (c.n - len(self.vs))
        loras = [self.start_lora(v) for v in self.pad]
        if any(v.get('mix') for v in self.vs):  # 重みの混ぜ合わせだけの run
            loras = [self.mixed(v) for v in self.pad]
            return judged('mix')
        own = self.own_targets() if any(v['general'] in ('self', 'both') and (v['p1'] or v['p2']) for v in self.vs) else {}
        for ph in PHASES:
            if any(v[ph] is not None for v in self.vs):
                loras = self.cpo(loras) if ph == 'cpo' else self.ann(loras) if ph == 'ann' else self.sft(ph, loras, own)
                judged(ph)

    def mixed(self, v: dict) -> dict:
        """mix = [[アダプターの場所, 割合], ...]。足した結果を大きさ 32 の LoRA に戻す。"""
        l, kept = self.M.lora_mix([(self.start_lora({'init': p, 'scale': 1.0}), w) for p, w in v['mix']])
        if v is not self.pad[-1] or len(self.vs) == self.c.n:
            log(f"[mix] {v['name']}: 残った割合 {kept:.4f}")
        return l


def adapter_path(init: str) -> str:
    """続きから学ばせる重みの場所: adapter_production_current（本番）・<run>/<条件>（この機械での学習）・try:<名前>（保管場所の候補）。"""
    if init.startswith('try:'):
        return os.path.join(WORK, f'adapter_try_{init[4:]}.safetensors')
    return os.path.join(WORK if init == 'adapter_production_current' else OUT, init, 'adapter_model.safetensors')


def wanted(run: dict) -> list:
    """この run が読む、保管場所だけにあるファイル（候補の重みと、足した材料）。"""
    out = set()
    for v in run.get('variants', []):
        for init in [v.get('init')] + [p for p, _ in v.get('mix') or []]:
            if str(init).startswith('try:'):
                out.add(os.path.basename(adapter_path(init)))
        h = v.get('cpo') or {}
        out |= {fn for k, fn in (('mined', MINED), ('helped', HINTED), ('kept', KEPT)) if h.get(k) not in (None, False)}
    return sorted(out)


def sha256(path: str) -> str:
    if not os.path.exists(path):
        return ''
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def fetch_wanted(run: dict) -> None:
    """読むファイルがそろうまで、保管場所から取り直す。無ければ、時間のかかる訳の用意を始める前に止める。
    [2026-12-24] 材料が保管場所に入っていないまま始めた回があった。無いことは 30 分訳したあとで初めて分かり、4.5 ユニットを失った。
    同じ名前で中身を入れ替えた材料は、run の "sha": {ファイル: SHA-256 の始め} で、新しい中身かどうかを見る。"""
    def missing():
        out = [f for f in wanted(run) if not os.path.exists(os.path.join(WORK, f))]
        return out + [f for f, head in (run.get('sha') or {}).items() if f not in out and not sha256(os.path.join(WORK, f)).startswith(head)]
    for _ in range(FETCH_TRIES if os.environ.get('TPU_PACK') else 0):  # Kaggle の TPU では、始めに渡された版しか読めない
        if not missing():
            break
        log('保管場所の新しい版を待ちます。まだ無いもの:', ' '.join(missing()))
        time.sleep(60)
        os.remove(os.path.join(TMP, 'prepared'))
        renew()
        prepare()
    if missing():
        raise FileNotFoundError('保管場所にありません: ' + ' '.join(missing()))


def best_pair(hyps: list, by: str, gap: float) -> tuple | None:
    """hyps = [(訳, chrF++, 採点モデルの点, 決まりに反するか), ...]（先頭が貪欲）→ (正, 誤, 誤の種類, 差) か None。
    近さ = chrF++ を 100 点 → 1、採点モデルを 0 〜 25 点 → 1 〜 0 とみたものの平均。正は決まりに反しない訳だけ。"""
    if len(hyps) < 2:
        return None
    near = {'both': lambda h: h[1] / 100 - h[2] / 10, 'chrf': lambda h: h[1] / 100, 'mx': lambda h: -h[2] / 10}[by]
    ok = [h for h in hyps if not h[3]]
    if not ok:
        return None
    top, low, now = max(ok, key=near), min(hyps, key=near), hyps[0]
    for h, kind in ((now, 'いまの訳'), (low, '遠い訳')):
        if near(top) - near(h) >= gap:
            return top[0], h[0], kind, near(top) - near(h)
    return None


def shows(word: str, y: str) -> bool:
    """訳 y に、言葉 word が出ているか。語尾の変わる言葉（ネパール語・日本語の動詞など）は、語の頭の半分で見る。"""
    y = y.lower()
    return all(w[:len(w) if w[0] < '\u0900' else max(3, len(w) // 2)] in y for w in word.lower().split())


# 否定の文かどうか。たずねる形（〜ませんか、… không?）と、否定でない決まり文句（〜なければならない、〜かもしれません）は数えない
_NOT_REALLY = re.compile('(?:なければ|なきゃ|なくちゃ|なくては|ないと)(?:な[らり]|いけ|だめ|ダメ)(?:な[いか]っ?た?|ません|)|かもしれ(?:ません|ない)|すみません|しか(?:ない|ありません)|間違い(?:ない|ありません)')
_NE_ALL = r'\u0900-\u0963\u0966-\u097F\u200c\u200d'
NEGATIVE = {
    'ja': re.compile('ません(?!か|でしょうか)|ない(?!か|で[すし]ょうか|ですか)|なかっ|なく(?!な[りっれ])|ずに|ず、|ねえ(?=[。よ！]|$)|不要|禁止|いけな|だめ|ダメ|駄目|やめ|無理'),
    'ne': re.compile(rf'(?<![{_NE_ALL}])(?:न(?:गर(?!पालिका)|जा|खा|पि|बस|उठ|सुत|हि|छो|छु|खोल|राख|लगा|दौड|दे|दि|भन|भए|भु|आ|चल|रो|डरा|हेर|लि|लैजा|पर|मिल|बोल|सोध|थिच|तान|काट|हाल|फाल|समा|छाड|सक|पा|हु|हो|बिर्स|बुझ|मान|गई|गए'
                     rf'|फर्क|घट|बढ|दुख|टेक|मर|सम्झ|सुन|उ|ढ|फुका|निस्क|चाह|रहे|फ|ओ|बना)[{_NE_ALL}]*|[{_NE_ALL}]*(?:दिनँ|्दिन|ँदिन|उँदिन|दैन|दैनन्|दैनौँ|दैनौं|छैन|छैनँ|छैनन्|छैनौँ|छैनौं|िनँ|इनँ|िनन्|इनन्'
                     rf'|[ािआइ]एन|एनन्|एनौँ|एनौं|(?<![यट])(?<!ट्र)ेन|ेनन्|हुन्न|ान्न|होइन|हैन)|होइनन्|नाइँ|नाईं|नहीं|बिना|मनाही|निषेध)(?![{_NE_ALL}])'),
    'vi': re.compile(r'(?<!\w)(?:không(?! gian| khí| quân| thành vấn đề)|chưa|đừng|chẳng|chả|khỏi(?= (?:cần|phải|lo))|cấm|hông|hổng)(?!\w)(?!\s*(?:(?:ạ|vậy|hả|nhỉ|thế|bác|bà|ông|anh|chị|em|cô|chú|cậu|bạn|con|cháu|ta)\s*){0,2}\?)', re.I)}


def turned(tl: str, human: str, y: str) -> bool:
    """訳 y の向き（する・しない）が、人の訳と反対か。「忘れませんでした」→「忘れました」のような訳を、手本にしないため。"""
    no = lambda t: bool(NEGATIVE[tl].search(_NOT_REALLY.sub('', t)))
    return no(human) != no(y)


# 数字を言葉で書いた形。原文の数字は、訳でも数字で書く（アプリが数字を見くらべて確かめるため）。ne の 6 は छ（「ある」と同じ字）なので入れない
_NE, _VI = r'\u0900-\u0963\u0966-\u097F', r'\w'
_JA_UNIT = '(?=人|つ|回|日|時|分|個|杯|枚|錠|本|年|か月|ヶ月|カ月|週|階|名|番|度|キロ|メートル|センチ|歳|冊|台|種類|か所|ヶ所|箇所|倍)'
NUMBER_WORDS = {
    'ne': {n: (w, rf'(?<![{_NE}]){w}(?![{_NE}])') for n, w in {1: 'एक', 2: 'दुई', 3: 'तीन', 4: 'चार', 5: 'पाँच', 7: 'सात', 8: 'आठ', 9: 'नौ', 10: 'दश', 12: 'बाह्र', 15: 'पन्ध्र', 20: 'बीस', 30: 'तीस'}.items()},
    'vi': {n: (w, rf'(?<!{_VI})(?<!(?<!lần )thứ )(?<!mươi )(?<!mười ){w}(?!{_VI}| mươi| trăm| nghìn| ngàn| triệu| tỷ)') for n, w in {2: 'hai', 3: 'ba', 4: 'bốn', 6: 'sáu', 7: 'bảy', 8: 'tám', 9: 'chín', 10: 'mười', 20: 'hai mươi', 30: 'ba mươi'}.items()},
    'ja': {n: (w, rf'(?<![一二三四五六七八九十百千第]){w}{_JA_UNIT}') for n, w in enumerate('〇一二三四五六七八九十') if n},
}
NUMBER_WORDS['vi'][5] = ('năm', rf'(?<!{_VI})(?<!(?<!lần )thứ )(?<!mươi )(?<!mười )(?<!mỗi )(?<!hàng )(?<!nhiều )(?<!một )năm(?!{_VI}| ngoái| nay| sau| trước| tới| qua| mới| \d| mươi| trăm| nghìn| ngàn| triệu| tỷ)')


def written(tl: str, source: str, y: str) -> tuple | None:
    """原文の数字（1 〜 2 けた）について、(数字で書いた訳, 言葉で書いた訳)。y がどちらでもない数を含むとき（落ちている・読めない）と、変えるところが無いときは None。"""
    import unicodedata
    shown = lambda n: '(?<![0-9०-९.,:])(?:%d|%s)(?![0-9०-९.,:])' % (n, str(n).translate(str.maketrans('0123456789', '०१२३४५६७८९')))
    good = bad = y
    for n in sorted({int(x) for x in re.findall(r'(?<![0-9.,:/-])[0-9]{1,2}(?![0-9.,:/-])', unicodedata.normalize('NFKC', source))}, reverse=True):
        w, at = NUMBER_WORDS[tl].get(n, (None, None))
        if re.search(shown(n), y):
            if w and (tl != 'ja' or re.search(shown(n) + _JA_UNIT, y)):
                bad = re.sub(shown(n) + (_JA_UNIT if tl == 'ja' else ''), w, bad, count=1)
        elif w and len(re.findall(at, y)) == 1:
            good = re.sub(at, str(n), good)
        else:
            return None
    return (good, y) if good != y else (y, bad) if bad != y else None


def worse(r: dict, ref: dict, kinds=('fatal', *WHO)) -> float:
    """致命の数と人のまちがいの数（WHO）が、それぞれ本番（ref）より多い分だけ引く点（2 つの見方の平均）。前のコードの点には WHO が無い。"""
    return FATAL * sum(max(0, r[f][k] - ref[f][k]) for f in r for k in kinds if k in r[f] and k in ref[f]) / len(r)


def unlearned(rows: list, gaps, h: dict, seed: int) -> list:
    """差が hard より小さい（まだ見分けられていない）対と、忘れないように残りの easy の割合。hard が None なら全部。"""
    if h.get('hard') is None:
        return rows
    rng = random.Random(seed)
    return [r for r, g in zip(rows, gaps) if (rng.random() < h['easy']) | bool(g < h['hard'])]


def adoption(P, h: dict, cc: dict, was: tuple, got: tuple, loss: float, held: int | None = None) -> tuple:
    """強化学習で学んだ重みを採るか → (採否, 見送りの理由)。was・got = 学習の前と後の (対の正解率, 取り置いた禁止・数字の対の正解率, 検証損失)、loss = 損失の上限を測る元、held = 取り置いた対の数。
    自分の訳を並べた対は「いまの訳」が誤なので、正解率は低くて当たり前で、人の訳での損失も上がりやすい → 下限は置かず、上限もゆるめる（訳の良し悪しは、すぐあとの採点で見る）。
    取り置きの正解率は初めから 98% ほどで上がりようがないので、「取り置きか損失が良くなったときだけ採る」も使わない（使うと、採点の前に学習が捨てられる）。
    学ばせた対の正解率か損失が良くなっていれば採る。"""
    own = h['rank'] is not None or h.get('helped') is not None or bool(h.get('hold'))
    up, least = (float({**RANK, **(h['rank'] or {})}['val_up']), 0.0) if own else (float(cc['max_val_loss_increase']), float(cc['min_pref_acc']))
    ok, why = P._cpo_adoption(was[0], got[0], was[1], got[1], loss, got[2], up, least, not own, n_holdout=held, holdout_tol_pairs=int(cc.get('holdout_drop_tolerance_pairs', 1)))
    if ok and own and not (got[0] > was[0] + 1e-9 or got[2] < loss - 1e-6):
        return False, '学ばせた対の正解率も検証損失も改善なし'
    return ok, why


def norm(t: str) -> str:
    import unicodedata
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', t or '')).strip()


def sha(t: str) -> str:
    return hashlib.sha256(norm(t).encode('utf-8')).hexdigest()


def who_items(dev: list) -> list:
    """人のまちがい（WHO）を数える日→ベの問題の番号。計画の who_rows（原文の SHA-256）にある文だけ。
    判定の試験の文と似ていないことを、試験の文を持つ担当が確かめた文なので、材料が変わって新しく入った問題は数えない。"""
    fn = read_plan().get('who_rows')
    if not fn:
        return []
    with open(os.path.join(ROOT, 'tools', fn), encoding='utf-8') as f:
        ok = set(f.read().split())
    return [i for i, x in enumerate(dev) if (x['sl'], x['tl']) == ('ja', 'vi') and sha(x['src']) in ok]


def unlike(dev: list, rows: list, least: float = NEAR, few: int = 8) -> list:
    """採点に使う問題の番号: rows（学習の行）のどの文とも、文字 3 つ組の重なり（Jaccard）が least より小さい問題（原文と訳のどちらの側でも見る）。
    残りが few 問より少ない方向は、点がぶれるので使わない。1 問も残らなければ全部を使う。"""
    def grams(t):
        t = re.sub(r'[\W_]+', '', norm(t)).lower()
        return {t[i:i + 3] for i in range(max(1, len(t) - 2))}
    size, have = [], {}
    for r in rows:
        for lang, t in ((r['src_lang'], r['source']), (r['tgt_lang'], r['target'])):
            g = grams(t)
            for x in g:
                have.setdefault((lang, x), []).append(len(size))
            size.append(len(g))
    out = []
    for i, d in enumerate(dev):
        for lang, t in ((d['sl'], d['src']), (d['tl'], d['ref'])):
            g = grams(t)
            both = collections.Counter(k for x in g for k in have.get((lang, x), ()))
            if any(n >= least * (len(g) + size[k] - n) for k, n in both.items()):
                break
        else:
            out.append(i)
    kind = lambda i: (dev[i]['set'], dev[i]['sl'], dev[i]['tl'])
    left = collections.Counter(map(kind, out))
    return [i for i in out if left[kind(i)] >= few] or list(range(len(dev)))


def forgotten(rows: list, gap, cap: int, least: float) -> list:
    """損失の差 gap が least 以上の行を、差の大きい順に cap 行まで。方向が偏らないよう 1 行ずつ取る（パイプラインの _forgotten_rows と同じ選び方）。"""
    by = {}
    for i, r in enumerate(rows):
        if gap[i] >= least:
            by.setdefault((r['src_lang'], r['tgt_lang']), []).append((float(gap[i]), i))
    qs = [sorted(v, reverse=True) for _, v in sorted(by.items())]
    return [rows[q[j][1]] for j in range(max(map(len, qs), default=0)) for q in qs if j < len(q)][:cap]


def main(argv: list) -> int:
    if not argv:
        return supervise()
    global LANES, LENGTH
    run = next(r for r in read_plan()['runs'] if r['id'] == argv[1])
    run.update(json.loads(os.environ.get('TPU_TEST') or '{}'))  # 手元の試験で小さくするとき
    LANES, LENGTH = int(run.get('lanes', LANES)), int(run.get('length', LENGTH))
    prepare()
    run = resolve(run)
    import lab_share
    if lab_share.share():
        run = {**run, 'variants': lab_share.mine(run['variants'])}
        log(f"台 {os.environ['TPU_SHARE']}: この台の条件 {[v['name'] for v in run['variants']]}")
        if not run['variants']:  # この台の分が無い run は、空の点を残して次へ（ほかの台が待てるように）
            os.makedirs(os.path.join(OUT, run['id']), exist_ok=True)
            with open(os.path.join(OUT, run['id'], 'result.json'), 'w', encoding='utf-8') as f:
                json.dump({'run': run, 'result': {}}, f, ensure_ascii=False)
            return 0
    fetch_wanted(run)
    s = Session(run)
    s.regrade() if run.get('regrade') else s.go()
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
