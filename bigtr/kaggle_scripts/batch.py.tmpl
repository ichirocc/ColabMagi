# 高精度で訳す: まとめ訳（アプリが作った本文。訳して終わる。待ち受けなし。入口も開かない）
# 用件は REQ_B64（UTF-8 の行を改行でつないで base64 にした物）。鍵はここに入れない。出力に会話の文は書かない（返事のファイルを除く）。
import atexit, base64, json, os, shutil, signal, subprocess, sys, time
T0 = time.time()
REQ_B64 = "@@REQ_B64@@"
ECHO, REF, MAX_MIN, JOB, ONLINE = @@ECHO@@, "@@REF@@", @@MAX_MIN@@, "@@JOB@@", @@ONLINE@@
AGAIN = 0                                     # 確かめ用（アプリは触らない）: 1 なら、同じ機械でもう 1 度立ち上げて訳し、立ち上がりの差を again/ に残す
LOCAL = os.environ.get("MAGI_LOCAL_SRC")      # 机上の試験のときだけ: 手元の写しを使う（Kaggle では無い）
OUT, SRC = os.environ.get("MAGI_OUT") or "/kaggle/working", LOCAL or "/tmp/magi_src"
TMP = os.environ.get("MAGI_TMP") or "/tmp"
REQ, ENV = os.path.join(TMP, "requests.jsonl"), None      # ENV = エンジンを置く場所（つなぐときに決める）
state = {"job": JOB, "t0": int(T0), "echo": ECHO, "ref": REF}


def mark(stage, **more):                      # どこまで進んだかを出力に残す（途中で止まっても、どの段かが分かる）
    state.update(stage=stage, at=round(time.time() - T0, 1), **more)
    json.dump(state, open(OUT + "/job.json", "w"))


def tidy():                                   # 出力の置き場に置いたエンジンを消す（残すと、Kaggle が約 10 GB を出力として保存してしまう）
    if ENV and os.path.dirname(ENV) == OUT.rstrip("/"):
        shutil.rmtree(ENV, ignore_errors=True)


atexit.register(tidy)                         # どんな終わり方でも消す（途中の失敗、思わぬ例外でも）
try:
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))   # 機械が止められるときも、消してから終わる
except Exception:
    pass
mark("source")


def source():                                # この保管庫の決めた版を取ってくる（切れたら 3 回まで）
    for turn in range(0 if LOCAL else 3):
        if subprocess.run("rm -rf /tmp/magi_src && git init -q /tmp/magi_src && cd /tmp/magi_src && git fetch -q --depth 1 https://github.com/ichirocc/ColabMagi %s && git checkout -q FETCH_HEAD" % REF, shell=True).returncode == 0:
            return True
        time.sleep(3)
    return bool(LOCAL)


if not source():
    mark("failed", why="source")
    raise SystemExit(0)                       # 失敗の理由は job.json に書いた。出力が必ず読めるように、スクリプトは普通に終える
open(REQ, "wb").write(base64.b64decode(REQ_B64))
sys.path.insert(0, SRC + "/bigtr")
try:                                          # 元からある機械のようすを先に書く（エンジンをつなぐ所で止まっても、手がかりが残る。会話の文は入らない）
    import kaggle_batch
    json.dump(dict(kaggle_batch.diag(), job=JOB), open(OUT + "/diag0.json", "w"))
except Exception:
    pass
env = dict(os.environ, MAGI_MAX_MIN=str(MAX_MIN), MAGI_STORE=os.environ.get("MAGI_STORE") or "/kaggle/input/*/models/{id}", MAGI_T0=str(T0), MAGI_JOB=JOB, MAGI_HARD_EXIT="1",
           VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",     # エンジンが利用のようすを外へ送らないようにする（通信を待たない）
           VLLM_ENABLE_STARTUP_PLAN="1")                  # エンジンが測った記憶の割り当てを控える（控えが残っていれば、次の立ち上げで測り直さない）
py, warm = sys.executable, None
if ECHO:
    env["MAGI_ECHO"] = "1"
else:
    mark("engine")
    import kaggle_env
    # 置き場は出力の置き場の下（実測: /tmp だとつなぐのに 45 秒、ここだと 23 秒）。空きが足りなければ /tmp
    ENV, in_out = kaggle_env.pick_env(OUT, TMP, float(os.environ.get("MAGI_ENV_GB") or 13))
    r = kaggle_env.install(ENV, os.environ.get("MAGI_ENGINE_STORE") or "/kaggle/input/*/engine", online=ONLINE)
    r["at"], r["place"] = round(time.time() - T0, 1), "out" if in_out else "tmp"
    json.dump(r, open(OUT + "/engine.json", "w"))
    if not r["ok"]:
        mark("failed", why="engine")
        raise SystemExit(0)
    py = r["py"]
    # 重みを読む作業（別のプロセス）は、エンジンを読み終えてから始める。保管場所から読む速さは合計で頭打ちなので、先に要る物から読む。
    # エンジンが立ち上がる間（部品の読み込み、GPU の用意）に、重みがメモリに載っていく
    warm = subprocess.Popen([sys.executable, SRC + "/bigtr/engine_offline.py", "warm", REQ, OUT + "/warm.json"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    env["MAGI_WARM"] = "0"


def batch(out, left_s):
    """訳すプロセスを 1 回動かす。記録は頭と末尾だけ残す（立ち上がりの段ごとの時刻は頭に、失敗の理由は末尾に出る）。失敗の理由か None を返す。"""
    os.makedirs(out, exist_ok=True)
    log = open(out + "/batch_log.txt", "wb")  # エンジンの記録（要求の中身は記録されない設定）。思わぬ失敗の手がかり
    p = subprocess.Popen([py, SRC + "/bigtr/kaggle_batch.py", REQ, out + "/replies.jsonl"],
                         env=dict(env, MAGI_MAX_MIN=str(max(1, int(left_s // 60))), MAGI_LOG=out + "/batch_log.txt"),   # MAGI_LOG = 記憶不足の見分けに使う記録の場所
                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        why = None if p.wait(timeout=left_s + 180) == 0 else "batch"
    except subprocess.TimeoutExpired:
        why = "time"
    try:
        os.killpg(p.pid, signal.SIGKILL)      # 残ったプロセスを止める（GPU の時間を使わせない）
    except Exception:
        pass
    log.close()
    try:
        whole = open(out + "/batch_log.txt", "rb").read()
        if len(whole) > 60000:
            open(out + "/batch_log.txt", "wb").write(whole[:30000] + b"\n...\n" + whole[-30000:])
    except Exception:
        pass
    try:
        print(open(out + "/times.json").read()[:2000])      # 数だけ（会話の文は出さない）
    except Exception:
        why = why or "batch"
    return why


mark("batch")
why = batch(OUT, MAX_MIN * 60)
left = MAX_MIN * 60 - (time.time() - T0)
if AGAIN and not ECHO and not why and left > 240:           # 確かめ用の 2 度目。作り置きとメモリの中身が残った状態での立ち上がりを測る
    mark("again")
    state["again"] = batch(OUT + "/again", left) or "done"
try:
    warm.kill()
except Exception:
    pass
t = time.time()
tidy()
state["tidy_s"] = round(time.time() - t, 1)
if why:
    mark("failed", why=why)
else:
    mark("done")
