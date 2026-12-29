"""アプリが Kaggle の公式 API でまとめ訳を動かすときの形（手本）。python3 bigtr/test_kaggle_job.py
呼び方は Kaggle 公式のクライアント（kagglesdk 0.1.40 / kaggle 2.2.6）の中身から読んだ。どれも https://www.kaggle.com に対して。
認証は 利用者名と鍵の Basic（新しい形の鍵は Authorization: Bearer）。
  置いて動かす   POST /api/v1/kernels/push            本文 = push_body(...)
  状態を見る     GET  /api/v1/kernels/status?userName=U&kernelSlug=S   → status: QUEUED / RUNNING / COMPLETE / ERROR / CANCEL_…
  出力を受け取る GET  /api/v1/kernels/output/download/U/S/replies.jsonl  （転送されるので、転送先を追う）
  GPU の残り     GET  /api/v1/kernels/quota
用件は、非公開のスクリプトの本文に入れて渡す（会話の文は公開の場所を通らない）。鍵はこの本文に入れない。"""
import json

REF = 'claude/project-thread-uc34lk'
SLUG = 'magi-bigtr-batch'
T4X2 = 'NvidiaTeslaT4'           # 公式クライアントの説明で「GPU T4 x2」


def script(lines, echo=False, ref=REF, max_min=60):
    """Kaggle で動かすスクリプトの本文。lines = 用件の行（1 行目が prepare）。"""
    return '''# 高精度で訳す: まとめ訳（自動で作られた本文。訳して終わる。待ち受けなし）
import json, os, subprocess, sys, time
T0 = time.time()
REQ = json.loads(%s)
ECHO, REF, MAX_MIN = %r, %r, %r
SRC = "/tmp/magi_src"
subprocess.run("git init -q %%s && cd %%s && git fetch -q --depth 1 https://github.com/ichirocc/ColabMagi %%s && git checkout -q FETCH_HEAD" %% (SRC, SRC, REF), shell=True, check=True)
open("/tmp/requests.jsonl", "w", encoding="utf-8").write("\\n".join(REQ))
env = dict(os.environ, MAGI_MAX_MIN=str(MAX_MIN), MAGI_STORE="/kaggle/input/*/models/{id}", MAGI_T0=str(T0))
py = sys.executable
if ECHO:
    env["MAGI_ECHO"] = "1"
else:
    sys.path.insert(0, SRC + "/bigtr"); import kaggle_env
    r = kaggle_env.install("/tmp/magi_env", "/kaggle/input/*/engine")
    json.dump(r, open("/kaggle/working/engine.json", "w"))
    if not r["ok"]: raise SystemExit("engine")
    py = r["py"]
p = subprocess.run([py, SRC + "/bigtr/kaggle_batch.py", "/tmp/requests.jsonl", "/kaggle/working/replies.jsonl"], env=env, capture_output=True, text=True)
open("/kaggle/working/batch_log.txt", "w").write((p.stderr or "")[-6000:])
print((p.stdout or "").strip().split("\\n")[-1])          # 数だけ（会話の文は出さない）
''' % (repr(json.dumps(list(lines), ensure_ascii=False)), bool(echo), ref, int(max_min))


def push_body(user, lines, echo=False, stores=(), slug=SLUG, ref=REF, max_min=60):
    """POST /api/v1/kernels/push の本文。stores = しまった物（モデル、エンジン）のノートブック名 'user/slug' の並び。"""
    b = {'slug': '%s/%s' % (user, slug), 'newTitle': slug, 'text': script(lines, echo, ref, max_min), 'language': 'python',
         'kernelType': 'script', 'isPrivate': True, 'enableInternet': True, 'sessionTimeoutSeconds': int(max_min) * 60 + 600}
    if not echo:
        b['machineShape'] = T4X2
        b['kernelDataSources'] = list(stores)
    return b


def sample_lines(model='echo'):
    """試し用の用件（作り物の例文だけ）。"""
    S = [('ja', 'ne', '明日の朝は九時に来てください。'), ('ja', 'vi', '昼ごはんは食べましたか。'), ('ne', 'ja', 'म भोलि बिहान आउँछु।'), ('vi', 'ja', 'Tôi hơi mệt một chút.')]
    rows = [{'path': '/cmd', 'body': {'req': 'p', 'cmd': 'prepare', 'args': {'model': model}, 'by': 'user'}}] + \
           [{'path': '/translate', 'body': {'id': 's%d' % i, 'src': s, 'tgt': t, 'text': x}} for i, (s, t, x) in enumerate(S)]
    return [json.dumps(r, ensure_ascii=False) for r in rows]
