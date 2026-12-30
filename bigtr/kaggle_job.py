"""アプリが Kaggle の公式 API で動かす物の形（手本）。python3 bigtr/test_kaggle_job.py
本文のひな形は bigtr/kaggle_scripts/*.tmpl。アプリはこのひな形を持ち、@@名前@@ の所だけを埋めて送る:
  batch.py.tmpl  … まとめ訳（何度も動かす）。@@REQ_B64@@ = 用件の行を改行でつないだ UTF-8 を base64 にした物（引用符の心配が要らない）
                   @@ECHO@@ = True / False、@@REF@@ = この保管庫のどの版を使うか、@@MAX_MIN@@ = 上限の分、
                   @@JOB@@ = アプリが決める用件の番号（出力の job.json と times.json に同じ物が入る = 別の回の出力と取り違えない）、
                   @@ONLINE@@ = しまったエンジンが使えないとき通信で入れ直すか（既定 False = GPU の時間を準備に使わず、すぐ終わる）
  engine.py.tmpl … エンジンをしまう（1 回だけ、CPU）      model.py.tmpl … 利用者が選んだモデルをしまう（1 回だけ、CPU）
  dry.py.tmpl    … GPU を使わない下見（測定用）
呼び方は bigtr/kaggle_api.py（公式クライアント kagglesdk 0.1.40 / kaggle 2.2.6 の中身から読み、本物の Kaggle で確かめた）。
用件は非公開のスクリプトの本文に入る（会話の文は公開の場所を通らない）。鍵は本文に入れない。"""
import base64, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
REF = 'claude/project-thread-uc34lk'
SLUG = 'magi-bigtr-batch'            # まとめ訳
ENGINE = 'magi-bigtr-engine'         # しまったエンジン
MODEL = 'magi-bigtr-model-'          # + モデルの id = しまったモデル
T4X2 = 'NvidiaTeslaT4'               # 公式クライアントの説明で「GPU T4 x2」（P100 は廃止され、既定の GPU がこれ）
ID_OK = re.compile(r'^[A-Za-z0-9._-]{1,64}$')


def fill(name, **kv):
    """ひな形の @@名前@@ を埋める。埋め残しがあれば失敗にする。"""
    t = open(os.path.join(HERE, 'kaggle_scripts', name + '.py.tmpl'), encoding='utf-8').read()
    for k, v in kv.items():
        t = t.replace('@@%s@@' % k, str(v))
    assert '@@' not in t, re.findall(r'@@\w+@@', t)
    return t


def b64(lines):
    return base64.b64encode('\n'.join(lines).encode('utf-8')).decode('ascii')


def _ok(**kv):
    for k, v in kv.items():
        assert ID_OK.match(str(v)) or (k == 'ref' and re.match(r'^[A-Za-z0-9._/-]{1,100}$', str(v))), (k, v)


def script(lines, echo=False, ref=REF, max_min=60, job='j0', online=False, again=False, env=None):
    """まとめ訳の本文。lines = 用件の行（1 行目が prepare）。again は確かめ用（同じ機械で 2 度立ち上げて差を測る。アプリは使わない）。
    env も確かめ用（アプリは使わない）: 本文の頭で環境変数を足す（名前と値は英数字と記号 . _ - だけ）。"""
    _ok(ref=ref, job=job)
    text = fill('batch', REQ_B64=b64(list(lines)), ECHO=bool(echo), REF=ref, MAX_MIN=int(max_min), JOB=job, ONLINE=bool(online))
    if again:
        assert text.count('\nAGAIN = 0 ') == 1
        text = text.replace('\nAGAIN = 0 ', '\nAGAIN = 1 ')
    if env:
        _ok(**{k: v for k, v in env.items()}); _ok(**{'k%d' % i: k for i, k in enumerate(env)})
        assert text.count('\nT0 = time.time()\n') == 1
        text = text.replace('\nT0 = time.time()\n', '\nT0 = time.time()\nos.environ.update(%s)\n' % json.dumps({k: str(v) for k, v in sorted(env.items())}))
    return text


def model_slug(model):
    return MODEL + re.sub(r'[^a-z0-9]+', '-', model.lower()).strip('-')


def _body(user, slug, text, minutes, gpu=False, stores=(), no_run=False):
    b = {'slug': '%s/%s' % (user, slug), 'newTitle': slug, 'text': text, 'language': 'python', 'kernelType': 'script',
         'isPrivate': True, 'enableInternet': True, 'sessionTimeoutSeconds': int(minutes) * 60}
    if gpu:
        b.update(enableGpu=True, machineShape=T4X2)
    if stores:
        b['kernelDataSources'] = list(stores)
    if no_run:
        b['kernelExecutionType'] = 'QUICK_SAVE'       # 公式クライアントの --no-run と同じ指定。実測（2026-12-30、CPU）では機械が動き出して error で終わった = 動かさずに置く方法にはならない。GPU 付きでは使わない
    return b


def push_body(user, lines, echo=False, stores=(), slug=SLUG, ref=REF, max_min=60, job='j0', online=False, no_run=False, again=False, gpu=None, env=None):
    """まとめ訳を置いて動かす本文。stores = しまった物（モデル、エンジン）の名前 'user/slug' の並び。試し（echo）は GPU も stores も付けない。
    gpu=False は確かめ用: 本番の本文を GPU なしの機械で動かす（エンジンをつなぐ所までを、GPU の時間を使わずに見る）。"""
    return _body(user, slug, script(lines, echo, ref, max_min, job, online, again, env), int(max_min) + 10, gpu=(not echo) if gpu is None else bool(gpu),
                 stores=() if echo else stores, no_run=no_run)


def batch_body(user, lines, model, ref=REF, max_min=15, job='j0', slug=SLUG, no_run=False, again=False):
    """本番のまとめ訳: しまったエンジンと、利用者が選んだモデルをつないで、T4 の 2 枚で動かす。"""
    return push_body(user, lines, stores=['%s/%s' % (user, ENGINE), '%s/%s' % (user, model_slug(model))], slug=slug, ref=ref,
                     max_min=max_min, job=job, no_run=no_run, again=again)


def engine_body(user, ref=REF, job='j0', slug=ENGINE):
    _ok(ref=ref, job=job)
    return _body(user, slug, fill('engine', REF=ref, JOB=job), 45)


def model_body(user, model, ref=REF, job='j0'):
    _ok(ref=ref, job=job, model=model)
    return _body(user, model_slug(model), fill('model', MODEL=model, REF=ref, JOB=job), 90)


def dry_body(user, mode='install', ref=REF, job='j0', slug='magi-bigtr-check', stores=None):
    _ok(ref=ref, job=job, mode=mode)
    return _body(user, slug, fill('dry', MODE=mode, REF=ref, JOB=job), 30, stores=['%s/%s' % (user, ENGINE)] if stores is None else stores)


def max_min_for(n):
    """文の数から、上限の分を決める目安（思わぬ失敗のとき、GPU の時間を使い過ぎないための歯止め）。"""
    return max(10, min(60, 8 + n // 40))


def fixtures():
    """アプリの試験用の見本: 決まった入力と、そのときの「置く本文」。アプリが同じ入力から作った本文は、これと 1 字も違わないこと。
    python3 bigtr/kaggle_job.py fixtures > bigtr/kaggle_fixtures.json（ひな形を変えたら作り直す。試験が食い違いを見つける）"""
    user, ref, model = 'someone', 'a' * 40, 'Demo_Model.1'
    lines = sample_lines(model, 4)
    return {'about': 'bigtr/kaggle_job.py fixtures', 'cases': [
        {'name': 'batch', 'in': {'user': user, 'lines': lines, 'model': model, 'ref': ref, 'max_min': max_min_for(4), 'job': 'j-1'},
         'body': batch_body(user, lines, model, ref=ref, max_min=max_min_for(4), job='j-1')},
        {'name': 'echo', 'in': {'user': user, 'lines': lines, 'ref': ref, 'max_min': 10, 'job': 'j-2'},
         'body': push_body(user, lines, echo=True, ref=ref, max_min=10, job='j-2')},
        {'name': 'engine', 'in': {'user': user, 'ref': ref, 'job': 'j-3'}, 'body': engine_body(user, ref=ref, job='j-3')},
        {'name': 'model', 'in': {'user': user, 'model': model, 'ref': ref, 'job': 'j-4'}, 'body': model_body(user, model, ref=ref, job='j-4')}]}


def sample_lines(model='echo', n=4):
    """試し用の用件（作り物の例文だけ）。"""
    S = [('ja', 'ne', '明日の朝は九時に来てください。'), ('ja', 'vi', '昼ごはんは食べましたか。'), ('ne', 'ja', 'म भोलि बिहान आउँछु।'), ('vi', 'ja', 'Tôi hơi mệt một chút.')]
    rows = [{'path': '/cmd', 'body': {'req': 'p', 'cmd': 'prepare', 'args': {'model': model}, 'by': 'user'}}] + \
           [{'path': '/translate', 'body': {'id': 's%d' % i, 'src': S[i % 4][0], 'tgt': S[i % 4][1], 'text': S[i % 4][2] + ('' if i < 4 else ' %d' % i)}} for i in range(n)]
    return [json.dumps(r, ensure_ascii=False) for r in rows]


PROBE_JA_NE = ['おはようございます。', '今日は何曜日ですか。', '昼ごはんのあとに、この薬を一錠飲んでください。', '明日の午後三時から、二階の部屋で体操があります。',
               '足が痛いときは、我慢しないで、すぐに教えてください。', 'お風呂は月曜日と木曜日の午前中です。着替えを用意しておきます。',
               '昨日の夜はよく眠れましたか。途中で目が覚めましたか。', '熱は三十七度五分でした。少し高いので、夕方にもう一度測ります。',
               '水分をしっかりとってください。お茶と水のどちらがいいですか。', '来週の火曜日に、家族の方が面会に来る予定です。',
               'トイレに行きたいときは、このボタンを押して呼んでください。一人で立たないでください。', '食事は半分くらい残していました。食欲がないようです。',
               '血圧は上が百三十、下が八十でした。', '窓を開けてもいいですか。少し暑いです。', '眼鏡が見つかりません。一緒に探してもらえますか。',
               'この書類に名前を書いて、明日の朝までに事務所へ出してください。', '寒くないですか。毛布をもう一枚持ってきましょうか。',
               '先生は今日は休みなので、明日の午前中に診てもらいます。', 'ゆっくりで大丈夫です。', '転ばないように、手すりにつかまって歩いてください。',
               '今朝は少しめまいがすると言っていたので、午前中は部屋で休んでもらい、昼ごはんのあとにもう一度ようすを見ます。',
               '薬は朝と夜の二回です。昼は飲みません。飲み忘れたときは、二回分を一度に飲まないでください。']
PROBE_JA_VI = ['明日は仕事が休みです。', 'この道をまっすぐ行って、二つ目の角を右に曲がってください。', '駅まで歩いて十五分くらいかかります。',
               '会議は十時に始まります。遅れないでください。', '手を洗ってから、食事の準備を手伝ってください。', '何か困ったことがあれば、いつでも言ってください。']
PROBE_NE_JA = ['म आज अलि थाकेको छु।', 'औषधि कति बजे खाने हो?', 'मलाई टाउको दुखेको छ, पानी दिनुहोस्।', 'भोलि बिहान नौ बजे भेटौँला।']
PROBE_VI_JA = ['Hôm nay tôi hơi mệt.', 'Mấy giờ thì uống thuốc ạ?', 'Tôi bị đau đầu, cho tôi xin một cốc nước.', 'Ngày mai tôi nghỉ làm.']


def probe_lines(model, edges=True):
    """GPU の確かめ用の用件（作り物の文だけ。長さと向きをばらけさせる）。edges = 思わぬ入力も混ぜる:
    空の文、空白だけ、長すぎる文、長いが入る文、同じ文を別の番号で 2 つ、同じ番号で同じ文を 2 度、知らない言語、記号と改行、数字と単位。"""
    rows = [('n%02d' % i, 'ja', 'ne', t) for i, t in enumerate(PROBE_JA_NE)] + [('v%02d' % i, 'ja', 'vi', t) for i, t in enumerate(PROBE_JA_VI)] + \
           [('a%02d' % i, 'ne', 'ja', t) for i, t in enumerate(PROBE_NE_JA)] + [('b%02d' % i, 'vi', 'ja', t) for i, t in enumerate(PROBE_VI_JA)]
    if edges:
        fit = '。'.join(PROBE_JA_NE[2:8])                       # 約 190 字: 長いが入る
        rows += [('e-empty', 'ja', 'ne', ''), ('e-space', 'ja', 'ne', '   '), ('e-long', 'ja', 'ne', '。'.join(PROBE_JA_NE) * 4),
                 ('e-fit', 'ja', 'ne', fit), ('e-dup-a', 'ja', 'ne', PROBE_JA_NE[4]), ('e-dup-b', 'ja', 'ne', PROBE_JA_NE[4]),
                 ('e-same', 'ja', 'vi', PROBE_JA_VI[2]), ('e-same', 'ja', 'vi', PROBE_JA_VI[2]), ('e-lang', 'xx', 'ne', PROBE_JA_NE[1]),
                 ('e-sym', 'ja', 'ne', '「はい」と言って、\n"OK" \\ 100% (笑) 😀 と書きました。'), ('e-num', 'ja', 'ne', '午後3時に2錠、熱は37.5度、体重は48.2kgでした。')]
    return [json.dumps({'path': '/cmd', 'body': {'req': 'p', 'cmd': 'prepare', 'args': {'model': model}, 'by': 'user'}}, ensure_ascii=False)] + \
           [json.dumps({'path': '/translate', 'body': {'id': i, 'src': s, 'tgt': t, 'text': x}}, ensure_ascii=False) for i, s, t, x in rows]


# ---- 前後を比べる用件（作り物の文だけ）: 指示に足す決まり（no_add / no_you）と、前の文（参考）が訳をどう変えるか ----
# S = 日本語への訳で「あなた」が足されやすい文（元の文に相手を指す語がある物と、動詞の形だけの物）
AB_TO_JA = [('ne', 'तपाईंले खाना खानुभयो?'), ('ne', 'खाना खानुभयो?'), ('ne', 'आज तपाईंलाई कस्तो छ?'), ('ne', 'औषधि खानुभयो कि खानुभएन?'),
            ('ne', 'भोलि बिहान फेरि आउनुहोस्।'), ('ne', 'तपाईंको टाउको अझै दुख्छ?'),
            ('vi', 'Anh ăn cơm chưa?'), ('vi', 'Hôm nay chị thấy trong người thế nào?'), ('vi', 'Bác uống thuốc chưa ạ?'),
            ('vi', 'Ngày mai em đến lúc mấy giờ?'), ('vi', 'Chị có đau ở đâu không?'), ('vi', 'Anh ngủ có ngon không?')]
# A = 主語を言っていない日本語（ネパール語とベトナム語へ）
AB_NO_SUBJECT = ['昨日は病院に行きました。', 'もう帰りました。', '来週また来ます。', '熱が下がりました。', 'よく眠れましたか。', '手伝いましょうか。']
# H = 前の文があれば、だれの話かが決まる文（src, tgt, 文, 前の文の並び）。8 番は関係のない前の文、9 番は長い前の文（付けても訳が変わらないこと）
AB_HISTORY = [
    ('ja', 'ne', '今朝は何も食べていません。', [('ja', '母は昨日から熱があります。', 'ne', 'आमालाई हिजोदेखि ज्वरो आएको छ।')]),
    ('ja', 'ne', 'もうすぐ来ます。', [('ja', '先生は今どこですか。', 'ne', 'डाक्टर अहिले कहाँ हुनुहुन्छ?')]),
    ('ja', 'ne', '何時に帰りますか。', [('ne', 'मेरो छोरा स्कुल गएको छ।', 'ja', '息子は学校に行っています。')]),
    ('ja', 'vi', '昨日から歩けません。', [('ja', '父は足が痛いと言っています。', 'vi', 'Bố tôi nói là bị đau chân.')]),
    ('ja', 'vi', '薬は飲みましたか。', [('vi', 'Con gái tôi bị sốt từ tối qua.', 'ja', '娘は昨日の夜から熱があります。')]),
    ('ne', 'ja', 'हिजोभन्दा राम्रो छ, तर अझै खाना खान सक्नुहुन्न।', [('ja', 'お父さんの具合はどうですか。', 'ne', 'बुवाको स्वास्थ्य कस्तो छ?')]),
    ('vi', 'ja', 'Không, mai mới đến.', [('ja', 'お母さんは今日来ますか。', 'vi', 'Hôm nay mẹ chị có đến không?')]),
    ('ja', 'ne', 'この薬は食後に飲んでください。', [('ja', '今日は良い天気ですね。', 'ne', 'आज मौसम राम्रो छ।')]),
    ('ja', 'vi', '明日の午後にもう一度来てください。', [
        ('ja', '昨日の夜はよく眠れましたか。途中で何回目が覚めましたか。', 'vi', 'Đêm qua bác ngủ có ngon không? Giữa chừng bác thức giấc mấy lần?'),
        ('vi', 'Tôi thức giấc hai lần vì đau lưng.', 'ja', '腰が痛くて二回目が覚めました。'),
        ('ja', 'それでは、今日は湿布を貼って、夕方にもう一度ようすを見ましょう。', 'vi', 'Vậy thì hôm nay mình dán cao dán, rồi chiều tối xem lại tình hình một lần nữa nhé.')])]


def ab_lines(model):
    """前後を比べる用件。番号の末尾が形: -b そのまま / -a 決まり no_add / -y 決まり no_you / -h 前の文つき / -ha 前の文と no_add。"""
    rows = []
    for i, (src, text) in enumerate(AB_TO_JA, 1):
        rows += [('s%02d-b' % i, src, 'ja', text, None, None), ('s%02d-a' % i, src, 'ja', text, None, ['no_add']), ('s%02d-y' % i, src, 'ja', text, None, ['no_you'])]
    for i, text in enumerate(AB_NO_SUBJECT, 1):
        for tag, tgt in (('n', 'ne'), ('v', 'vi')):
            rows += [('a%02d%s-b' % (i, tag), 'ja', tgt, text, None, None), ('a%02d%s-a' % (i, tag), 'ja', tgt, text, None, ['no_add'])]
    for i, (src, tgt, text, hist) in enumerate(AB_HISTORY, 1):
        h = [{'src': a, 'text': x, 'tgt': b, 'out': o} for a, x, b, o in hist]
        rows += [('h%02d-b' % i, src, tgt, text, None, None), ('h%02d-h' % i, src, tgt, text, h, None), ('h%02d-ha' % i, src, tgt, text, h, ['no_add'])]
    out = [json.dumps({'path': '/cmd', 'body': {'req': 'p', 'cmd': 'prepare', 'args': {'model': model}, 'by': 'user'}}, ensure_ascii=False)]
    for i, src, tgt, text, hist, rules in rows:
        body = {'id': i, 'src': src, 'tgt': tgt, 'text': text}
        if hist:
            body['history'] = hist
        if rules is not None:
            body['options'] = {'rules': rules}
        out.append(json.dumps({'path': '/translate', 'body': body}, ensure_ascii=False))
    return out


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['fixtures']:
        print(json.dumps(fixtures(), ensure_ascii=False, indent=1))
