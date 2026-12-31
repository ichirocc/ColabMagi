"""日本語に人が書かれていないのに、ベトナム語の訳に「私」（tôi）がある行を直す。

  python runner/own_subject.py <材料のフォルダ>     直す行の数をファイルごとに表示する（書き換えない。文は表示しない）

元のモデルには、主語の無い日本語の訳に tôi を足す癖があり、そういう行を学ばせると、その癖が残る。1 行を次の 2 行に分け、「私は」があれば tôi、無ければ人を足さない、と教える。
  - 日本語に「私は」を足し、訳はそのままにした行
  - 日本語はそのままで、訳から tôi を外した行（外しても意味が変わらない形のときだけ）
話し手だと分かる手がかり（頼み・希望・気持ち・自分がこれからすること・申し出）のある行は、tôi が正しいので変えない。どちらの形にも直せない行は外す。
"""
from __future__ import annotations

import collections
import glob
import gzip
import json
import os
import re
import sys

KEEP = ('human_phrases_own_who.jsonl',)  # 誰のことかを 1 行ずつ決めて書いた材料。計画が sha で固定しているので変えない

ME = re.compile(r'(?<!\w)(?:chúng tôi|tôi)(?!\w)', re.I)
OTHER = re.compile(r'(?<!\w)(?:bạn|anh|chị|ông|bà|(?<!sô )cô(?! la)|chú(?! ý)|bác(?! sĩ)|họ(?! hàng)|cụ(?! thể)|em|cháu|cậu|ngài|quý khách|chúng ta|mọi người|(?<!giật )(?<!một )mình|ta|người ta)(?!\w)', re.I)
OFFER = re.compile(r'(?<!\w)(?:nhé|để tôi|để chúng tôi|xin|nhỉ|ạ)(?!\w)', re.I)
# 日本語に人が出てくるか（出てくれば、この決まりでは触らない）。先に、人でない言葉を除く
THING = re.compile(r'調子|様子|帽子|椅子|玉子|菓子|餃子|障子|冊子|扇子|梯子|獅子|親子丼|子宮|利子|電子|原子|種子|格子|硝子|拍子|夕方|明け方|方法|方向|方面|両方|片方|地方|処方|漢方|四方|仕方|味方|見方|やり方|使い方|食べ方|飲み方|作り方|書き方|読み方|歩き方|話し方|[のたい]方が|人工|人気|人参|人形|人数|一人|二人|大人|のうちに|ないうちに|君が代|大丈夫|丈夫|工夫|たくさん|はさん|親指|親知らず|親切|親し|人差し指|よだれ|ただれ|個人的|人恋し|人ごみ|人込み|人前|無人|満員|定員|人員|委員会|分子|団子|辛子|茄子|柚子|杓子|方針|水様|同様|模様|仕様|様式|多様|さまざま|疲れさま|苦労さま|さまで|おじや|おじぎ|[りちみきえべせてけしげめね]方(?!々)')
PERSON = re.compile(r'私|わたし|あたし|僕|ぼく|俺|おれ|自分|我々|我が|われわれ|わが(?=[国家社身子])|おら(?!れ)|奴|(?<!お)やつ|パパ|ママ|おかん|おとん|おふくろ|おやじ|家内|旦那|うち(?=[のもはに、])|あなた|お前|君|彼|さん|さま|様|ちゃん|くん|方|人|者|員|職員|スタッフ|先生|医師|看護|警察|家族|息子|娘|母|父|兄|弟|姉|妹|夫|妻|孫|甥|姪|婿|嫁|いとこ|親|おば|おじ|祖|婆|爺|みんな|皆|誰|だれ|子|友|客|本人|社長|上司|ヘルパー|リーダー|師長|主任|先輩|後輩|同僚|担当')
CLUE = re.compile(
    r'(?:[うくすつぬむるぐぶ]な|なさい)(?:よ)?[。！!]|'  # 命令・禁止
        r'(?<![冷重眠煙])(?<!ばっ)(?<!ぐっ)た[いく](?:です|の|な|と|けど|が|から|ので|て|ない|[。！]|$)|ほし[いくか]|欲し[いくか]'  # 希望
    r'|ください|下さい|ませんか|ましょう|もらえ|もらい|もらっ|[ておご]いただ|いただき|いただけ[まなるれ]|(?<!ぶ)くれ(?:る|ます|ません|まし|た|て|ない|れば)|お願い|おねが|頼|頂|[？?]|ですか|ますか|かな[。あぁ]|かしら|だろう|でしょう|っけ'  # 頼み・問い
    r'|好き|嫌い|きらい|怖|こわい|心配|不安|うれし|嬉し|悲し|寂し|さびし|さみし|楽しみ|楽しい|困|助かり|すみません|ごめん|申し訳|ありがと|恥ずかし|悔|感謝|おめでと|信じ|思[いうっえわ]|つもり|気がする|気に入|分か[らりる]|わか[らりる]|知ら[なず]|知り|覚えて|約束'  # 気持ち・考え
    r'|今から|いまから|これから|すぐに?行|てあげ|てき(?:ます|た|ました)|ておき|とき?ます|てみ|に行きます|に行く(?:。|よ|ね|$)|に来(?:ました|た)(?:。|$)|しますね|ますね|ますよ|ます！|なきゃ|なくちゃ|なければ|ないと|いけない|よう(?:と|か|よ|。|ね|！)|[おこそとのもろごぞどぼ]う(?:と|か|よ|。|ね|！|$)')  # 自分がこれからすること
QUOTE = re.compile(r'[「」『』""“”"]')
END = r'(?:よ|ね|の|んです|んだ|のです|けど|が|から|し|わ|ぞ|さ|なあ?|んだよ|んだけど|からね|よね|んですよ|んですけど)?[。！!…]*$'
PAST = re.compile(rf'(?:た|(?<![うくすつぬむるぐぶいただな])んだ|[泳脱注防継急騒嗅剥]いだ){END}|(?:でした|ました)')
GOING = re.compile(r'(?:[てで]い(?:る|ます|ない|ません)|(?<![立育捨当慌建])て(?:る|ます|ない|ません)|んで(?:る|ます|ない|ません)|てるところ|ているところ)(?:んです|のです|です|んだ|ん|の|よ|ね|けど|けどね|から|ので|が|し)*[。！!…]*$')
STILL = re.compile(r'(?:[いなのんうた]|[一-龥ァ-ヶー]|[一-龥]き)(?:です|だ)(?:よ|ね|けど|から|が)*[。！!…]*$|[いん](?:です)?(?:よ|ね|けど|から|が)*[。！!…]*$')  # 〜いです・〜ません・〜ないで終わる文（することではなく、ようす）
BODY = re.compile(r'(?<!\w)(?:người|tay|chân|mắt|bụng|mặt|miệng|lưng|đầu|cổ|họng|răng|tai|mũi|da|tóc|tim|phổi|thận|gan|dạ dày|mông|gối|bàn chân|bàn tay|ngón tay|ngón chân|vai|lưỡi|môi|xương|khớp|máu|huyết áp|giọng|sức khỏe|ngực|mí mắt|lợi|trán|cằm|má)$', re.I)
DONE = re.compile(r'^(?:chưa|không|(?:\w+\s+){0,3}(?:đã|đang|sẽ|vừa|mới|(?<!thiết )bị|được))(?!\w)|(?<!\w)(?:rồi|xong|mất|hết|nhầm|lỡ|quên)(?!\w)', re.I)  # 済んだ・まだ、の印
# tôi のすぐあとがこれなら、tôi を外しても命令に読めない（状態・気持ち・体のこと・時を表す言葉）
STATE = re.compile(r'(?:nên|cuối cùng|đáng lẽ|lẽ ra|gần như|hầu như|suýt|đã|đang|sẽ|vừa|mới|bị|được|chưa|không|chẳng|chả|cần|có|còn|thấy|hay|thường|chỉ|cũng|vẫn|phải|thích|biết|nhớ|sợ|đau|mệt|no|đói|khát|chán|buồn|vui|lo|quen|sống|ở|là|tưởng|nghĩ|tin|hiểu|ngại|hối hận|thất vọng|giật mình|ghét|yêu|dị ứng|say|sốt|ho|khó|quên|nhầm|lỡ|rất|hơi|quá|toàn|định|ngứa|chóng mặt|choáng|ngủ|run|mỏi|nhức|tê|sưng|ngạt|ớn|rét|lạnh|nóng|kiệt sức|phân vân|lười|bận|khỏe|yếu|ốm|cảm|béo|gầy|già|trẻ|cao|nặng|tên|sinh|làm (?:việc|ở|mất|rơi|đổ|vỡ)|nghiện|mê|tự hào|hài lòng|yên tâm|mong|muốn|xúc động|ngạc nhiên|bất ngờ|tiếc|trượt|đỗ|quý|hắt hơi|ngáp|nấc|ợ|đi ngoài|đánh rắm|nôn|cuống|hoảng|vất vả|phát (?:chán|bực|điên|ốm)|chịu|không thể|có thể|nằm mơ|nghe (?:không|được|thấy)|nhìn (?:không|thấy)|tìm (?:không|thấy|được)|để ý|nhặt được|phát hiện|đến (?:muộn|vừa)|tăng|giảm|sút|ra (?:mồ hôi|máu))(?!\w)', re.I)
KEEP_ME = re.compile(r'(?<!\w)(?:cho|giúp|với|bảo|hỏi|gọi|làm|khiến|theo|về|như|và|hơn|tặng|nhờ|mời|đưa|gửi|nhìn|nhìn thấy|đánh|bằng|từ|đến|tới|trên|trước|sau|bên|cạnh|quanh|ngoài|trừ|hộ|dùm|giùm|cùng|giữa|trong|bởi|kể|chờ|đợi|theo ý|nước|quê|nhà|vào|vai|gặp|mắng|khen|đón|dạy)\s+(?:chúng\s+)?tôi(?!\w)|(?<!\w)tôi(?:\s*[,.!?…]|\s+(?:và|với|thì|là)(?!\w)|$)', re.I)
TIME = re.compile(r'^(?:今日|きょう|昨日|きのう|明日|あした|一昨日|おととい|今朝|今晩|今夜|昨夜|ゆうべ|最近|近ごろ|この頃|このごろ|朝|昼|夜|夕方|午前中?|午後|週末|平日|休日|今|いま|前|以前|昔|普段|ふだん|いつも|毎日|毎朝|毎晩|今週|先週|来週|今月|先月|来月|今年|去年|来年|[日月火水木金土]曜日?|春|夏|秋|冬|最初|初め|はじめ|雨の日|休みの日|若い頃|子どもの頃|その日|その時|この前|さっき)に?は')
OPENING = re.compile(r'^(?:はい[、。！]|いや[、。]|あ[ぁあ]*[、。！っ]|ま[ぁあ]*[、。]|やばい|なんで|何で|どうして|なぜ|そして|しかし|それ[でに]|また、|さて|ええ|いえ|いいえ|うん|ううん|あー*[、。！]|えー*[、。！っ]|わあ|へえ|じゃあ|じゃ、|でも|だから|そう|ありがと|了解|わかり|すみません|なるほど|もちろん|やった|よかった)')
TOPIC = re.compile(r'(?:[一-龥々ァ-ヶー0-9]|の|こと|もの|これ|それ|あれ|ここ|そこ|どれ|とき|から|まで)は|[にでと]は(?![ちさきたがりん])|てあ(?:る|り|った)')
JOIN = re.compile(r'(?:ので|[だも]んで|だで|から|のとき|ときは|たら|けど|けれど|が|ため|ても|(?<=が)(?:[あな][りく]|[^、]{0,6}(?:って|いて|んで)))、')


def does(ja: str) -> bool:
    """これからすること・ふだんすることを言う文（〜します）か。過去・〜ている・ようすの文は False。"""
    return not (PAST.search(ja) or GOING.search(ja) or STILL.search(ja))


def speaker(ja: str, vi: str) -> str | None:
    """1 文の日本語に「私は」を足した文。ことばの順がおかしくなるときは None。"""
    if all(re.search(r'của (?:chúng )?$', vi[:m.start()], re.I) and not BODY.search(re.sub(r'\s*của (?:chúng )?$', '', vi[:m.start()], flags=re.I)) for m in ME.finditer(vi)):
        return None  # 「〜の持ち主」としてだけ出てくる tôi。日本語の主語には合わない
    m = JOIN.search(ja)
    head, tail = (ja[:m.end()], ja[m.end():]) if m and len(ja) - m.end() > 3 else ('', ja)
    if OPENING.search(tail) or TOPIC.search(TIME.sub('', tail)):
        return None
    return head + ('私たちは' if re.search(r'chúng tôi', vi, re.I) else '私は') + tail


def bare(ja: str, vi: str) -> str | None:
    """1 文の訳から tôi を外した文。外すと命令や別の意味になるときは None。"""
    t = re.sub(r'\s+của (?:chúng )?tôi(?!\w)', '', vi, flags=re.I)
    if KEEP_ME.search(t):
        return None
    out, at = '', 0
    for m in re.finditer(r'(?:(?<=\s)|^)(?:chúng tôi|tôi)\s+', t, re.I):
        head = t[m.end():]
        out, at = out + t[at:m.start()], m.end()
        before = t[:m.start()].rstrip()
        if BODY.search(before) or STATE.match(head):
            continue
        if does(ja):
            return None  # 「Vắt khô giẻ lau.」のように、動作の言葉で始まると命令に読める
        if PAST.search(ja) and not DONE.search(head) and not re.search(r'(?<!\w)(?:khi|lúc|nếu|để|mà|là|rằng)$', before, re.I):
            out += 'đã '
    t = out + t[at:]
    return None if ME.search(t) else t[:1].upper() + t[1:]


def split(ja: str, vi: str) -> list | None:
    """直した行 [(日本語, 訳), ...]。直さなくてよい行は None、どちらの形にも直せない行は []。"""
    if re.match(r'(?:xin )?cho (?:chúng )?tôi', vi, re.I) or not ME.search(vi) or PERSON.search(THING.sub('', ja)) or CLUE.search(ja) or QUOTE.search(ja) or OFFER.search(vi):
        return None
    js, vs = [x for x in re.findall(r'[^。！？!?…]+[。！？!?…]*\s*', ja) if x.strip()], [x for x in re.split(r'(?<=[.!?…])\s+', vi) if x]
    if len(js) == 1:
        vs = [vi]
    if len(js) != len(vs):
        return None  # 文の対応が取れない
    if OTHER.search(vi):
        return None if any(does(j.strip()) and ME.search(v) for j, v in zip(js, vs)) else []  # 書かれていない「ほかの人」まで足した訳
    a, b, told = list(js), list(vs), False
    for i, (j, v) in enumerate(zip(js, vs)):
        if not ME.search(v):
            continue
        x, y = None if told else speaker(j, v), bare(j.strip(), v)
        if y is None and does(j.strip()):
            return None  # 自分のすることを言う文。tôi が正しい
        a, b, told = a and (a if told else x and a[:i] + [x] + a[i + 1:]), b and y and b[:i] + [y] + b[i + 1:], True
    return ([(''.join(a), vi)] if a else []) + ([(ja, ' '.join(b))] if b else [])


def fix(rows: list) -> tuple:
    """(直した行の並び, 数)。日→ベの行だけを見る。訳は target・chosen・tgt のどれか。
    アプリの言い換え（read）が付いた行は、原文を変えると言い換えと合わなくなるので、訳から外す形だけにする。"""
    out, n = [], collections.Counter()
    for r in rows:
        a, b = 'source' if r.get('source') else 'src', next((k for k in ('target', 'chosen', 'tgt') if r.get(k)), None)
        got = split(r[a].strip(), r[b].strip()) if (r.get('src_lang'), r.get('tgt_lang')) == ('ja', 'vi') and r.get(a) and b else None
        if got is None:
            out.append(r)
            continue
        ja = r[a].strip()
        got = [x for x in got if x[0] == ja] if r.get('read') else got
        n['捨てた' if not got else '2 行に分けた' if len(got) == 2 else '訳から外した' if got[0][0] == ja else '「私は」を足した'] += 1
        out += [{**r, a: s, b: t} for s, t in got]
    return out, n


def apply(work: str, files) -> dict:
    """材料のフォルダの中身を書き換える。files = ファイル名の一覧か 'all'（判定の問題と KEEP のほか全部）。{ファイル: 数} を返す。文は表示しない。"""
    done = {}
    for p in sorted(glob.glob(os.path.join(work, '*.jsonl')) + glob.glob(os.path.join(work, '*.jsonl.gz'))):
        fn = os.path.basename(p)
        if fn.startswith('eval_benchmark') or fn in KEEP or files != 'all' and fn not in files:
            continue
        op = gzip.open if p.endswith('.gz') else open
        with op(p, 'rt', encoding='utf-8') as f:
            rows = [json.loads(x) for x in f if x.strip()]
        if not all(isinstance(r, dict) for r in rows):
            continue
        rows, n = fix(rows)
        if n:
            with op(p + '.new', 'wt', encoding='utf-8') as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
            os.replace(p + '.new', p)
            done[fn] = dict(n)
    lost = [] if files == 'all' else sorted(set(files) - set(done))
    if lost or not done:
        raise SystemExit(f'「私」を足した訳を直すはずの材料に、直す行がありません（版がちがう）。学習しません: {lost}')
    n = sum((collections.Counter(v) for v in done.values()), collections.Counter())
    print(f'🙋 人が書かれていない日本語の訳に「私」がある行を直しました: {len(done)} ファイル、{dict(n)}', flush=True)
    return done


def main(argv: list) -> int:
    for p in sorted(glob.glob(os.path.join(argv[0], '*.jsonl')) + glob.glob(os.path.join(argv[0], '*.jsonl.gz'))):
        if os.path.basename(p).startswith('eval_benchmark'):
            continue
        with (gzip.open if p.endswith('.gz') else open)(p, 'rt', encoding='utf-8') as f:
            rows = [r for r in map(json.loads, filter(str.strip, f)) if isinstance(r, dict)]
        n = fix(rows)[1]
        if n:
            print(f'{os.path.basename(p)}: {len(rows)} 行のうち {dict(n)}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
