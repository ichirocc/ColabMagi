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
MEASURE = ('eval_benchmark', 'external_bench')  # 測るための問題。前に測った点と比べられるように変えない
PUBLIC = 'pivot_human_'  # 公開の人の訳（映画の会話・ニュースなど）。新しい文は作らず、直すはずの行を外すだけにする

ME = re.compile(r'(?<!\w)(?:chúng tôi|tôi)(?!\w)', re.I)
OTHER = re.compile(r'(?<!\w)(?:bạn|anh|chị|ông|bà|(?<!sô )cô(?! la)|chú(?! ý)|bác(?! sĩ)|họ(?! hàng)|cụ(?! thể)|em|cháu|cậu|ngài|quý khách|chúng ta|mọi người|(?<!giật )(?<!một )mình|ta|người ta)(?!\w)', re.I)
WRITTEN, MINE = re.compile(r'私|わたし|あたし|僕|ぼく|俺|おれ|我々|われわれ'), re.compile(r'(?<!\w)(?:mình|em|cháu|con|tớ|chúng (?:em|mình|ta|con|cháu))(?!\w)', re.I)  # 書いてある「私」と、tôi のほかの言い方
THINGS = re.compile(r'(?<!\w)(?:ghi chú|(?:dụng|công|nhạc|khí|nông) cụ|(?:tiếng|nước) anh|cô (?:đơn|đặc|lập)|chú (?:thích|trọng|tâm)|họ (?:và )?tên)(?!\w)', re.I)  # 人の呼び方と同じ字が入る、物の名前（数えるときだけ除く）
OFFER = re.compile(r'(?<!\w)(?:nhé|để tôi|để chúng tôi|xin|nhỉ|ạ)(?!\w)', re.I)
# 日本語に人が出てくるか（出てくれば、この決まりでは触らない）。先に、人でない言葉を除く
THING = re.compile(r'調子|様子|帽子|椅子|玉子|菓子|餃子|障子|冊子|扇子|梯子|獅子|親子丼|子宮|利子|電子|原子|種子|格子|硝子|拍子|夕方|明け方|方法|方向|方面|両方|片方|地方|処方|漢方|四方|仕方|味方|見方|やり方|使い方|食べ方|飲み方|作り方|書き方|読み方|歩き方|話し方|[のたい]方が|人工|人気|人参|人形|人数|一人|二人|大人|のうちに|ないうちに|君が代|大丈夫|丈夫|工夫|たくさん|はさん|親指|親知らず|親切|親し|人差し指|よだれ|ただれ|個人的|人恋し|人ごみ|人込み|人前|無人|満員|定員|人員|委員会|分子|団子|辛子|茄子|柚子|杓子|方針|水様|同様|模様|仕様|様式|多様|さまざま|疲れさま|苦労さま|さまで|おじや|おじぎ|[りちみきえべせてけしげめね]方(?!々)')
PERSON = re.compile(r'私|わたし|あたし|僕|ぼく|俺|おれ|自分|我々|我が|われわれ|わが(?=[国家社身子])|おら(?!れ)|奴|(?<!お)やつ|パパ|ママ|おかん|おとん|おふくろ|おやじ|家内|旦那|うち(?=[のもはに、])|あなた|お前|君|彼|さん|さま|様|ちゃん|くん|方|人|者|員|職員|スタッフ|先生|医師|看護|警察|家族|息子|娘|母|父|兄|弟|姉|妹|夫|妻|孫|甥|姪|婿|嫁|いとこ|親|おば|おじ|祖|婆|爺|みんな|皆|誰|だれ|子|友|客|本人|社長|上司|ヘルパー|リーダー|師長|主任|先輩|後輩|同僚|担当')
CLUE = re.compile(
    r'(?:[うくすつぬむるぐぶ]な|なさい)(?:よ)?[。！!]|'  # 命令・禁止
        r'(?<![冷重眠煙])(?<!ばっ)(?<!ぐっ)た[いく](?:です|ん|の|な|ね|よ|わ|と|けど|が|から|ので|て|ない|あり|[。！]|$)|ほし[いくか]|欲し[いくか]'  # 希望
    r'|ください|下さい|ませんか|ましょう|もらえ|もらい|もらっ|[ておご]いただ|いただき|いただけ[まなるれ]|(?<!ぶ)くれ(?:る|ます|ません|まし|た|て|ない|れば)|お願い|おねが|頼|頂|[？?]|ですか|ますか|かな[。あぁ]|かしら|だろう|でしょう|っけ'  # 頼み・問い
    r'|好き|嫌い|きらい|怖|こわい|心配|不安|うれし|嬉し|悲し|寂し|さびし|さみし|楽しみ|楽しい|困|助かり|すみません|ごめん|申し訳|ありがと|恥ずかし|悔|感謝|おめでと|信じ|思[いうっえわ]|つもり|気がする|気に入|分か[らりる]|わか[らりる]|知ら[なず]|知り|覚えて|約束'  # 気持ち・考え
    r'|たこと[がはも]?(?:な|あり|ある)|(?<!道に)(?<!道を)迷[っいう]|我慢|がまん|待ちき|待ち遠し|気分(?:に|じゃ|では|です)|やる気|気がの|[れけ]ばな|感動|飽き|たらいいか'  # 経験・迷い・我慢・願い
    r'|んですよ?ね?[。！!]|(?:ん|の)です(?:けど|が|よ|ね|[。！!])|[いうくぐすたつなぬぶむる](?:ん|の)だ(?:よ|ね|けど|から|[。、！!])|よ[。！!…]|[てで]い?るところ|ちゃ[いうえっ]|じゃ[いうえっ]|っぽ[いく]|くらいです|はまって|[れけ]ないです|そうにな[いっ]|持って(?:い|き)?(?:ない|ません|る|ます)|^(?:いいえ|いえ|いや|はい|うん|ええ)'  # 自分の事情を話して聞かせる形・答え
    r'|徹底|今から|いまから|これから|すぐに?行|てあげ|てき(?:ます|た|ました)|ておき|とき?ます|てみ|に行きます|に行く(?:。|よ|ね|$)|に来(?:ました|た)(?:。|$)|しますね|ますね|ますよ|ます！|なきゃ|なくちゃ|なくっちゃ|なくては|なければ|ねば|ないと|いけない|よう(?:と|か|よ|。|ね|！)|[おこそとのもろごぞどぼ]う(?:と|か|よ|。|ね|！|$)')  # 自分がこれからすること
ASKS = re.compile(r'ください|下さい|ましょう|お願い|[？?]|か[。！!]?$|[でま]すか|[てで]も(?:いい|よい|よろし|大丈夫|かまい|構い)|[てで]ね?[。！!]?$')  # 相手に向けて言う文。相手の呼び方（Bác など）を足した訳も正しい
QUOTE = re.compile(r'[「」『』""“”"]')
END = r'(?:よ|ね|の|んです|んだ|のです|けど|が|から|し|わ|ぞ|さ|なあ?|んだよ|んだけど|からね|よね|んですよ|んですけど)?[。！!…]*$'
PAST = re.compile(rf'(?:た|(?<![うくすつぬむるぐぶいただな])んだ|[泳脱注防継急騒嗅剥]いだ){END}|(?:でした|ました)')
GOING = re.compile(r'(?:[てで]い(?:る|ます|ない|ません)|(?<![立育捨当慌建])て(?:る|ます|ない|ません)|んで(?:る|ます|ない|ません)|てるところ|ているところ)(?:んです|のです|です|んだ|ん|の|よ|ね|けど|けどね|から|ので|が|し)*[。！!…]*$')
STILL = re.compile(r'(?:[いなのんうた]|[一-龥ァ-ヶー]|[一-龥]き)(?:です|だ)(?:よ|ね|けど|から|が)*[。！!…]*$|[いん](?:です)?(?:よ|ね|けど|から|が)*[。！!…]*$')  # 〜いです・〜ません・〜ないで終わる文（することではなく、ようす）
BODY = re.compile(r'(?<!\w)(?:người|tay|chân|mắt|bụng|mặt|miệng|lưng|đầu|đầu óc|cổ|họng|răng|tai|mũi|da|tóc|tim|phổi|thận|gan|dạ dày|mông|gối|bàn chân|bàn tay|ngón tay|ngón chân|vai|lưỡi|môi|xương|khớp|máu|huyết áp|giọng|sức khỏe|ngực|mí mắt|lợi|trán|cằm|má)$', re.I)
ADVERB = re.compile(r'(?:(?:cũng|vẫn|cứ|luôn|lại|nên|chỉ|cùng|tự)\s+)*', re.I)  # 読みとばして、次の言葉で決める
MARK = r'(?:đã|đang|sẽ|vừa(?!.*(?<!\w)vừa(?!\w))|mới|bị|được|chưa|sắp|suýt|từng)(?!\w)'  # 済んだ・途中・これから、の印
# 命令に読めない言葉（状態・気持ち・体のこと・思わずしたこと・どのくらいよくあるか）
STATE = re.compile(MARK + r'|(?:cuối cùng|cần|có|còn|(?:cảm )?thấy|hay|thường|toàn|đều|hiếm khi|ít|phải|thích|biết|sợ|đau|mệt|no|đói|khát|chán|ngán|buồn|vui|lo|quen|là|tưởng|nghĩ|tin|hiểu|ngại|hối hận|thất vọng|giật mình|ghét|yêu|dị ứng|say|sốt|ho|khó|quên|nhầm|lỡ|rất|hơi|quá|cực kỳ|định|dự định|ngứa|chóng mặt|choáng|run|mỏi|nhức|tê|sưng|ngạt|ớn|rét|lạnh|nóng|kiệt sức|phân vân|lười|bận|rảnh|ổn|khỏe|yếu|ốm|cảm|béo|gầy|già|trẻ|cao|nặng|tên|sinh|nghiện|mê|tự hào|hài lòng|thỏa mãn|mong|muốn|xúc động|ngạc nhiên|bất ngờ|tiếc|trượt|hắt hơi|ngáp|nấc|ợ|đi ngoài|đánh rắm|xì hơi|nôn|cuống|hoảng|vất vả|nhớ nhà|nằm mơ|phát hiện|có thể|đáng lẽ|lẽ ra|gần như|hầu như|hiện|thật|thực|\d+ tuổi|làm (?:mất|rơi|đổ|vỡ|hỏng|bẩn|cháy)|phát (?:chán|bực|điên|ốm)|nghe (?:không|được|thấy|nói)|nhìn (?:không|thấy)|tìm (?:không|thấy|được)|ngủ (?:không|được|quên|gật|lúc)|nhận được|nhặt được|đến (?:muộn|vừa)|\w+ (?:được|nổi)|ra (?:mồ hôi|máu)|(?:tăng|giảm|sụt) (?:\w+ )?(?:cân|ký))(?!\w)', re.I)
NOT = re.compile(r'(?:không|chẳng|chả)\s+(?:(?:hề|quá|còn|thật sự|sao|bao giờ)\s+)*(?:(?:thể|đủ|chắc|giỏi|nhớ|ngờ|ngon|rõ|kịp|may|yên tâm|ngủ|nghe|nhìn|tìm|chịu|dám|quan tâm|đam mê|với tới)(?!\w)|(?!quên)(?:' + STATE.pattern + r')|.*(?<!\w)(?:được|nổi|đâu|cả|hết)(?!\w))', re.I)  # 「〜するな」に読めない打ち消し
DONE = re.compile(r'(?<!\w)rồi(?: mà| đấy)?\s*(?:[.,!?…]|$)|(?<!\w)nên\s+(?:' + MARK + r'|đau|buồn|mệt|khó|không)', re.I)  # 文の終わりの「〜した」と、「〜したので（こうなった）」
WILL = re.compile(r'(?<!\w)(?:(?<!sạch )sẽ|(?<!quyết )(?<!nhất )(?<!ổn )(?<!quy )định)(?!\w)', re.I)  # これからすること。sạch sẽ（清潔）と quyết định（決めた）は別の言葉
KEEP_ME = re.compile(r'(?<!\w)(?:cho|giúp|với|bảo|hỏi|gọi|làm|khiến|theo|về|như|và|hơn|tặng|nhờ|mời|đưa|gửi|nhìn|nhìn thấy|đánh|bằng|từ|đến|tới|trên|trước|sau|bên|cạnh|quanh|ngoài|trừ|hộ|dùm|giùm|cùng|giữa|trong|bởi|kể|chờ|đợi|theo ý|nước|quê|nhà|vào|vai|gặp|mắng|khen|đón|dạy)\s+(?:chúng\s+)?tôi(?!\w)|(?<!\w)tôi(?:\s*[,.!?…]|\s+(?:và|với|thì|là)(?!\w)|$)', re.I)
TIME = re.compile(r'^(?:今日|きょう|昨日|きのう|明日|あした|一昨日|おととい|今朝|今晩|今夜|昨夜|ゆうべ|最近|近ごろ|この頃|このごろ|朝|昼|夜|夕方|午前中?|午後|週末|平日|休日|今|いま|前|以前|昔|普段|ふだん|いつも|毎日|毎朝|毎晩|今週|先週|来週|今月|先月|来月|今年|去年|来年|[日月火水木金土]曜日?|春|夏|秋|冬|最初|初め|はじめ|雨の日|休みの日|若い頃|子どもの頃|その日|その時|この前|さっき)に?は')
OPENING = re.compile(r'^(?:痛い、|はい[、。！]|いや[、。]|あ[ぁあ]*[、。！っ]|ま[ぁあ]*[、。]|やばい|なんで|何で|どうして|なぜ|そして|しかし|それ[でに]|また、|さて|ええ|いえ|いいえ|うん|ううん|あー*[、。！]|えー*[、。！っ]|わあ|へえ|じゃあ|じゃ、|でも|だから|そう|ありがと|了解|わかり|すみません|なるほど|もちろん|やった|よかった)')
WONT = re.compile(r'(?:ません|ない)(?:よ|ね|ん|の|です|だ|けど|から|が|し)*[。！!…]*$')
TOPIC = re.compile(r'(?:[一-龥々ァ-ヶー0-9]|の|こと|もの|これ|それ|あれ|ここ|そこ|どれ|とき|から|まで)は|[にでと]は(?![ちさきたがりん])|てあ(?:る|り|った)')
JOIN = re.compile(r'(?:ので|[だも]んで|だで|から|のとき|ときは|たら|けど|けれど|が|ため|ても|(?<=が)(?:[あな][りく]|[^、]{0,6}(?:って|いて|んで)))、')


def does(ja: str) -> bool:
    """これからすること・ふだんすることを言う文（〜します）か。過去・〜ている・ようすの文は False。"""
    return not (PAST.search(ja) or GOING.search(ja) or STILL.search(ja))


def speaker(ja: str, vi: str) -> str | None:
    """1 文の日本語に「私は」を足した文。ことばの順がおかしくなるときは None。"""
    if all(re.search(r'của (?:chúng )?$', vi[:m.start()], re.I) and not BODY.search(re.sub(r'\s*của (?:chúng )?$', '', vi[:m.start()], flags=re.I)) for m in ME.finditer(vi)):
        return None  # 「〜の持ち主」としてだけ出てくる tôi。日本語の主語には合わない
    m, no = JOIN.search(ja), lambda t: OPENING.search(t) or TOPIC.search(TIME.sub('', t))
    head, tail = (ja[:m.end()], ja[m.end():]) if m and len(ja) - m.end() > 3 else ('', ja)
    if head and re.match(r'(?:chúng )?tôi(?!\w)(?!.*(?<!\w)(?:do|vì)(?!\w))', vi, re.I) and not no(ja):
        head, tail = '', ja  # 訳も「私」で始まる。前半の主語でもある
    if no(tail):
        return None
    return head + ('私たちは' if re.search(r'chúng tôi', vi, re.I) else '私は') + tail


def bare(ja: str, vi: str) -> str | None:
    """1 文の訳から tôi を外した文。外すと命令や別の意味になるときは None。"""
    t = re.sub(r'\s+của (?:chúng )?tôi(?!\w)', '', vi, flags=re.I)
    if KEEP_ME.search(t):
        return None
    out, at = '', 0
    for m in re.finditer(r'(?:(?<=\s)|^)(?:chúng tôi|tôi)\s+', t, re.I):
        before, skip = t[:m.start()].rstrip(), ADVERB.match(t, m.end()).group()
        head = t[m.end() + len(skip):]
        out, at = out + t[at:m.start()], m.end()
        if BODY.search(before) or STATE.match(head) or NOT.match(head) or DONE.search(head) or re.search(r'(?<!\w)(?:khi|lúc|nếu|để|mà|là|rằng|nào|lần đầu(?: tiên)?|đáng lẽ(?: ra)?|lẽ ra|thỉnh thoảng|thi thoảng|đôi khi|phần lớn)$', before, re.I):
            continue
        if not PAST.search(ja) or 'chỉ' in skip.lower():
            return None  # 「Vắt khô giẻ lau.」のように、動作の言葉で始まると命令に読める
        out, at = out + skip + 'đã ', at + len(skip)
    t = out + t[at:]
    return None if ME.search(t) else t[:1].upper() + t[1:]


def split(ja: str, vi: str) -> list | None:
    """直した行 [(日本語, 訳), ...]。直さなくてよい行は None、どちらの形にも直せない行は []。"""
    vi = re.sub(r'^Bác sĩ (?:nói|bảo)(?: là| rằng)? tôi bị ', 'Tôi được chẩn đoán là bị ', vi)  # 書かれていない医師を足した訳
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
        s = j.strip()
        x, y = None if told else speaker(j, v), bare(s, v)
        if WILL.search(v) and not PAST.search(s) or y is None and (does(s) or WONT.search(s) and not GOING.search(s)):
            return None  # 自分がこれからすること・しないことを言う文。tôi が正しい
        a, b, told = a and (a if told else x and a[:i] + [x] + a[i + 1:]), b and y and b[:i] + [y] + b[i + 1:], True
    return ([(''.join(a), vi)] if a else []) + ([(ja, ' '.join(b))] if b else [])


def adds(r: dict, y: str) -> bool:
    """行 r（src_lang・tgt_lang・source）の訳 y に、日本語に無く、話し手の手がかりも無い「私」があるか。モデル自身の訳を手本にしてよいかを見る。"""
    return (r['src_lang'], r['tgt_lang']) == ('ja', 'vi') and split(r['source'].strip(), y.strip()) is not None


def teaches(pair: dict) -> bool:
    """足すほうを教えてしまう対か。誤った訳にも「私」があっても、正しい訳はそのまま覚えさせるので（計画の nll）、手本にしない。"""
    return adds(pair, pair['chosen'])


def person(src: str, ref: str, y: str) -> str:
    """日→ベの訳 y の、人のまちがい。人が書かれていない日本語に、手本 ref に無い人を足した = 'me'（私）・'other'（ほかの人。相手に向けて言う文は数えない）。
    「私」と書いてあるのに、手本にある tôi が消えた = 'lost'。無ければ ''。"""
    if PERSON.search(THING.sub('', src)):
        return 'lost' if WRITTEN.search(src) and ME.search(ref) and not (ME.search(y) or MINE.search(y)) else ''
    if ME.search(y) and not ME.search(ref):
        return 'me'
    he = lambda t: OTHER.search(THINGS.sub('', t))
    return 'other' if he(y) and not he(ref) and not ASKS.search(src) else ''


def fix(rows: list, make: bool = True) -> tuple:
    """(直した行の並び, 数)。日→ベの行だけを見る。訳は target・chosen・tgt のどれか。make = False なら、文は作らずに外す。
    アプリの言い換え（read）が付いた行は、原文を変えると言い換えと合わなくなるので、訳から外す形だけにする。"""
    out, n = [], collections.Counter()
    for r in rows:
        a, b = 'source' if r.get('source') else 'src', next((k for k in ('target', 'chosen', 'tgt') if r.get(k)), None)
        got = split(r[a].strip(), r[b].strip()) if (r.get('src_lang'), r.get('tgt_lang')) == ('ja', 'vi') and r.get(a) and b else None
        if got is None:
            out.append(r)
            continue
        ja = r[a].strip()
        got = [x for x in got if x[0] == ja] if r.get('read') else got if make else []
        n['捨てた' if not got else '2 行に分けた' if len(got) == 2 else '訳から外した' if got[0][0] == ja else '「私は」を足した'] += 1
        out += [{**r, a: s, b: t} for s, t in got]
    return out, n


def apply(work: str, files) -> dict:
    """材料のフォルダの中身を書き換える。files = ファイル名の一覧か 'all'（測るための問題と KEEP のほか全部）。{ファイル: 数} を返す。文は表示しない。"""
    done = {}
    for p in sorted(glob.glob(os.path.join(work, '*.jsonl')) + glob.glob(os.path.join(work, '*.jsonl.gz'))):
        fn = os.path.basename(p)
        if fn.startswith(MEASURE) or fn in KEEP or files != 'all' and fn not in files:
            continue
        op = gzip.open if p.endswith('.gz') else open
        with op(p, 'rt', encoding='utf-8') as f:
            rows = [json.loads(x) for x in f if x.strip()]
        if not all(isinstance(r, dict) for r in rows):
            continue
        rows, n = fix(rows, not fn.startswith(PUBLIC))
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
        if os.path.basename(p).startswith(MEASURE):
            continue
        with (gzip.open if p.endswith('.gz') else open)(p, 'rt', encoding='utf-8') as f:
            rows = [r for r in map(json.loads, filter(str.strip, f)) if isinstance(r, dict)]
        n = fix(rows, not os.path.basename(p).startswith(PUBLIC))[1]
        if n:
            print(f'{os.path.basename(p)}: {len(rows)} 行のうち {dict(n)}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
