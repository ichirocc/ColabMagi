"""MagiTranslator アプリのログを読み取り、発話（1 回の録音＝part）ごとの記録にまとめる。

入力にできるもの（どれでも・混ざっていてもよい）:
  - 設定「ログを見る」→「共有」のテキスト（直近の logcat ＋「会話ログ（保存分）」）
  - conversation_log.txt（アプリ内に保存される会話ログ）
  - logcat（-v threadtime）の出力
文章が読めるのは、設定「ログに会話の文章を出す」がオンのときだけ（オフだと <redacted N chars> になる）。

アプリ側の書式（ichirocc/MagiTranslator の Recognizer.java / Translator.java / AbCompare.java から。magi.410 時点）:
  result : audio: Download/MagiTranslator/asr_yyyyMMdd_HHmmss_SSS_<言語>.m4a [(again, no prompt)]
  result : noise audio: Download/MagiTranslator/asr_..._noise.m4a, 1234 ms, speech reads 2, voiced reads 5, max voicing 0.41
  result : result: <文> ／ result (gemini): <文> ／ result 1: <文> ／ result 2: <文> ／ score 1: 0.8 ／ score 2: 0.4
  score  : score: 0.83
  result : dropped as silence: ... ／ dropped as noise: ... ／ dropped: too unsure (score a < b) ／ row 2 (ne, 0.41) not used: ...
           language detection chose ne: re-transcribing with the Nepali model ／ Japanese row is counting only: ... など
  result : Translation output (ja->ne): <訳>  <= input: <原文>
  metrics: asr seq=.. lang=ja+ne audio_ms=.. ms=.. rtf=.. ／ asr_out id=<6桁> lang=ne score=0.8 chars=12
           translation id=<6桁> pair=ja->ne ms=.. in_chars=.. out_chars=.. engine=plamo
  ab_compare: kind=asr kept=1 ... same=false diff=2 ／ parakeet: <文> ／ gemini:   <文>（同じ音声を Gemini Nano にも聞かせた結果）

このファイルは読み取りだけを行う（外部には何も送らない）。読み取った中身は会話そのものなので、公開リポジトリには置かない。

  python applog.py LOG.txt [LOG2.txt ...] --out parsed.json [--summary]
"""
from __future__ import annotations

import argparse
import json
import re
import sys

LINE = re.compile(r'^(?:\d{4}-)?(\d\d-\d\d)\s+(\d\d:\d\d:\d\d\.\d{3})\s+(\d+)\s+(\d+)\s+([VDIWEFA])\s+(.*?)\s*: (.*)$')
AUDIO = re.compile(r'^audio: Download/MagiTranslator/(\S+?\.m4a)(\s*\(again, no prompt\))?\s*$')
NOISE_AUDIO = re.compile(r'^noise audio: Download/MagiTranslator/(\S+?\.m4a), (\d+) ms(?:, speech reads (\d+), voiced reads (\d+), max voicing ([\d.]+))?')
AUDIO_NAME = re.compile(r'^asr_(\d{8})_(\d{6})_(\d{3})_(.+)\.m4a$')
RESULT = re.compile(r'^result(?: \((gemini|android)\))?(?: ([12]))?: (.*)$', re.S)
SCORE = re.compile(r'^score(?: ([12]))?: ([-\d.eE]+|NaN)\s*$')
MT_OUT = re.compile(r'^Translation output \(([\w-]+)->([\w-]+)\): (.*?)  <= input: (.*)$', re.S)
MT_IN = re.compile(r'^Translation input: (.*)$', re.S)
KV = re.compile(r'(\w+)=(\S+)')
REDACTED = re.compile(r'^<redacted (\d+) chars>$')
DEVANAGARI = re.compile(r'[\u0900-\u097F]')
KANA_KANJI = re.compile(r'[\u3040-\u30FF\u4E00-\u9FFF]')

# 判断の行（result タグ）→ 種類。上から順に最初に当たったもの
NOTE_KINDS = [
    ('drop_silence', re.compile(r'dropped as silence|row [12] dropped as silence|ne keep-best: dropped as silence|both rows silence|'
                                r'the prompt was copied on likely silence|Whisper wrote its silence ending')),
    ('drop_noise', re.compile(r'dropped as noise')),
    ('drop_unsure', re.compile(r'too unsure|short and unsure|repeating and unsure|Whisper unsure|quoted dialogue and unsure|'
                               r'ne row unsure|row unsure \(')),
    ('drop_made_up', re.compile(r'made-up form|a text Whisper makes up|more than was said|looks like song lyrics|ends in a cut word|'
                                r'letters in a \w+ row|quotes with nothing to translate|only a registered name')),
    ('no_speech', re.compile(r'no voiced speech|almost no voiced speech|singing: not transcribed')),
    ('lang_ne_retranscribe', re.compile(r'language detection chose ne')),
    ('lang_ja_counting', re.compile(r'Japanese row is counting only')),
    ('lang_other_kept', re.compile(r'ne ahead by only|not used: the dropped row scored higher|two languages: the \w+ row unsure|'
                                   r'vi row dropped with the Japanese row gone')),
    ('ne_keep_best', re.compile(r'ne keep-best: constrained')),
    ('retry_no_prompt', re.compile(r'transcribed again without|the first pass kept')),
    ('repeat_cut', re.compile(r'repeating tail cut|one sentence written twice')),
    ('prompt', re.compile(r'prompted with|the next prompt|like the prompt|context words|a registered name alone|the names were copied|'
                          r'the prompt was copied')),
    ('split', re.compile(r'Input text splitted')),
]


def java_id(text: str | None) -> str:
    """アプリの PrivacyLog.id と同じ 6 桁（Java の String.hashCode の下位 24 ビット）。文章が伏せられていても
    metrics の行どうし（認識 ↔ 翻訳）を結べる。"""
    if text is None:
        return '-'
    s = text.strip(''.join(chr(c) for c in range(0x21)))  # Java の trim は U+0020 以下を落とす
    h = 0
    for unit in _utf16_units(s):
        h = (31 * h + unit) & 0xFFFFFFFF
    return f'{h & 0xFFFFFF:06x}'


def _utf16_units(s: str):
    b = s.encode('utf-16-be', 'surrogatepass')
    for i in range(0, len(b), 2):
        yield (b[i] << 8) | b[i + 1]


def _num(v: str):
    try:
        f = float(v)
    except ValueError:
        return v
    return int(f) if re.fullmatch(r'-?\d+', v) else f


def _text(v: str) -> tuple[str | None, int | None]:
    """(文, 伏せ字なら文字数)。伏せ字のときは文が None。"""
    m = REDACTED.match(v.strip())
    if m:
        return None, int(m.group(1))
    return v.strip(), None


def script_of(text: str | None) -> str:
    """文の文字種: 'ne'（デーヴァナーガリー）/ 'ja'（かな・漢字）/ 'mix' / 'other' / ''。"""
    if not text:
        return ''
    d, j = len(DEVANAGARI.findall(text)), len(KANA_KANJI.findall(text))
    if d and j:
        return 'mix'
    return 'ne' if d else 'ja' if j else 'other'


def parse_lines(text: str) -> tuple[list[dict], dict]:
    """ログの文字列 → 行の記録（重複は 1 つに）。共有テキストは logcat と会話ログで同じ行が 2 回入るため。"""
    out, seen = [], set()
    meta = {'lines': 0, 'parsed': 0, 'dup': 0, 'redacted': 0}
    for raw in text.replace('\r', '\n').split('\n'):
        if not raw.strip():
            continue
        meta['lines'] += 1
        m = LINE.match(raw.rstrip())
        if not m:
            continue
        date, tm, pid, tid, lvl, tag, msg = m.groups()
        key = (date, tm, tid, tag, msg)
        if key in seen:
            meta['dup'] += 1
            continue
        seen.add(key)
        meta['parsed'] += 1
        if '<redacted' in msg:
            meta['redacted'] += 1
        out.append({'t': f'{date} {tm}', 'pid': int(pid), 'tid': int(tid), 'tag': tag.strip(), 'msg': msg})
    # 会話ログ（古い）→ logcat（新しい）の順に貼られていても、時刻順に並べ直す（同時刻は元の順）
    order = sorted(range(len(out)), key=lambda i: (out[i]['t'], i))
    return [out[i] for i in order], meta


def _secs(t: str) -> float:
    d, tm = t.split(' ')
    mo, dd = d.split('-')
    h, mi, s = tm.split(':')
    return ((int(mo) * 31 + int(dd)) * 24 + int(h)) * 3600 + int(mi) * 60 + float(s)


def _new_part(t: str) -> dict:
    return {'t': t, 'audio': None, 'langs': [], 'again': False, 'rows': [], 'notes': [], 'final': None, 'mt': [], 'metrics': {}}


def _langs_from_audio(name: str) -> list[str]:
    m = AUDIO_NAME.match(name)
    return m.group(4).split('+') if m else []


def parse(text: str) -> dict:
    """ログ全体 → {'meta', 'parts', 'noise', 'unmatched_mt'}。"""
    lines, meta = parse_lines(text)
    parts: list[dict] = []
    noise: list[dict] = []
    unmatched: list[dict] = []
    cur: dict | None = None
    pend_ab: dict | None = None

    def start(t: str) -> dict:
        nonlocal cur
        cur = _new_part(t)
        parts.append(cur)
        return cur

    def row(p: dict, n: int) -> dict:
        for r in p['rows']:
            if r['row'] == n:
                return r
        r = {'row': n, 'text': None, 'chars': None, 'score': None, 'engine': None}
        p['rows'].append(r)
        return r

    for ln in lines:
        tag, msg, t = ln['tag'], ln['msg'], ln['t']
        if tag == 'result':
            m = AUDIO.match(msg)
            if m:
                name, again = m.group(1), bool(m.group(2))
                if again and cur is not None and cur['audio'] == name:
                    cur['again'] = True  # 同じ音声をプロンプトなしで聞き直した（1 回目の結果が怪しかった印）
                    cur['notes'].append({'kind': 'retry_no_prompt', 'msg': msg, 't': t})
                    cur['rows_first'] = cur['rows']
                    cur['rows'] = []
                else:
                    p = start(t)
                    p['audio'], p['langs'], p['again'] = name, _langs_from_audio(name), again
                continue
            m = NOISE_AUDIO.match(msg)
            if m:
                noise.append({'t': t, 'audio': m.group(1), 'ms': int(m.group(2)),
                              'speech_reads': _num(m.group(3)) if m.group(3) else None,
                              'voiced_reads': _num(m.group(4)) if m.group(4) else None,
                              'max_voicing': float(m.group(5)) if m.group(5) else None})
                continue
            m = MT_OUT.match(msg)
            if m:
                src, dst, out_s, in_s = m.groups()
                o, oc = _text(out_s)
                i_, ic = _text(in_s)
                mt = {'t': t, 'pair': f'{src}->{dst}', 'in': i_, 'out': o, 'in_chars': ic, 'out_chars': oc}
                target = None
                if i_ is not None:  # 原文が一致する直近の発話に付ける（翻訳は次の発話の認識と並行して進むので、順番では決めない）
                    for p in reversed(parts[-12:]):
                        texts = [r['text'] for r in p['rows']] + ([p['final']['text']] if p.get('final') and p['final'].get('text') else [])
                        if any(x is not None and x.strip() == i_ for x in texts):
                            target = p
                            break
                if target is None:
                    for p in reversed(parts[-4:]):  # 文が直された後の翻訳など: 30 秒以内で、まだ翻訳の付いていない同じ言語の発話
                        if not p['mt'] and _secs(t) - _secs(p['t']) < 30 and (not p['langs'] or src in p['langs']):
                            target = p
                            break
                (target['mt'] if target is not None else unmatched).append(mt)
                continue
            if MT_IN.match(msg):
                continue  # 翻訳の開始。対応は Translation output の行で取る
            m = RESULT.match(msg)
            if m:
                engine, n, body = m.groups()
                n = int(n) if n else 0
                if cur is None or (n in (0, 1) and any(r['row'] == n and (r['text'] is not None or r['chars'] is not None) for r in cur['rows'])
                                   and not any(k['kind'] in ('lang_ne_retranscribe', 'retry_no_prompt') for k in cur['notes'])):
                    start(t)  # 音声の保存がオフのログでは、result の行が発話の切れ目
                if n in (0, 1) and any(k['kind'] == 'lang_ne_retranscribe' for k in cur['notes']) and cur['rows'] and 'rows_first' not in cur:
                    cur['rows_first'] = cur['rows']  # ネパール語モデルで聞き直した: 1 回目（言語判定用）を別に残す
                    cur['rows'] = []
                r = row(cur, n)
                r['text'], r['chars'] = _text(body)
                if r['text'] is not None:
                    r['chars'] = len(r['text'])
                if engine:
                    r['engine'] = engine
                continue
            m = SCORE.match(msg)
            if m and cur is not None:
                row(cur, int(m.group(1)))['score'] = _num(m.group(2))
                continue
            if cur is None:
                start(t)
            kind = next((k for k, rx in NOTE_KINDS if rx.search(msg)), 'other')
            cur['notes'].append({'kind': kind, 'msg': msg, 't': t})
        elif tag == 'score':
            m = SCORE.match(msg)
            if m and cur is not None:
                row(cur, int(m.group(1)) if m.group(1) else 0)['score'] = _num(m.group(2))
        elif tag == 'metrics':
            head, _, rest = msg.partition(' ')
            kv = {k: _num(v) for k, v in KV.findall(rest)}
            if head == 'asr' and cur is not None:
                cur['metrics'].update({k: v for k, v in kv.items() if k in ('seq', 'lang', 'audio_ms', 'ms', 'rtf', 'engine')})
                if not cur['langs'] and isinstance(kv.get('lang'), str):
                    cur['langs'] = kv['lang'].split('+')
            elif head == 'asr_out' and cur is not None:
                fin = {'id': str(kv.get('id', '')).zfill(6) if not isinstance(kv.get('id'), str) else kv.get('id'),
                       'lang': kv.get('lang'), 'score': kv.get('score'), 'chars': kv.get('chars'), 'text': None}
                for r in cur['rows']:  # 最終的に採用された文（後処理で直された後だと一致しないことがある）
                    if r['text'] is not None and java_id(r['text']) == fin['id']:
                        fin['text'] = r['text']
                cur['final'] = fin
            elif head == 'translation':
                tid_ = kv.get('id')
                tid_ = str(tid_).zfill(6) if not isinstance(tid_, str) else tid_
                done = False
                for p in reversed(parts[-12:]):
                    for mt in p['mt']:
                        if 'engine' not in mt and mt['pair'] == kv.get('pair') and (mt['in'] is None or java_id(mt['in']) == tid_):
                            mt.update({'engine': kv.get('engine'), 'ms': kv.get('ms'), 'id': tid_})
                            done = True
                            break
                    if done:
                        break
            elif head == 'asr_pick' and cur is not None:
                cur['metrics']['asr_pick'] = kv
        elif tag == 'ab_compare':
            if msg.startswith('kind=asr') and 'kept=' in msg:
                pend_ab = {'t': t, **{k: _num(v) for k, v in KV.findall(msg)}}
                (cur if cur is not None else start(t)).setdefault('ab', []).append(pend_ab)
            elif msg.startswith('kind=translation') and 'pair=' in msg:
                pend_ab = {'t': t, **{k: _num(v) for k, v in KV.findall(msg)}}
                (cur if cur is not None else start(t)).setdefault('ab', []).append(pend_ab)
            elif pend_ab is not None:
                for name in ('parakeet', 'gemini', 'plamo', 'nano'):
                    if msg.startswith(name + ':'):
                        pend_ab[name], pend_ab[name + '_chars'] = _text(msg[len(name) + 1:])
        elif tag == 'asr_compare' and cur is not None:
            m = re.match(r'^-> (\w+).*?: gemini (.*) / whisper (.*)$', msg, re.S)
            if m:
                cur['compare'] = {'pick': m.group(1), 'gemini': _text(m.group(2))[0], 'whisper': _text(m.group(3))[0]}
        elif tag == 'asr_fix' and cur is not None:
            cur.setdefault('fix', []).append(msg)

    for i, p in enumerate(parts):
        p['i'] = i
        p['cat'] = classify(p)
    meta.update({'parts': len(parts), 'noise': len(noise), 'text_on': meta['redacted'] == 0 and any(
        r['text'] for p in parts for r in p['rows']), 'first': lines[0]['t'] if lines else None, 'last': lines[-1]['t'] if lines else None})
    return {'meta': meta, 'parts': parts, 'noise': noise, 'unmatched_mt': unmatched}


def classify(p: dict) -> list[str]:
    """発話の出来事を、学習データ作りの観点で分類する（複数つくことがある）。"""
    kinds = {n['kind'] for n in p['notes']}
    cats = []
    wrote = [r for r in p['rows'] + p.get('rows_first', []) if (r['chars'] or 0) > 0]
    if kinds & {'drop_silence', 'drop_noise', 'no_speech'}:
        cats.append('silence_wrote' if wrote else 'silence')  # 無音・雑音なのに何か書いた = 無音幻覚の実例
    if kinds & {'drop_unsure', 'drop_made_up'}:
        cats.append('unsure')
    if kinds & {'lang_ne_retranscribe'}:
        cats.append('lang_ne')
    if kinds & {'lang_ja_counting', 'lang_other_kept'}:
        cats.append('lang_conflict')
    if p.get('again') or 'retry_no_prompt' in kinds:
        cats.append('retry')
    if 'repeat_cut' in kinds:
        cats.append('repeat')
    fin = p.get('final')
    if fin and fin.get('lang'):
        cats.append('kept_' + str(fin['lang']))
        # 2 言語で聞いて、採用されなかった側の行も文を書いていた = その言語のモデルにとっては「他言語の音声に書いてしまった」例
        if len(p['langs']) == 2:
            other = [x for x in p['langs'] if x != fin['lang']]
            rows = p.get('rows_first') or p['rows']
            for r in rows:
                if r['row'] in (1, 2) and p['langs'][r['row'] - 1] in other and (r['chars'] or 0) > 0:
                    cats.append(f"wrote_{p['langs'][r['row'] - 1]}_on_{fin['lang']}")
    elif not cats and wrote:
        cats.append('no_final')
    if p['mt']:
        cats.append('translated')
    return cats


def mine(parsed: dict) -> dict:
    """読み取った記録から、強化学習データの材料を取り出す。

    neg_audio   : 正解が「空」の実音声（雑音として保存された音・日本語と判定された発話で、ネパール語側も何か書いたもの）
    ne_kept     : 採用されたネパール語の発話（文・点数・音声名）。文は今のアプリ（Whisper）の認識なので、そのまま正解にはしない
    ne_doubt    : ネパール語側が自信なし・聞き直しになった発話（先生役のモデルで聞き直す優先候補）
    ne_sentences: 現場で実際に流れたネパール語の文（日→ネ翻訳の出力・ネ→日翻訳の入力）。合成音声の原稿の候補
    ja_as_ne    : 日本語の音声にネパール語モデルが書いた文（誤りの実例。どんな日本語がネパール語に化けるか）
    ne_suspect_ja: ネパール語として採用されたが、日本語の短い発話（数字・返事）だった疑いが強いもの
                  （日本語側の行が数字か 4 文字以下、または 1.2 秒以下。19 日の実例:「18」→「जु हाप्छी ।」）。
                  人の目（ここでは Claude）で確かめてから、正解「空」の例に回す
    """
    out = {'neg_audio': [], 'ne_kept': [], 'ne_doubt': [], 'ne_sentences': [], 'ja_as_ne': [], 'ne_suspect_ja': [], 'retry': []}
    for nz in parsed['noise']:
        out['neg_audio'].append({'audio': nz['audio'], 'why': 'noise', 'ms': nz['ms'], 'max_voicing': nz.get('max_voicing')})
    seen = set()
    for p in parsed['parts']:
        cats = p['cat']
        fin = p.get('final') or {}
        rows = p.get('rows_first') or p['rows']
        ne_rows = [r for r in (p['rows'] + p.get('rows_first', [])) if script_of(r['text']) == 'ne']
        if 'wrote_ne_on_ja' in cats or (fin.get('lang') == 'ja' and ne_rows):
            ja_text = fin.get('text') or next((r['text'] for r in rows if script_of(r['text']) == 'ja'), None)
            for r in ne_rows:
                out['ja_as_ne'].append({'audio': p['audio'], 'ja': ja_text, 'ne_wrote': r['text'], 'ne_score': r['score']})
            if p['audio']:
                out['neg_audio'].append({'audio': p['audio'], 'why': 'japanese', 'ja': ja_text, 'ja_score': fin.get('score')})
        if fin.get('lang') == 'ne' and len(p['langs']) == 2:
            ja_row = next((r for r in rows if r['row'] in (1, 2) and p['langs'][r['row'] - 1] == 'ja'), None)
            jt = (ja_row or {}).get('text') or ''
            short_ja = bool(jt) and (len(jt.strip('。、 ')) <= 4 or re.fullmatch(r'[\d０-９.,/／・]+[。]?', jt.strip()) is not None)
            if ja_row and (short_ja or (p['metrics'].get('audio_ms') or 9e9) <= 1200):
                out['ne_suspect_ja'].append({'audio': p['audio'], 'ja_row': jt or None, 'ja_score': ja_row.get('score'),
                                             'ne_final': fin.get('text') or next((r['text'] for r in p['rows'] if script_of(r['text']) == 'ne'), None),
                                             'ne_score': fin.get('score'), 'audio_ms': p['metrics'].get('audio_ms'),
                                             'ja_of_ne': next((m['out'] for m in p['mt'] if m['pair'].startswith('ne->')), None)})
        if fin.get('lang') == 'ne':
            text = fin.get('text') or next((r['text'] for r in p['rows'] if script_of(r['text']) == 'ne'), None)
            rec = {'audio': p['audio'], 'text': text, 'score': fin.get('score'), 'cats': cats,
                   'ja': next((m['out'] for m in p['mt'] if m['pair'].startswith('ne->')), None)}
            (out['ne_doubt'] if ('retry' in cats or 'unsure' in cats or (fin.get('score') or 0) < 0.6) else out['ne_kept']).append(rec)
        elif 'ne' in p['langs'] and ('unsure' in cats or 'no_final' in cats) and p['audio']:
            out['ne_doubt'].append({'audio': p['audio'], 'text': next((r['text'] for r in ne_rows), None),
                                    'score': next((r['score'] for r in ne_rows), None), 'cats': cats, 'ja': None})
        if 'retry' in cats and p['audio']:
            out['retry'].append({'audio': p['audio'], 'first': [r['text'] for r in p.get('rows_first', [])],
                                 'second': [r['text'] for r in p['rows']]})
        for m in p['mt']:
            for side, lang in ((m['out'], m['pair'].split('->')[1]), (m['in'], m['pair'].split('->')[0])):
                if lang == 'ne' and side and script_of(side) == 'ne' and side not in seen:
                    seen.add(side)
                    out['ne_sentences'].append({'text': side, 'from': 'mt_out' if side is m['out'] else 'mt_in',
                                                'other': m['in'] if side is m['out'] else m['out']})
    for m in parsed['unmatched_mt']:
        if m['pair'].endswith('->ne') and m['out'] and script_of(m['out']) == 'ne' and m['out'] not in seen:
            seen.add(m['out'])
            out['ne_sentences'].append({'text': m['out'], 'from': 'mt_out', 'other': m['in']})
    return out


def summary(parsed: dict, mined: dict | None = None) -> dict:
    """数字だけの要約（文章を含まない。画面や実行ログに出してよい）。"""
    from collections import Counter
    c = Counter(k for p in parsed['parts'] for k in p['cat'])
    notes = Counter(n['kind'] for p in parsed['parts'] for n in p['notes'])
    langs = Counter('+'.join(p['langs']) or '?' for p in parsed['parts'])
    s = {'meta': parsed['meta'], 'by_category': dict(c.most_common()), 'by_note': dict(notes.most_common()),
         'by_langs': dict(langs.most_common()), 'with_audio': sum(1 for p in parsed['parts'] if p['audio']),
         'translations': sum(len(p['mt']) for p in parsed['parts']) + len(parsed['unmatched_mt'])}
    if mined is not None:
        s['mined'] = {k: len(v) for k, v in mined.items()}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--out', default='')
    ap.add_argument('--summary', action='store_true', help='数字だけの要約を表示（文章は出さない）')
    a = ap.parse_args()
    text = '\n'.join(open(p, encoding='utf-8', errors='replace').read() for p in a.logs)
    parsed = parse(text)
    mined = mine(parsed)
    if a.out:
        json.dump({'parsed': parsed, 'mined': mined}, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False)
    if a.summary or not a.out:
        json.dump(summary(parsed, mined), sys.stdout, ensure_ascii=False, indent=1)
        print()


if __name__ == '__main__':
    main()
