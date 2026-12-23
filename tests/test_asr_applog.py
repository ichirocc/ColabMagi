"""アプリのログの読み取り（asr/applog.py）。行はアプリのソース（Recognizer.java など）の書式どおりに組み立てる。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import applog as al  # noqa: E402


def L(t, tag, msg, tid=5678):
    pad = tag.ljust(8) if len(tag) < 8 else tag
    return f'12-19 {t}  1234  {tid} I {pad}: {msg}'


def sample():
    ne_bad, ja1 = 'जु हाप्छी ।', 'はい、頭上がります'
    ne_mt = 'हजुर, टाउको माथि उठ्छ।'
    lines = [
        '=== 直近のクラッシュ ===', '(なし)', '--- settings ---', 'logConversationText=true',
        # 1) 日本語の「18」がネパール語として採用された例（2 言語で聞く → ネパール語モデルで聞き直し）
        L('13:50:01.100', 'result', 'audio: Download/MagiTranslator/asr_20261219_135001_050_ja+ne.m4a'),
        L('13:50:02.300', 'result', 'result 1: 18'),
        L('13:50:02.300', 'result', 'result 2: ' + ne_bad),
        L('13:50:02.301', 'result', 'score 1: 0.52'),
        L('13:50:02.301', 'result', 'score 2: 0.61'),
        L('13:50:02.305', 'result', 'language detection chose ne: re-transcribing with the Nepali model'),
        L('13:50:03.900', 'result', 'result: ' + ne_bad),
        L('13:50:03.900', 'score', 'score: 0.58'),
        L('13:50:03.905', 'metrics', 'asr seq=41 lang=ja+ne audio_ms=900 ms=2800 rtf=3.11 enc_frames=45 dec_steps=12 dec_ms=300 cpu_split=on'),
        L('13:50:03.906', 'metrics', f'asr_out id={al.java_id(ne_bad)} lang=ne score=0.58 chars={len(ne_bad)}'),
        L('13:50:04.800', 'result', f'Translation output (ne->ja): じゅうはっち。  <= input: {ne_bad}', tid=5690),
        L('13:50:04.801', 'metrics', f'translation id={al.java_id(ne_bad)} pair=ne->ja ms=850 in_chars=10 out_chars=7 engine=plamo', tid=5690),
        # 2) 日本語の発話。Gemini Nano にも同じ音声を聞かせた比較つき。翻訳は次の発話の音声行より後に出る
        L('13:51:10.000', 'result', 'audio: Download/MagiTranslator/asr_20261219_135109_900_ja.m4a'),
        L('13:51:10.400', 'result', 'result: ' + ja1),
        L('13:51:10.400', 'score', 'score: 0.91'),
        L('13:51:10.410', 'metrics', 'asr engine=parakeet lang=ja overlap=0 audio_ms=1800 ms=400 rtf=0.22'),
        L('13:51:10.420', 'metrics', f'asr_out id={al.java_id(ja1)} lang=ja score=0.91 chars={len(ja1)}'),
        L('13:51:11.200', 'ab_compare', 'kind=asr kept=1 audio_ms=1800 parakeet_ms=400 gemini_ms=1100 same=false diff=3', tid=5701),
        L('13:51:11.200', 'ab_compare', 'parakeet: ' + ja1, tid=5701),
        L('13:51:11.200', 'ab_compare', 'gemini:   はい 頭 上がります', tid=5701),
        # 3) 雑音として保存された音 と、無音なのに書いた例
        L('13:52:00.000', 'result', 'noise audio: Download/MagiTranslator/asr_20261219_135159_000_noise.m4a, 1400 ms, speech reads 1, voiced reads 3, max voicing 0.31'),
        L('13:52:05.000', 'result', 'audio: Download/MagiTranslator/asr_20261219_135204_000_ne.m4a'),
        L('13:51:11.900', 'result', f'Translation output (ja->ne): {ne_mt}  <= input: {ja1}', tid=5690),
        L('13:52:06.000', 'result', 'result: धन्यवाद'),
        L('13:52:06.000', 'score', 'score: 0.33'),
        L('13:52:06.001', 'result', 'dropped as silence: no_speech=0.81, score 0.33'),
        # 4) 自信がなくてプロンプトなしで聞き直した例（ベッドの操作音と重なった 19 日の実例）
        L('13:53:00.000', 'result', 'audio: Download/MagiTranslator/asr_20261219_135259_000_ja.m4a'),
        L('13:53:00.500', 'result', 'result: ありがとうが寝ます。'),
        L('13:53:00.500', 'score', 'score: 0.42'),
        L('13:53:00.501', 'result', 'prompted and unsure (score 0.42 < 0.5, 10 chars): transcribed again without the prompt'),
        L('13:53:00.600', 'result', 'audio: Download/MagiTranslator/asr_20261219_135259_000_ja.m4a (again, no prompt)'),
        L('13:53:01.200', 'result', 'result: ' + ja1),
        L('13:53:01.200', 'score', 'score: 0.71'),
        # 5) 日本語が採用され、ネパール語側も何か書いていた例（ネパール語モデルにとっては他言語の音声）
        L('13:54:00.000', 'result', 'audio: Download/MagiTranslator/asr_20261219_135359_000_ja+ne.m4a'),
        L('13:54:01.000', 'result', 'result 1: 40'),
        L('13:54:01.000', 'result', 'result 2: डोङ जित ।'),
        L('13:54:01.001', 'result', 'score 1: 0.88'),
        L('13:54:01.001', 'result', 'score 2: 0.41'),
        L('13:54:01.002', 'result', 'Japanese row is counting only: Japanese, the Nepali row not used'),
        L('13:54:01.010', 'metrics', f'asr_out id={al.java_id("40")} lang=ja score=0.88 chars=2'),
        '=== 会話ログ（保存分・新しい順に下） ===',
        # 共有テキストでは同じ行がもう一度入る
        L('13:50:02.300', 'result', 'result 1: 18'),
        L('13:50:02.300', 'result', 'result 2: ' + ne_bad),
        L('13:50:03.900', 'result', 'result: ' + ne_bad),
    ]
    return '\n'.join(lines), ne_bad, ja1, ne_mt


def test_java_id():
    # Java: "abc".hashCode() = 96354 → 0x017862 / "" → 0 / 前後の空白は落とす / サロゲートペアは UTF-16 単位で数える
    assert al.java_id('abc') == '017862' and al.java_id('  abc\n') == '017862' and al.java_id('') == '000000' and al.java_id(None) == '-'
    assert al.java_id('あ') == f'{0x3042:06x}'
    assert al.java_id('😀') == f'{(31 * 0xD83D + 0xDE00) & 0xFFFFFF:06x}'


def test_parse_parts():
    text, ne_bad, ja1, ne_mt = sample()
    r = al.parse(text)
    assert r['meta']['dup'] == 3 and r['meta']['text_on'] and r['meta']['parts'] == 5 and r['meta']['noise'] == 1
    p1, p2, p3, p4, p5 = r['parts']
    # 1) 聞き直し前の 2 行は rows_first、聞き直し後が rows。採用はネパール語。翻訳も付く
    assert p1['langs'] == ['ja', 'ne'] and [x['text'] for x in p1['rows_first']] == ['18', ne_bad]
    assert [x['score'] for x in p1['rows_first']] == [0.52, 0.61]
    assert p1['rows'][0]['text'] == ne_bad and p1['rows'][0]['score'] == 0.58
    assert p1['final']['lang'] == 'ne' and p1['final']['text'] == ne_bad and p1['metrics']['audio_ms'] == 900
    assert p1['mt'][0]['pair'] == 'ne->ja' and p1['mt'][0]['engine'] == 'plamo' and 'lang_ne' in p1['cat'] and 'kept_ne' in p1['cat']
    # 2) Gemini との比較と、後から出た翻訳が正しい発話に付く
    assert p2['ab'][0]['gemini'] == 'はい 頭 上がります' and p2['ab'][0]['parakeet'] == ja1 and p2['ab'][0]['same'] == 'false'
    assert p2['mt'] and p2['mt'][0]['out'] == ne_mt and not p3['mt']
    # 3) 無音なのに書いた
    assert p3['langs'] == ['ne'] and 'silence_wrote' in p3['cat'] and p3['rows'][0]['text'] == 'धन्यवाद'
    assert r['noise'][0]['audio'].endswith('_noise.m4a') and r['noise'][0]['ms'] == 1400 and r['noise'][0]['max_voicing'] == 0.31
    # 4) 聞き直し
    assert p4['again'] and p4['rows_first'][0]['text'] == 'ありがとうが寝ます。' and p4['rows'][0]['text'] == ja1 and 'retry' in p4['cat']
    # 5) 日本語が採用、ネパール語側も書いていた
    assert p5['final']['lang'] == 'ja' and 'wrote_ne_on_ja' in p5['cat'] and 'lang_conflict' in p5['cat']


def test_mine_and_summary():
    text, ne_bad, ja1, ne_mt = sample()
    r = al.parse(text)
    m = al.mine(r)
    neg = {(x['audio'], x['why']) for x in m['neg_audio']}
    assert ('asr_20261219_135159_000_noise.m4a', 'noise') in neg and ('asr_20261219_135359_000_ja+ne.m4a', 'japanese') in neg
    assert m['ja_as_ne'][0]['ja'] == '40' and m['ja_as_ne'][0]['ne_wrote'] == 'डोङ जित ।'
    # 「18」→ ネパール語として採用: 疑い例に入る（日本語側が数字・0.9 秒）
    s = m['ne_suspect_ja'][0]
    assert s['ja_row'] == '18' and s['ne_final'] == ne_bad and s['audio_ms'] == 900 and s['ja_of_ne'] == 'じゅうはっち。'
    assert [x['text'] for x in m['ne_sentences']] == [ne_bad, ne_mt] or {x['text'] for x in m['ne_sentences']} == {ne_bad, ne_mt}
    assert m['retry'][0]['first'] == ['ありがとうが寝ます。'] and m['retry'][0]['second'] == [ja1]
    sm = al.summary(r, m)
    blob = __import__('json').dumps(sm, ensure_ascii=False)
    assert ne_bad not in blob and ja1 not in blob and sm['with_audio'] == 5 and sm['mined']['neg_audio'] == 2


def test_redacted_and_plain_result_lines():
    lines = [
        L('10:00:00.000', 'result', 'result: <redacted 12 chars>'),
        L('10:00:00.000', 'score', 'score: 0.8'),
        L('10:00:00.010', 'metrics', 'asr_out id=0a1b2c lang=ne score=0.8 chars=12'),
        L('10:00:01.000', 'result', 'Translation output (ne->ja): <redacted 9 chars>  <= input: <redacted 12 chars>'),
        L('10:00:01.001', 'metrics', 'translation id=0a1b2c pair=ne->ja ms=700 in_chars=12 out_chars=9 engine=plamo'),
        # 音声の保存がオフ: result の行が発話の切れ目になる
        L('10:00:05.000', 'result', 'result: <redacted 5 chars>'),
        L('10:00:05.000', 'score', 'score: 0.2'),
        L('10:00:05.001', 'result', 'dropped: too unsure (score 0.2 < 0.35)'),
        '2026-12-19 10:00:09.000  1234  5678 I result  : result (gemini): <redacted 7 chars>',
    ]
    r = al.parse('\n'.join(lines))
    assert not r['meta']['text_on'] and r['meta']['parts'] == 3
    a, b, c = r['parts']
    assert a['rows'][0]['text'] is None and a['rows'][0]['chars'] == 12 and a['final']['id'] == '0a1b2c' and a['final']['lang'] == 'ne'
    assert a['mt'][0]['in_chars'] == 12 and a['mt'][0]['engine'] == 'plamo'
    assert 'unsure' in b['cat'] and c['rows'][0]['engine'] == 'gemini'
    assert al.script_of('नमस्ते') == 'ne' and al.script_of('はい') == 'ja' and al.script_of('OK') == 'other' and al.script_of('はい नमस्ते') == 'mix'
