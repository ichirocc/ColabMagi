"""AppForm.java が、アプリの Translator.java と同じ道筋のままかを照らす。

  python tools/appform/check_app.py <アプリの Translator.java>

見るのは 2 つ。合わなければ止まる（終了コード 1）。
  1. アプリが翻訳のたびに入れる値（jane.* の初期値）と、AppForm の main が入れる値
  2. AppForm が写している所（日本語とベトナム語の道、訳のあとに通す規則）で、アプリが呼ぶ jane の規則の名前。
     増えたり消えたりしたら、AppForm に足すか、写さない理由を KNOWN に書く"""
import os
import re
import sys

KNOWN = {   # 名前: AppForm にあるか、写さない理由
    'JaNumberPhrases.forVietnamese': 'あり', 'JaNumberPhrases.closed': 'あり', 'ViNormalizer.forViJa': 'あり', 'FixedTerms.add': 'あり',
    'Glossary.nameTablets': 'あり', 'ShinshuDialect.toStandard': 'あり', 'PlamoPrompt.build': 'あり', 'Traps.jaRepeats': 'あり',
    'AddedDay.without': 'あり', 'ViUnsaidSubject.drop': 'あり', 'JaTone.fit': 'あり', 'NeDigits.shown': 'あり',
    'PlamoPrompt.clean': '書いている途中の表示だけ', 'PlamoTranslator.maxTokens': '試しの設定（切）',
    'SafetyCheck.wrong': '試しの設定（切）', 'ViAnswer.checked': '直前の質問への短い答えだけ（1 文ずつの測定には無い）',
    'ReviewMarks.isMarked': '画面の印', 'ReviewMarks.record': '画面の印', 'UserGlossary.missing': '利用者の表（空）',
}
PARTS = (   # 写している所の、はじめと終わり
    ('private static String jaViRead(', '/** magi.337: sentences of'),
    ('private String translateJaViWithPlamo(', '/** Opens PLaMo and applies'),
    ('final String textToTranslate = inputLanguage != null', 'long initTime'),
    ('//magi.470: a decline that came out as a yes', 'viAnswer.asked('),
)


def app_flags(src: str) -> dict:
    return dict(re.findall(r'setProperty\("jane\.(\w+)",\s*String\.valueOf\((?:(?!setProperty)[\s\S])*?\.getBoolean\((?:(?!setProperty)[\s\S])*?,\s*(true|false)\)\)\)', src))


def our_flags(src: str) -> dict:
    out = dict(re.findall(r'System\.setProperty\("jane\.(\w+)", "(true|false)"\)', src))
    for names in re.findall(r'new String\[\]\{([^}]*)\}\) System\.setProperty\(p, "true"\)', src):
        out.update({n: 'true' for n in re.findall(r'"jane\.(\w+)"', names)})
    return out


def calls(src: str) -> set:
    found = set()
    for a, b in PARTS:
        i = src.find(a)
        j = src.find(b, i)
        if i < 0 or j < 0:
            raise ValueError(f'アプリの中に見つかりません: {a if i < 0 else b}')
        found |= set(re.findall(r'\.jane\.(?:ir\.)?([A-Z]\w+\.[a-z]\w*)\(', src[i:j]))
    return found


def check(app: str, ours: str) -> list:
    bad, want, got = [], app_flags(app), our_flags(ours)
    if len(want) != len(re.findall(r'setProperty\("jane\.', app)):
        bad.append('アプリの jane.* の初期値を読み切れません')
    bad += [f'初期値が違います: {k} アプリ {want.get(k)}、AppForm {got.get(k)}' for k in sorted(want.keys() | got.keys()) if want.get(k) != got.get(k)]
    bad += [f'AppForm に無い規則です: {c}' for c in sorted(calls(app) - KNOWN.keys())]
    return bad


if __name__ == '__main__':
    with open(sys.argv[1], encoding='utf-8') as f, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'AppForm.java'), encoding='utf-8') as g:
        faults = check(f.read(), g.read())
    print('\n'.join(faults) or 'アプリと同じ道筋です')
    sys.exit(1 if faults else 0)
