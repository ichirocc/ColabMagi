"""どの機械・どの言語のプログラムでも同じ答えになるかを確かめる共通の試験データ（bigtr/vectors.jsonl）を作る。

  python3 bigtr/make_vectors.py          … 作り直す
  python3 bigtr/make_vectors.py check    … 今のファイルと、この機械の計算が合うか

文は作り物だけ（会話の文・人の名前は入れない）。アプリ（Java）側も同じファイルを読んで、同じ答えになるかを試験する。
kind text  … 文の数え方と確かめの数: cp（Unicode の文字数＝取り決めの「字数」）、utf8（バイト数）、utf16（Java の length）、crc（UTF-8 の CRC32）
kind talk  … 用件と、基準の実装（proto.py、偽のモデルは「[元>先]文」を返す）の返り。上から順に同じ相手へ送る
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from proto import Hub, crc

TEXTS = [('ascii', 'OK 120/80'), ('ja', 'お薬は飲みましたか。'), ('ne', 'तपाईंलाई कस्तो छ?'), ('ne_digits', '१२३ ० ९'),
         ('vi_nfc', 'Bác có đau không ạ?'), ('vi_nfd', 'Ba\u0301c co\u0301 đau kho\u0302ng a\u0323?'),
         ('surrogate', '𠮷野家で🍚'), ('zwj', 'क्\u200dष'), ('fullwidth', '１２３　ＡＢＣ'), ('escape', '"\\/\t改行\nあり'),
         ('empty', ''), ('free60', 'あ' * 60), ('free61', 'あ' * 61), ('half_kana', 'ｶﾞｰｾﾞ')]


def build():
    rows = [{'kind': 'text', 'name': n, 'text': t, 'cp': len(t), 'utf8': len(t.encode('utf-8')),
             'utf16': len(t.encode('utf-16-le')) // 2, 'crc': crc(t)} for n, t in TEXTS]
    h = Hub([{'id': 'm1', 'size_gb': 17, 'caps': []}], lambda s, t, x, e: '[%s>%s]%s' % (s, t, x), boot='b1', own=[('ja', 'ne', 'a')])

    def talk(name, path, body, now):
        rows.append({'kind': 'talk', 'name': name, 'now': now, 'path': path, 'body': body, 'reply': h.handle(path, dict(body), now)})
    talk('準備の前は訳せない', '/translate', {'v': 1, 'id': 't0', 'src': 'ja', 'tgt': 'ne', 'text': 'はい'}, 0)
    talk('準備を頼む', '/cmd', {'v': 1, 'req': 'r1', 'cmd': 'prepare', 'args': {'model': 'm1'}, 'by': 'user'}, 1)
    for _ in range(6):
        h.advance_job(100)
    talk('様子', '/health', {'v': 1}, 2)
    talk('訳す', '/translate', {'v': 1, 'id': 't1', 'src': 'ja', 'tgt': 'ne', 'text': 'お薬は飲みましたか。'}, 3)
    talk('同じ番号をもう一度', '/translate', {'v': 1, 'id': 't1', 'src': 'ja', 'tgt': 'ne', 'text': 'お薬は飲みましたか。'}, 4)
    talk('言語は前のまま', '/translate', {'v': 1, 'id': 't2', 'text': '𠮷野家で🍚'}, 5)
    talk('確かめの数つき', '/translate', {'v': 1, 'id': 't3', 'text': 'Bác có đau không ạ?', 'src': 'vi', 'tgt': 'ja', 'sum': crc('Bác có đau không ạ?')}, 6)
    talk('確かめの数が違う', '/translate', {'v': 1, 'id': 't4', 'text': 'はい', 'sum': 1}, 7)
    talk('知らない項目は無視', '/translate', {'v': 1, 'id': 't5', 'text': 'はい', 'src': 'ja', 'tgt': 'vi', 'future_field': {'x': [1, 2]}}, 8)
    talk('知らない言語', '/translate', {'v': 1, 'id': 't6', 'text': 'はい', 'src': 'ja', 'tgt': 'xx'}, 9)
    talk('間違いのあとも言語は前のまま', '/translate', {'v': 1, 'id': 't6b', 'text': 'はい'}, 9)
    talk('知らないコマンド', '/cmd', {'v': 1, 'req': 'r2', 'cmd': 'no_such', 'args': {}, 'by': 'app'}, 10)
    talk('版が違う', '/translate', {'v': 2, 'id': 't7', 'text': 'はい'}, 11)
    talk('まとめ送り', '/x', {'v': 1, 'frames': [{'path': '/translate', 'body': {'id': 't8', 'text': '一'}}, {'path': '/translate', 'body': {'id': 't9', 'text': '二'}}]}, 12)
    return [json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows]


if __name__ == '__main__':
    out, path = build(), f'{HERE}/vectors.jsonl'
    if sys.argv[1:] == ['check']:
        old = open(path, encoding='utf-8', newline='').read().split('\n')[:-1]
        bad = [json.loads(a)['name'] for a, b in zip(old, out) if a != b]
        print(f'共通の試験データ {len(old)} 行、合わない {len(bad) + abs(len(old) - len(out))} 行', bad)
        sys.exit(1 if bad or len(old) != len(out) else 0)
    open(path, 'w', encoding='utf-8', newline='').write('\n'.join(out) + '\n')
    print(len(out), '行')
