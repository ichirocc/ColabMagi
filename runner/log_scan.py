"""Kaggle の実行ログから、警告・異常・判定に関わる行だけを抜き出して表示する（kaggle-status.yml の show_log）。
Kaggle のログ（JSON 断片の並び）でも、保存済みの本文（logs/*.txt）でも読める。同じ内容の行は1回だけ出す。"""
import json
import re
import sys

PAT = re.compile(r'⚠|❌|🛑|Traceback|Error|error:|OutOfMemory|OOM|NaN|\bnan\b|失敗|省略|見つかりません|打ち切|一時停止|'
                 r'不採用|採用|昇格|見送り|RESULT|番犬|freeze|変わっています|劣化|退行')
IGNORE = re.compile(r'SyntaxWarning: invalid escape sequence|FutureWarning|DeprecationWarning|UserWarning: .*fan_in_fan_out|'
                    r'warnings\.warn\(|following kwargs may not be supported')


def lines(path: str):
    raw = open(path, encoding='utf-8', errors='replace').read()
    frags = [m.group(1) for m in re.finditer(r'"data":"((?:[^"\\]|\\.)*)"', raw)]
    if frags:
        text = ''
        for f in frags:
            try:
                text += json.loads('"' + f + '"')
            except ValueError:
                pass
    else:
        text = raw
    return text.replace('\r', '\n').splitlines()


def main() -> None:
    for path in sys.argv[1:]:
        try:
            ls = lines(path)
        except OSError:
            continue
        print(f'\n===== {path}（{len(ls)} 行） =====')
        seen = set()
        for ln in ls:
            s = ln.strip()
            if not s or IGNORE.search(s) or not PAT.search(s):
                continue
            key = re.sub(r'\d+', '#', s)[:120]
            if key in seen:
                continue
            seen.add(key)
            print(s[:400])


if __name__ == '__main__':
    main()
