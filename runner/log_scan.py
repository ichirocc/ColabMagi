"""Kaggle の実行ログから、警告・異常・判定に関わる行だけを抜き出して表示する（kaggle-status.yml の show_log）。
Kaggle のログ（JSON 断片の並び）でも、保存済みの本文（logs/*.txt）でも読める。同じ内容の行は1回だけ出す。"""
import json
import re
import sys

PAT = re.compile(r'GPU: |⚡|OPSD|Phase3:CPO\] (採用|見送り)|🧮|⚠|❌|🛑|Traceback|Error|error:|OutOfMemory|OOM|NaN|\bnan\b|失敗|省略|見つかりません|打ち切|一時停止|'
                 r'不採用|採用|昇格|見送り|RESULT|番犬|freeze|変わっています|劣化|退行')
IGNORE = re.compile(r'SyntaxWarning: invalid escape sequence|FutureWarning|DeprecationWarning|UserWarning: .*fan_in_fan_out|'
                    r'warnings\.warn\(|following kwargs may not be supported')


def _fix(t: str) -> str:
    """kaggle CLI が UTF-8 を Latin-1 として出したもの（文字化け）を戻す。"""
    try:
        return t.encode('latin-1').decode('utf-8')
    except (UnicodeEncodeError, UnicodeDecodeError):
        return t


def lines(path: str):
    raw = open(path, encoding='utf-8', errors='replace').read()
    out = []
    for ln in raw.replace('\r', '\n').splitlines():
        ln = _fix(ln)
        ms = list(re.finditer(r'"data":"((?:[^"\\]|\\.)*)"?', ln))
        if ms:  # Kaggle のログの JSON 断片 → 本文だけにする
            for m in ms:
                try:
                    out.extend(json.loads('"' + m.group(1) + '"').replace('\r', '\n').splitlines())
                except ValueError:
                    out.append(m.group(1))
        else:
            out.append(ln)
    return out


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
