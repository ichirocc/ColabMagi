"""kaggle kernels push の出力（標準入力）から、いま置いた回の番号を出す。読めなければ何も出さない。

番号が分かれば owner/kernel/番号 で、その回の状態と出力だけを読める（同じ名前の前の回と取りちがえない）。
"""
import re
import sys


def version(text: str) -> str:
    m = re.search(r'Kernel version (\d+) successfully pushed', text)
    return m[1] if m else ''


if __name__ == '__main__':
    print(version(sys.stdin.read()))
