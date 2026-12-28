"""share/RUN を読んで、各担当の枝の kernel を作るシェルを出す（gpu-share.yml から呼ぶ）。

share/RUN の書き方（# から後は無視）:
  hours 3.5                       この同居セッションの台帳の時間（長い方の学習に合わせる。予約は +0.4）
  job NAME BRANCH COMMAND...      COMMAND は担当の今の作り方。{DIR} は kernel のフォルダ、{SHA} はその枝の先頭の sha に置き換える
  spare NAME BRANCH COMMAND...    予備。job が 5 分未満で抜けて GPU が空いたときだけ入る（書き方は job と同じ）
1 行目が read なら、前の回の記録を読むだけ（kernel を作らない・台帳に触らない）。
"""
from __future__ import annotations

import re
import shlex
import sys


def parse(path: str) -> tuple[float, list[tuple[str, str, str, str]], bool]:
    hours, jobs, read = 0.0, [], False
    for i, raw in enumerate(open(path, encoding='utf-8')):
        ln = raw.split('#', 1)[0].strip()
        if not ln:
            continue
        head, _, rest = ln.partition(' ')
        if head == 'read' and not jobs and not hours:
            read = True
        elif head == 'hours':
            hours = float(rest)
        elif head in ('job', 'spare'):
            name, branch, cmd = rest.split(' ', 2)
            assert re.fullmatch(r'[A-Za-z0-9_-]+', name) and re.fullmatch(r'[A-Za-z0-9_./-]+', branch), f'{i + 1} 行目の名前か枝が読めません'
            jobs.append((name, branch, cmd, head))
    return hours, jobs, read


def main(argv: list[str]) -> int:
    hours, jobs, read = parse(argv[0])
    if '--hours' in argv:
        print(hours)
        return 0
    if read:
        print('echo "read: kernel は作りません"; : > /tmp/jobs.txt')
        return 0
    assert hours > 0 and any(k == 'job' for *_, k in jobs), 'hours と job が要ります'
    out = [': > /tmp/jobs.txt']
    for name, branch, cmd, kind in jobs:
        wt, d = f'/tmp/wt_{name}', f'/tmp/k_{name}'
        out += [f'git fetch -q origin {shlex.quote(branch)}',
                f'rm -rf {wt} && git worktree add -q --detach {wt} FETCH_HEAD',
                f'SHA=$(git -C {wt} rev-parse HEAD); echo "{name}: {branch} $SHA"',
                f'(cd {wt} && ' + cmd.replace('{DIR}', d).replace('{SHA}', '"$SHA"') + ')',
                f'echo "--{kind} {name}={d}" >> /tmp/jobs.txt']
    print('\n'.join(out))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
