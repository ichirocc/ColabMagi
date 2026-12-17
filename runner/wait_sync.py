"""magi-store に Drive の元データが取り込まれるまで待つ（sync_from_drive.ipynb の実行待ち）。

  python runner/wait_sync.py --since 2026-12-17T21:40:00Z --need reboot_v2_care_core.jsonl --max-min 300

--since より後に magi-store が更新され、その版に --need のファイルが全部入っていたら 0 で終わる。
--max-min 分待っても来なければ 1。読むだけで、magi-store は変えない。
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import store  # noqa: E402


def _parse(s: str) -> dt.datetime:
    s = s.strip().replace('T', ' ').rstrip('Z')[:19]
    return dt.datetime.strptime(s, '%Y-%m-%d %H:%M:%S').replace(tzinfo=dt.timezone.utc)


def last_updated() -> dt.datetime | None:
    out = store._kaggle('datasets', 'list', '--mine', '--csv', '-s', store.SLUG)
    for row in csv.DictReader(io.StringIO(out)):
        if row.get('ref', '').endswith('/' + store.SLUG):
            return _parse(row['lastUpdated'])
    return None


def has_files(need) -> list[str]:
    """最新版を取ってきて、足りないファイル名を返す。"""
    with tempfile.TemporaryDirectory() as d:
        w = os.path.join(d, 'work')
        store.pull(w)
        return [n for n in need if not os.path.exists(os.path.join(w, n))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--since', required=True, help='この時刻(UTC)より後の更新を待つ')
    ap.add_argument('--need', action='append', default=[], help='取り込み後に入っているはずのファイル（複数可）')
    ap.add_argument('--max-min', type=float, default=300)
    ap.add_argument('--every-s', type=float, default=120)
    a = ap.parse_args()
    since = _parse(a.since)
    end = time.time() + a.max_min * 60
    checked = None
    while time.time() < end:
        try:
            lu = last_updated()
        except Exception as e:  # noqa: BLE001  一時的な API エラーは待ち続ける
            print('⚠️', str(e)[:200], flush=True)
            lu = None
        print(f'magi-store 最終更新: {lu}（待っているのは {since} より後）', flush=True)
        if lu and lu > since and lu != checked:
            checked = lu
            time.sleep(60)  # 新しい版が配布可能になるまで少し待つ
            try:
                miss = has_files(a.need)
            except Exception as e:  # noqa: BLE001
                print('⚠️ 取得に失敗、次の確認でやり直し:', str(e)[:200], flush=True)
                checked = None
                miss = None
            if miss == []:
                print(f'✅ 取り込みを確認（{lu}）: {", ".join(a.need) or "更新あり"}', flush=True)
                return 0
            if miss:
                print(f'… 更新はあったが、まだ入っていない: {miss}', flush=True)
        time.sleep(a.every_s)
    print('⏱️ 待ち時間切れ: Drive の元データの取り込み（tools/sync_from_drive.ipynb）がまだのようです', flush=True)
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
