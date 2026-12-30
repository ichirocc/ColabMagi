"""Kaggle GPU 枠の共有台帳（翻訳・ASR など複数のスレッド／ワークフローが同じ Kaggle アカウントの GPU を取り合わないため）。

台帳はこのリポジトリの専用ブランチ `kaggle-ledger` の ledger.json（GitHub API の「sha つき書き込み」で compare-and-swap。
同時に書いても片方は失敗してやり直すので、壊れない・二重予約しない）。依存なし（標準ライブラリ＋gh CLI）。

ルール（ledger.json の "policy" が正。無ければ DEFAULT_POLICY）:
  - 週（Kaggle の GPU 枠がリセットされる土曜 00:00 UTC から）の合計 = 使用済み＋実行中の予約。予約は起動前に取る
  - 合計が week_hours − margin_hours を超える予約は断る（＝Kaggle の枠切れで途中停止しない）
  - 持ち主ごとの上限 caps[owner]。ただし相手が今週使っていない分は borrow=true なら借りられる（木曜以降）
  - 1 つの持ち主が同時に持てる予約は 1 つ（同じノートブックの二重起動を防ぐ）。古い予約（期限切れ）は自動で無効
  - 終わったら実際の時間で確定（release）。確定できなかった予約は期限（expected+1h）で「予定どおり使った」とみなす

  python gpu_ledger.py reserve --owner asr --hours 11 --run RUN_ID    → 0: 取れた / 3: 枠なし / 4: 二重
  python gpu_ledger.py release --owner asr --run RUN_ID --used 7.4
  python gpu_ledger.py status
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import subprocess
import sys
import time

BRANCH = 'kaggle-ledger'
PATH = 'ledger.json'
DEFAULT_POLICY = {  # 翻訳スレッドと合意（2026-12-20）: 翻訳 12h / ASR 16h / 予備 2h
    'week_hours': 30.0,     # Kaggle 無料 GPU の週枠（目安）
    'margin_hours': 2.0,    # 予備（ログの回収などで少し超えても止まらないように）
    'caps': {'translation': 12.0, 'asr': 16.0},
    'borrow': True,         # 相手の上限のうち、今週まだ使われていない分を借りられる
    'borrow_from_weekday': 3,  # 木曜（0=月）以降だけ借りられる（週の前半は各自の取り分を守る）
}
EXIT_NO_QUOTA, EXIT_DUP = 3, 4
# 台帳を作る前の使用実績（台帳が無いときだけ最初に書き込む）。2026-12-19 週は翻訳が約 25h 使用（翻訳スレッドの申告）
BOOTSTRAP = [{'owner': 'translation', 'used': 25.0, 'start': '2026-12-19T00:00:00+00:00', 'note': 'before ledger (approx)'}]


def _repo() -> str:
    return os.environ.get('GITHUB_REPOSITORY', 'ichirocc/ColabMagi')


def _gh(args: list[str], inp: str | None = None) -> tuple[int, str]:
    p = subprocess.run(['gh', 'api'] + args, input=inp, capture_output=True, text=True)
    return p.returncode, (p.stdout or '') + (p.stderr or '')


def week_start(now: dt.datetime) -> dt.datetime:
    d = now.astimezone(dt.timezone.utc)
    back = (d.weekday() - 5) % 7  # 土曜 = 5
    s = (d - dt.timedelta(days=back)).replace(hour=0, minute=0, second=0, microsecond=0)
    return s


def load() -> tuple[dict, str | None]:
    rc, out = _gh([f'repos/{_repo()}/contents/{PATH}?ref={BRANCH}'])
    if rc != 0:
        if 'Not Found' not in out and '404' not in out:
            raise RuntimeError(f'台帳を読めません（GitHub の一時的な不調？）: {out[:200]}')  # 読めないのに空とみなして予約しない
        seed = [{'owner': b['owner'], 'run': 'seed:' + b['note'], 'kernel': '', 'hours': b['used'], 'start': b['start'],
                 'expires': b['start'], 'used': b['used']} for b in BOOTSTRAP]
        return {'policy': DEFAULT_POLICY, 'entries': seed}, None
    d = json.loads(out)
    return json.loads(base64.b64decode(d['content']).decode('utf-8')), d['sha']


def _ensure_branch():
    rc, _ = _gh([f'repos/{_repo()}/branches/{BRANCH}'])
    if rc == 0:
        return
    rc, out = _gh([f'repos/{_repo()}/commits?per_page=1'])
    sha = json.loads(out)[0]['sha']
    _gh(['-X', 'POST', f'repos/{_repo()}/git/refs', '-f', f'ref=refs/heads/{BRANCH}', '-f', f'sha={sha}'])


def save(doc: dict, sha: str | None, msg: str) -> bool:
    body = {'message': msg, 'branch': BRANCH,
            'content': base64.b64encode(json.dumps(doc, ensure_ascii=False, indent=1).encode()).decode()}
    if sha:
        body['sha'] = sha
    rc, out = _gh(['-X', 'PUT', f'repos/{_repo()}/contents/{PATH}', '--input', '-'], json.dumps(body))
    if rc != 0:
        print('台帳の書き込みに失敗（他と同時に書いた可能性。読み直してやり直す）:', out[:300], file=sys.stderr)
    return rc == 0


def _hours(e: dict, now: dt.datetime) -> float:
    """その予約・実績が今週の枠から使う時間。実行中は「予定時間」で数える（終わるまで枠を確保）。"""
    if e.get('used') is not None:
        return float(e['used'])
    return float(e['hours'])


def _active(e: dict, now: dt.datetime) -> bool:
    if e.get('used') is not None:
        return False
    exp = dt.datetime.fromisoformat(e['expires'])
    return now < exp


def usage(doc: dict, now: dt.datetime) -> dict:
    ws = week_start(now)
    per = {}
    for e in doc.get('entries', []):
        if dt.datetime.fromisoformat(e['start']) >= ws:
            per[e['owner']] = per.get(e['owner'], 0.0) + _hours(e, now)
    return per


def allowance(doc: dict, owner: str, now: dt.datetime) -> tuple[float, str]:
    pol = {**DEFAULT_POLICY, **doc.get('policy', {})}
    per = usage(doc, now)
    total = sum(per.values())
    margin = 0.0 if os.environ.get('LEDGER_NO_MARGIN') else pol['margin_hours']   # 週の最後の短い試しだけ（両方のスレッドが同意したとき）
    left_week = pol['week_hours'] - margin - total
    caps = pol['caps']
    mine = caps.get(owner, 0.0) - per.get(owner, 0.0)
    why = f'今週 合計 {total:.1f}h / {pol["week_hours"]}h（{", ".join(f"{k} {v:.1f}h" for k, v in sorted(per.items()))}）'
    if pol.get('borrow') and now.weekday() >= pol.get('borrow_from_weekday', 3) % 7 and now.weekday() < 5:
        others = sum(max(0.0, caps.get(k, 0.0) - per.get(k, 0.0)) for k in caps if k != owner)
        mine += others
        why += '・木〜金は相手の未使用分も借用可'
    return max(0.0, min(left_week, mine)), why


KAGGLE_MARGIN_H = 0.5  # Kaggle の実残りから引く安全幅（終了処理・保存の時間ぶん）


def kaggle_remaining() -> tuple[float, str] | None:
    """Kaggle から今週の GPU 残り時間を直接読む（kaggle CLI 2.2.5 以上の quota_view）。
    読めなければ None（台帳だけで判断する）。実行中のノートブックの予約時間（time_reserved）も引く。"""
    if os.environ.get('LEDGER_NO_KAGGLE'):
        return None
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate()
        q = api.quota_view().gpu_quota
        if q is None or q.total_time_allowed is None:
            return None
        total = q.total_time_allowed.total_seconds() / 3600
        used = (q.time_used.total_seconds() if q.time_used else 0) / 3600
        resv = (q.time_reserved.total_seconds() if q.time_reserved else 0) / 3600
        rem = max(0.0, total - used - resv)
        return rem, f'Kaggle 実績 使用 {used:.2f}h・実行中予約 {resv:.2f}h / {total:.0f}h → 残り {rem:.2f}h'
    except Exception as ex:  # 古い CLI・認証なし・通信失敗は台帳だけで続ける
        print(f'ℹ️ Kaggle の残り時間は読めませんでした（台帳だけで判断）: {type(ex).__name__}: {str(ex)[:120]}')
        return None


def reserve(owner: str, hours: float, run: str, kernel: str = '', min_hours: float | None = None) -> int:
    """hours を予約する。min_hours を渡すと、枠が足りないときは「使える分（min_hours 以上なら）」で予約する。
    取れた時間は標準出力の最後の行 GRANTED=<h> と、GITHUB_OUTPUT の granted=<h> に出す。"""
    _ensure_branch()
    for attempt in range(8):
        now = dt.datetime.now(dt.timezone.utc)
        doc, sha = load()
        doc.setdefault('policy', DEFAULT_POLICY)
        doc.setdefault('entries', [])
        dup = [e for e in doc['entries'] if e['owner'] == owner and _active(e, now) and e.get('run') != run
               and (not kernel or not e.get('kernel') or e.get('kernel') == kernel)]
        if dup:
            print(f'⛔ {owner} には実行中の予約があります（run {dup[0].get("run")}、期限 {dup[0]["expires"]}）。二重起動しません')
            return EXIT_DUP
        if any(e.get('run') == run and e['owner'] == owner and _active(e, now) for e in doc['entries']):
            print('✅ この実行の予約は取得済み')
            _granted(next(e['hours'] for e in doc['entries'] if e.get('run') == run and e['owner'] == owner))
            return 0
        can, why = allowance(doc, owner, now)
        if attempt == 0:
            kr = kaggle_remaining()
        if kr is not None:
            print(f'ℹ️ {kr[1]}')
            if kr[0] - KAGGLE_MARGIN_H < can:
                can = max(0.0, kr[0] - KAGGLE_MARGIN_H)
                why += f'；Kaggle の実際の残りで上限 {can:.1f}h'
        want = hours
        if want > can:
            if min_hours is not None and can >= min_hours:
                want = round(can, 2)
                print(f'ℹ️ 枠が少ないので {want:.1f}h だけ予約します（希望 {hours:.1f}h）')
            else:
                print(f'⛔ GPU 枠が足りません: 必要 {hours:.1f}h > 使える {can:.1f}h（{why}）')
                return EXIT_NO_QUOTA
        hours = want
        doc['entries'].append({'owner': owner, 'run': run, 'kernel': kernel, 'hours': hours,
                               'start': now.isoformat(), 'expires': (now + dt.timedelta(hours=hours + 1)).isoformat(),
                               'used': None})
        # 古い週の記録は捨てる（4 週ぶん残す）
        cut = week_start(now) - dt.timedelta(days=28)
        doc['entries'] = [e for e in doc['entries'] if dt.datetime.fromisoformat(e['start']) >= cut]
        if save(doc, sha, f'reserve {owner} {hours}h run {run}'):
            print(f'✅ GPU 枠を予約: {owner} {hours:.1f}h（{why}）')
            _granted(hours)
            return 0
        time.sleep(3 + 2 * attempt)
    print('⛔ 台帳を更新できませんでした')
    return 1


def _granted(h: float):
    print(f'GRANTED={h}')
    gh = os.environ.get('GITHUB_OUTPUT')
    if gh:
        with open(gh, 'a') as f:
            f.write(f'granted={h}\n')


def release(owner: str, run: str | None, used: float | None, kernel: str = '') -> int:
    """実績で確定。run を省くと、その持ち主の未確定の予約すべて（attach で別の実行が回収した場合）。
    kernel を渡すと、その kernel の予約だけ（同じ持ち主で別の kernel が並んで動いているとき）。"""
    for attempt in range(8):
        now = dt.datetime.now(dt.timezone.utc)
        doc, sha = load()
        hit = [e for e in doc.get('entries', []) if e['owner'] == owner and (not run or e.get('run') == run)
               and (not kernel or e.get('kernel') == kernel) and e.get('used') is None]
        if not hit:
            print('（確定する予約なし）')
            return 0
        for e in hit:
            e['used'] = float(used) if used is not None else \
                round((now - dt.datetime.fromisoformat(e['start'])).total_seconds() / 3600, 2)
            e['end'] = now.isoformat()
        if save(doc, sha, f'release {owner} run {run} used {hit[0]["used"]}h'):
            print(f'✅ 実績で確定: {owner} {hit[0]["used"]:.2f}h')
            return 0
        time.sleep(3 + 2 * attempt)
    return 1


def status() -> int:
    now = dt.datetime.now(dt.timezone.utc)
    doc, _ = load()
    for owner in sorted({*doc.get('policy', DEFAULT_POLICY).get('caps', {}), *usage(doc, now)}):
        can, why = allowance(doc, owner, now)
        print(f'{owner}: あと {can:.1f}h 使える（{why}）')
    for e in doc.get('entries', []):
        if _active(e, now):
            print(f'  実行中の予約: {e["owner"]} run {e["run"]} {e["hours"]}h 期限 {e["expires"]}')
    kr = kaggle_remaining()
    if kr is not None:
        print(kr[1])
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('reserve'); r.add_argument('--owner', required=True); r.add_argument('--hours', type=float, required=True)
    r.add_argument('--run', required=True); r.add_argument('--kernel', default='')
    r.add_argument('--min-hours', type=float, default=None)
    rl = sub.add_parser('release'); rl.add_argument('--owner', required=True); rl.add_argument('--run', default='')
    rl.add_argument('--used', type=float, default=None); rl.add_argument('--kernel', default='')
    sub.add_parser('status')
    sd = sub.add_parser('seed', help='台帳を使い始める前の今週の使用時間を記録する')
    sd.add_argument('--owner', required=True); sd.add_argument('--used', type=float, required=True); sd.add_argument('--note', default='')
    sd.add_argument('--once', action='store_true', help='同じメモの記録が既にあれば何もしない（自動の連鎖で何度呼ばれても 1 回だけ）')
    a = ap.parse_args()
    if a.cmd == 'seed':
        _ensure_branch()
        for attempt in range(8):
            now = dt.datetime.now(dt.timezone.utc)
            doc, sha = load()
            doc.setdefault('policy', DEFAULT_POLICY); doc.setdefault('entries', [])
            if a.once and any(e.get('run') == f'seed:{a.note}' for e in doc['entries']):
                print('ℹ️ この補正は記録済み'); sys.exit(0)
            doc['entries'].append({'owner': a.owner, 'run': f'seed:{a.note}', 'kernel': '', 'hours': a.used,
                                   'start': week_start(now).isoformat(), 'expires': week_start(now).isoformat(),
                                   'used': a.used, 'end': now.isoformat()})
            if save(doc, sha, f'seed {a.owner} {a.used}h'):
                print('✅ 記録しました'); sys.exit(0)
            time.sleep(3)
        sys.exit(1)
    if a.cmd == 'reserve':
        sys.exit(reserve(a.owner, a.hours, a.run, a.kernel, a.min_hours))
    if a.cmd == 'release':
        sys.exit(release(a.owner, a.run or None, a.used, a.kernel))
    sys.exit(status())


if __name__ == '__main__':
    main()
