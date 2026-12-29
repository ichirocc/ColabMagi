"""ドライブの parquet（音声データ）を、TPU で学習している機械の、空いている CPU で文字にする（asr/drive_parquet_asr.py の CPU 版）。

  python -m asr.drive_parquet_cpu --src /content/src.parquet --out /content/drive/MyDrive/MagiASR/x.tsv --beside /content/magi_runner.pid

- 学習を遅らせない: 使うのは物理コアの半分まで、優先順位は最低（学習が使う間は譲る）、メモリが減ったら自分が先に終わる。
- faster-whisper は言語の判定と文字起こしでエンコーダーを 2 回動かす。CPU ではここが時間の大半なので、30 秒未満の 1 件は 1 回で済ませる。
- 結果の形と続きからの再開は asr/drive_parquet_asr.py と同じ。手元の TSV に書き、1 分ごとにドライブへ写す。
- --plan の順に最初の何件かで速さを測り、--fit-min 分で終わる見込みの設定を使う（どれも間に合わなければ、いちばん速いもの）。
- --beside の番号のプロセス（学習）が終わったら、そこまでを保存して終わる（機械が返されるため）。
torch は読み込まない（TPU の機械の torch は、読み込むだけで TPU につなごうとする）。
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import csv
import io
import json
import os
import shutil
import sys
import time

SR, SYNC_S, NEW_TOKENS = 16000, 60, 440
HEAD = ['行', '秒', '言語', '言語の確かさ', '文字起こし']


def half_cores(root: str = '/sys/devices/system/cpu') -> list:
    """物理コアの半分（番号の大きいほう）に入る CPU の番号。もう半分は学習だけが使う。"""
    mine, cores = sorted(os.sched_getaffinity(0)), collections.OrderedDict()
    for c in mine:
        try:
            with open(f'{root}/cpu{c}/topology/thread_siblings_list') as f:
                key = f.read().strip()
        except OSError:
            key = str(c)
        cores.setdefault(key, []).append(c)
    groups = list(cores.values())
    return sorted(c for g in groups[len(groups) - max(1, len(groups) // 2):] for c in g)


def step_back(cpus: list) -> None:
    """学習に譲る設定にする。これから作るスレッドにも引き継がれる。"""
    os.sched_setaffinity(0, cpus)
    os.nice(19)
    try:
        os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    except OSError:
        pass
    try:
        with open('/proc/self/oom_score_adj', 'w') as f:
            f.write('1000')
    except OSError:
        pass


def alive(pid_file: str) -> bool:
    try:
        with open(pid_file) as f, open(f'/proc/{int(f.read())}/stat') as g:
            return g.read().rsplit(')', 1)[1].split()[0] != 'Z'
    except (OSError, ValueError, IndexError):
        return False


def free_gb() -> float:
    with open('/proc/meminfo') as f:
        return next(int(ln.split()[1]) for ln in f if ln.startswith('MemAvailable')) / 2 ** 20


class Hearing:
    """Whisper。text() は複数のスレッドから同時に呼べる（workers 件まで並んで動く）。"""

    def __init__(self, name: str, beam: int, workers: int, threads: int, lang: str | None = None):
        from faster_whisper import BatchedInferencePipeline, WhisperModel
        self.m = WhisperModel(name, device='cpu', compute_type='int8', cpu_threads=threads, num_workers=workers)
        self.pipe, self.beam, self.lang, self.tok = BatchedInferencePipeline(model=self.m), beam, lang, {}

    def _for(self, lang: str):
        if lang not in self.tok:
            from faster_whisper.tokenizer import Tokenizer
            from faster_whisper.transcribe import get_suppressed_tokens
            t = Tokenizer(self.m.hf_tokenizer, self.m.model.is_multilingual, task='transcribe', language=lang)
            self.tok[lang] = (t, self.m.get_prompt(t, [], without_timestamps=True), get_suppressed_tokens(t, [-1]))
        return self.tok[lang]

    def text(self, x) -> tuple:
        """戻り値 = (文字, 言語, 言語の確かさ)"""
        dur = len(x) / SR
        if dur >= 30:   # 長いものは asr/drive_parquet_asr.py と同じ道（声のある所で区切る）
            segs, info = BatchedLock(self.pipe).transcribe(x, language=self.lang, batch_size=4, beam_size=self.beam, vad_filter=True, without_timestamps=False)
            return ' '.join(s.text.strip() for s in segs), info.language, info.language_probability
        from faster_whisper.audio import pad_or_trim
        m = self.m
        enc = m.encode(pad_or_trim(m.feature_extractor(x)[..., :-1]))
        token, prob = m.model.detect_language(enc)[0][0]
        lang = self.lang or token[2:-2]
        t, prompt, quiet = self._for(lang)
        r = m.model.generate(enc, [prompt], beam_size=self.beam, max_length=min(m.max_length, len(prompt) + min(NEW_TOKENS, int(60 + 40 * dur))),
                             suppress_blank=True, suppress_tokens=quiet)[0]
        return t.decode(r.sequences_ids[0]), lang, prob


def BatchedLock(pipe):
    """BatchedInferencePipeline は最後の声の時刻を自分に持つので、スレッドごとに作る。"""
    return type(pipe)(model=pipe.model)


def rows(src: str, acol: str, others: list, done: set):
    """まだ文字にしていない行を、順に (行番号, 音声のセル, ほかの列) で返す。"""
    import pyarrow.parquet as pq
    i = 0
    for batch in pq.ParquetFile(src).iter_batches(batch_size=8, columns=[acol] + others):
        n = batch.num_rows
        if any(k not in done for k in range(i, i + n)):
            for k, row in enumerate(batch.to_pylist()):
                if i + k not in done:
                    yield i + k, row[acol], [str(row[c])[:1000].replace('\t', ' ').replace('\n', ' ').replace('\r', ' ') for c in others]
        i += n


def one(ear: Hearing, item: tuple) -> tuple:
    """1 件を文字にする。戻り値 = (TSV の 1 行, 秒, 言語)"""
    from asr.drive_parquet_asr import decode
    idx, cell, extra = item
    x = decode(cell)
    if x is None or len(x) < SR // 10:
        return [idx, 0, '', '', '（音声を読めません）'] + extra, 0.0, ''
    text, lang, prob = ear.text(x)
    return [idx, f'{len(x) / SR:.1f}', lang, f'{prob:.2f}', text.strip().replace('\t', ' ').replace('\n', ' ')] + extra, len(x) / SR, lang


def read_done(path: str) -> set:
    if not os.path.exists(path):
        return set()
    with open(path, encoding='utf-8', newline='') as f:
        return {int(r[0]) for r in csv.reader(f, delimiter='\t') if r and r[0].isdigit()}


def copy_over(src: str, dst: str) -> bool:
    """ドライブへ写す。つながりが切れていても止まらない（手元の分は残り、次の回にまた写す）。"""
    try:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(src, 'rb') as f, open(dst, 'wb') as g:
            shutil.copyfileobj(f, g)
            g.flush()
            os.fsync(g.fileno())
        return True
    except OSError as e:
        print(f'⚠️ ドライブへ写せませんでした（{type(e).__name__}）。次の回にまた試します', flush=True)
        return False


def choose(plan: list, first: list, left: int, fit_min: float, workers: int, threads: int, lang: str | None) -> tuple:
    """最初の何件かで速さを測って設定を選ぶ。戻り値 = (Hearing, 設定の名前, その何件かの結果)"""
    ear = None
    for i, (name, beam) in enumerate(plan):
        ear = None  # 前のモデルのメモリを先に返す
        ear = Hearing(name, beam, workers, threads, lang)
        t0 = time.time()
        with cf.ThreadPoolExecutor(workers) as ex:
            got = list(ex.map(lambda it: one(ear, it), first))
        need = (time.time() - t0) / max(1, len(first)) * left / 60
        print(f'{name}（beam {beam}）: 1 件 {(time.time() - t0) / max(1, len(first)):.1f} 秒、残り {left} 件に約 {need:.0f} 分', flush=True)
        if need <= fit_min or i == len(plan) - 1:
            return ear, f'{name} beam {beam}', got
    raise SystemExit('設定がありません')


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--plan', default='large-v3:5,large-v3-turbo:5', help='試す設定（モデル:beam）を、良い順に')
    ap.add_argument('--fit-min', type=float, default=150)
    ap.add_argument('--max-hours', type=float, default=4.0)
    ap.add_argument('--lang', default=None)
    ap.add_argument('--threads', type=int, default=4, help='1 件に使うスレッドの数')
    ap.add_argument('--beside', default='', help='この番号のファイルのプロセスが終わったら、保存して終わる')
    ap.add_argument('--min-free-gb', type=float, default=4.0)
    ap.add_argument('--status', default='/content/whisper_status.json')
    a = ap.parse_args(argv)
    t0, cpus = time.time(), half_cores()
    step_back(cpus)
    workers = max(1, len(cpus) // a.threads)
    import pyarrow.parquet as pq
    from asr.drive_parquet_asr import audio_column

    pf = pq.ParquetFile(a.src)
    acol, total = audio_column(pf.schema_arrow), pf.metadata.num_rows
    others = [f.name for f in pf.schema_arrow if f.name != acol]
    local = os.path.splitext(a.src)[0] + '.tsv'
    if os.path.exists(a.out) and len(read_done(a.out)) > len(read_done(local)):
        shutil.copyfile(a.out, local)
    done = read_done(local)
    print(f'件数 {total}、音声の列 {acol}、ほかの列 {len(others)} 本、前回までに {len(done)} 件。CPU {len(cpus)} 個（{workers} 件ずつ並べる）', flush=True)

    st = {'total': total, 'before': len(done), 'done': len(done), 'audio_h': 0.0, 'setting': '', 'state': 'running', 'langs': {}}
    langs, secs, synced, why, n_new, base = collections.Counter(), 0.0, 0.0, '', 0, None

    def note(state: str) -> None:
        el = time.time() - (base or time.time())
        st.update(done=len(done), audio_h=round(secs / 3600, 2), state=state, langs=dict(langs.most_common(5)), minutes=round((time.time() - t0) / 60, 1),
                  left_min=round(el / n_new * (total - len(done))) if n_new and base else None)
        with open(a.status + '.part', 'w', encoding='utf-8') as f:
            json.dump(st, f, ensure_ascii=False)
        os.replace(a.status + '.part', a.status)

    def must_stop() -> str:
        if a.beside and not alive(a.beside):
            return '学習が終わったので、機械を返す前にここまでを保存します'
        if time.time() - t0 > a.max_hours * 3600:
            return '時間の上限で止めます'
        if free_gb() < a.min_free_gb:
            return '機械のメモリが減ったので、学習のために止めます'
        return ''

    note('running')
    with open(local, 'a', encoding='utf-8', newline='') as fo:
        w = csv.writer(fo, delimiter='\t', lineterminator='\n')
        if not done:
            fo.truncate(0)
            w.writerow(HEAD + others)

        def put(got: tuple) -> None:
            nonlocal secs, n_new, synced
            row, s, lang = got
            w.writerow(row)
            done.add(row[0])
            secs, n_new = secs + s, n_new + 1
            if lang:
                langs[lang] += 1
            if time.time() - synced > SYNC_S:
                fo.flush()
                copy_over(local, a.out)
                note('running')
                synced = time.time()
                print(f'{len(done)}/{total} 件、音声 {secs / 3600:.2f} 時間を {(time.time() - t0) / 60:.0f} 分で（残り約 {st["left_min"]} 分）', flush=True)

        todo = rows(a.src, acol, others, frozenset(done))
        first = [it for _, it in zip(range(2 * workers), todo)]
        if first:
            plan = [(p.rsplit(':', 1)[0], int(p.rsplit(':', 1)[1])) for p in a.plan.split(',')]
            ear, st['setting'], got = choose(plan, first, total - len(done), a.fit_min, workers, a.threads, a.lang)
            base = time.time()
            for g in got:
                put(g)
            base, n_new = time.time(), 0
            waiting = collections.deque()
            with cf.ThreadPoolExecutor(workers) as ex:
                for it in todo:
                    why = must_stop()
                    if why:
                        break
                    waiting.append(ex.submit(one, ear, it))
                    while len(waiting) >= workers + 2:
                        put(waiting.popleft().result())
                while waiting:
                    f = waiting.popleft()
                    if why and not f.running() and not f.done() and f.cancel():
                        continue
                    put(f.result())
    copy_over(local, a.out)
    note('stopped' if why else 'finished')
    print(f'{why or "全部終わりました"}: 今回 {len(done) - st["before"]} 件、全体 {len(done)}/{total} 件、音声 {secs / 3600:.2f} 時間、{(time.time() - t0) / 60:.0f} 分、設定 {st["setting"]}、言語 {st["langs"]}', flush=True)
    return 2 if why else 0


if __name__ == '__main__':
    sys.exit(main())
