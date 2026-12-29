"""アプリと同じ道筋で訳す（定型文の表・入力の書き換え・ヒント・例文・やり直し・数と打ち消しの直しまで）。

tools/phone_gap_cpu.py の app は「アプリのプロンプトの形」だけで、アプリの規則もヒントも通らない。こちらは、アプリ
（MagiTranslator）本体の jane.PlamoTranslator を Java でそのまま動かし、モデルへの問い合わせだけを llama.cpp で答える
（tools/appform/AppForm.java の説明を参照）。モデルの動かし方は、アプリの plamo_core.cpp の Engine::complete に合わせる:
貪欲、止める印は <|plamo:tag|> と <|plamo:bos|> と文末、プロンプト＋最大トークン数が 2048 を超えたら「長すぎ」。

  訳す:       python tools/app_form.py gen <作業フォルダ> <モデル.gguf> <追加学習.gguf | none> <出力.jsonl> <AppForm のクラスの置き場> [newq=100000 words=0 ...] [分割 i/n] [part=choose|final] [ids=<番号のファイル>]
  自分の文:   python tools/app_form.py own <入力.tsv> <モデル.gguf> <追加学習.gguf | none> <出力.jsonl> <AppForm のクラスの置き場>
              入力.tsv = 番号, 元の言語, 訳す言語, 文（タブ区切り）
  part = 判定問題（newq）を、choose（tools/choose_A_ids.txt）か final（tools/final_v3_ids.txt）の番号だけにする。final は 1 候補に 1 回だけ。
  ids = 判定問題（newq）を、このファイルにある番号だけにする（1 行に 1 つ、# の行は読まない）。ほかの組（words など）はそのまま。
出力の 1 行 = {id, pred, label（どの道で訳したか）, calls（モデルを呼んだ回数）, flag（アプリなら別のモデルに回す場合の理由。ここでは PLaMo の訳のまま）}

GitHub の実行ログは公開なので、問題文と訳は表示しない（数だけ）。出力.jsonl を外へ出すときは必ず暗号化する。"""
from __future__ import annotations

import collections
import ctypes
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phone_gap_cpu as G

SLOT_CTX = 2048  # アプリの PLAMO_CONTEXT_TOKENS（1 つの問い合わせの、プロンプト＋訳の上限）
STOPS = ('<|plamo:tag|>', '<|plamo:bos|>')  # アプリの PlamoPrompt.STOPS


PARTS = {'choose': 'choose_A_ids.txt', 'final': 'final_v3_ids.txt'}   # 判定問題の分け方（2026-12-30 から）。どちらにも無い番号は、分けて測るときに使わない


def read_ids(path: str) -> set:
    with open(path, encoding='utf-8') as f:
        return {ln.strip() for ln in f if ln.strip() and not ln.startswith('#')}


def esc(s: str) -> str:
    return s.replace('\\', '\\\\').replace('\n', '\\n').replace('\t', '\\t').replace('\r', '\\r')


def unesc(s: str) -> str:
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == '\\' and i + 1 < len(s):
            i += 1
            out.append({'n': '\n', 't': '\t', 'r': '\r'}.get(s[i], s[i]))
        else:
            out.append(c)
        i += 1
    return ''.join(out)


class Engine(G.Llama):
    """アプリの Engine::complete と同じ止め方で、生成した文をそのまま返す。
    1 文ずつ訳す（seqs=1）: 何文かを同時に訳すと、一緒に計算する文の組み合わせで丸めが変わり、同じモデル・同じプロンプトでも
    訳が変わる（2026-12-29 実測: 140 文のうち 16 文）。アプリも 1 文ずつで、1 文ずつなら何度やっても同じ訳になる（時間は 2 割増し）。"""

    def __init__(self, model: str, lora: str | None, seqs: int = 1):
        super().__init__(model, lora, seqs=seqs, ctx_per_seq=SLOT_CTX + 8)
        L = self.L
        self.halt = {self.tokenize(s, False)[0] for s in STOPS}
        self.eog = lambda t: bool(L.llama_vocab_is_eog(self.vocab, t))

    def piece(self, t: int) -> bytes:
        buf = ctypes.create_string_buffer(256)
        n = self.L.llama_token_to_piece(self.vocab, t, buf, 256, 0, True)  # special=True: アプリと同じ
        return buf.raw[:max(n, 0)]

    def raw(self, prompts: list, max_new: list, log=None) -> list:
        """1 問につき (長すぎか, 生成した文, トークンごとの文字数)。文字数は Java の String の数え方（UTF-16）。"""
        import numpy as np
        L, B = self.L, self.batch
        mem = L.llama_get_memory(self.ctx)
        L.llama_memory_clear(mem, True)
        toks = [self.tokenize(p) for p in prompts]
        long = [not t or len(t) + m > SLOT_CTX for t, m in zip(toks, max_new)]
        order = sorted((i for i in range(len(prompts)) if not long[i]), key=lambda i: -len(toks[i]))
        gen, slots, done, n_gen, t0 = [[] for _ in prompts], {}, 0, 0, time.time()

        def put(tok, pos, sid, want):
            i = B.n_tokens
            B.token[i], B.pos[i], B.n_seq_id[i], B.logits[i] = tok, pos, 1, int(want)
            B.seq_id[i][0] = sid
            B.n_tokens = i + 1
            return i

        free = list(range(self.seqs))
        while order or slots:
            B.n_tokens, want = 0, {}
            for sid, s in slots.items():
                want[sid] = put(s['last'], s['pos'], sid, True)
                s['pos'] += 1
            while free and order and B.n_tokens + len(toks[order[0]]) <= 2048:
                i, sid = order.pop(0), free.pop()
                for j, t in enumerate(toks[i]):
                    ix = put(t, j, sid, j == len(toks[i]) - 1)
                want[sid] = ix
                slots[sid] = {'i': i, 'pos': len(toks[i])}
            rc = L.llama_decode(self.ctx, B)
            assert rc == 0, f'llama_decode={rc}'
            for sid, ix in want.items():
                s = slots[sid]
                t = int(np.ctypeslib.as_array(L.llama_get_logits_ith(self.ctx, ix), shape=(self.n_vocab,)).argmax())
                n_gen += 1
                stop = self.eog(t) or t in self.halt
                if not stop:
                    gen[s['i']].append(t)
                    s['last'] = t
                if stop or len(gen[s['i']]) >= max_new[s['i']]:
                    L.llama_memory_seq_rm(mem, sid, -1, -1)
                    del slots[sid]
                    free.append(sid)
                    done += 1
                    if log and done % log == 0:
                        dt = time.time() - t0
                        print(f'  {done}/{len(order) + len(slots) + done} 件 {dt:.0f} 秒 ({n_gen / dt:.0f} トークン/秒)', flush=True)
        out = []
        for i in range(len(prompts)):
            if long[i]:
                out.append((True, '', []))
                continue
            raw, cuts = b'', []
            for t in gen[i]:
                raw += self.piece(t)
                cuts.append(len(raw.decode('utf-8', 'ignore').encode('utf-16-le')) // 2)
            out.append((False, raw.decode('utf-8', 'ignore'), cuts))
        return out



def translate(rows: list, eng: Engine, classes: str, tmp: str, log: bool = True) -> dict:
    """rows = [(番号, 元の言語, 訳す言語, 文)] → {番号: {pred, label, calls, flag}}。Java と交互に、保留が無くなるまで回す。"""
    os.makedirs(tmp, exist_ok=True)
    f_in, f_tab, f_out, f_need = (os.path.join(tmp, n) for n in ('in.tsv', 'table.tsv', 'out.tsv', 'need.tsv'))
    open(f_tab, 'w').close()
    env = {k: v for k, v in os.environ.items() if k not in ('JAVA_TOOL_OPTIONS', '_JAVA_OPTIONS')}
    done, wait, asked, t0 = {}, list(rows), 0, time.time()
    for rnd in range(1, 61):
        with open(f_in, 'w', encoding='utf-8') as f:
            f.writelines('\t'.join((r[0], r[1], r[2], esc(r[3]))) + '\n' for r in wait)
        p = subprocess.run(['java', '-Dfile.encoding=UTF-8', '-Xss8m', '-cp', classes, 'nie.translator.rtranslator.jane.AppForm', f_in, f_tab, f_out, f_need],
                           env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert p.returncode == 0, 'Java が止まりました: ' + ' '.join(sorted({ln.split(':')[0] for ln in p.stderr.decode('utf-8', 'ignore').splitlines() if 'Exception' in ln or 'Error' in ln})[:5])
        with open(f_out, encoding='utf-8') as f:
            for ln in f:
                x = ln.rstrip('\n').split('\t')
                done[x[0]] = {'pred': unesc(x[4]), 'label': x[1], 'calls': int(x[2]), 'flag': x[3]}
        wait = [r for r in wait if r[0] not in done]
        with open(f_need, encoding='utf-8') as f:
            need = [ln.rstrip('\n').split('\t', 1) for ln in f if ln.strip()]
        if log:
            print(f'回 {rnd}: 済み {len(done)} / {len(rows)}、問い合わせ {len(need)} 件（{time.time() - t0:.0f} 秒）', flush=True)
        if not need:
            break
        ans = eng.raw([unesc(q) for _, q in need], [int(m) for m, _ in need], log=500 if log else None)
        asked += len(need)
        with open(f_tab, 'a', encoding='utf-8') as f:
            f.writelines('\t'.join((m, q, '1' if a[0] else '0', ','.join(map(str, a[2])), esc(a[1]))) + '\n' for (m, q), a in zip(need, ans))
    for r in wait:  # 60 回で終わらない文は無いはず
        done[r[0]] = {'pred': '', 'label': 'error', 'calls': 0, 'flag': 'harness:rounds'}
    if log:
        c = collections.Counter
        print(f'✅ {len(rows)} 問、モデルへの問い合わせ {asked} 件、{time.time() - t0:.0f} 秒')
        print('  道: ' + json.dumps(dict(c(d['label'] for d in done.values()).most_common()), ensure_ascii=False))
        print('  印: ' + json.dumps(dict(c(d['flag'] or '-' for d in done.values()).most_common()), ensure_ascii=False))
    return done


def write(out: str, ids: list, done: dict) -> None:
    with open(out, 'w', encoding='utf-8') as f:
        f.writelines(json.dumps({'id': i, **done[i]}, ensure_ascii=False) + '\n' for i in ids)


def gen(argv: list) -> int:
    work, model, lora, out, classes = argv[:5]
    part = next((a[5:] for a in argv[5:] if a.startswith('part=')), '')
    assert part in ('', 'choose', 'final'), 'part は choose か final'
    ids = next((a[4:] for a in argv[5:] if a.startswith('ids=')), '')
    keep = read_ids(os.path.join(os.path.dirname(os.path.abspath(__file__)), PARTS[part])) if part else None
    if ids:
        want = read_ids(ids)
        assert keep is None or want <= keep, f'ids に、{part} でない番号が {len(want - keep)} 個あります'
        keep = want
    sizes, shard = G._sizes([a for a in argv[5:] if not a.startswith(('part=', 'ids='))])
    items = [x for x in G.load_items(work, sizes)
             if x['set'] != 'newq' or keep is None or x['id'] in keep]
    if keep is not None:
        got = sum(1 for x in items if x['set'] == 'newq')
        assert got == len(keep), f'ids の {len(keep)} 問のうち、判定問題にあったのは {got} 問'
    items = items[shard[0]::shard[1]]
    done = translate([(x['id'], x['sl'], x['tl'], x['src']) for x in items], Engine(model, None if lora == 'none' else lora), classes, out + '.tmp')
    write(out, [x['id'] for x in items], done)
    return 0


def own(argv: list) -> int:
    src, model, lora, out, classes = argv[:5]
    with open(src, encoding='utf-8') as f:
        rows = [tuple(ln.rstrip('\n').split('\t')[:4]) for ln in f if ln.strip()]
    done = translate([(r[0], r[1], r[2], unesc(r[3])) for r in rows], Engine(model, None if lora == 'none' else lora), classes, out + '.tmp')
    write(out, [r[0] for r in rows], done)
    return 0


if __name__ == '__main__':
    sys.exit({'gen': gen, 'own': own}[sys.argv[1]](sys.argv[2:]))
