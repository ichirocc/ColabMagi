"""大きな翻訳モデルを Colab の GPU で動かし、訳の良さと速さを測る（スマホの「Colab で訳すモード」の机上の比べ、2026-12-29）。

  python asr/colab_bigtr.py run --max-hours 1.2     # Colab の中で（asr/colab_cell.py が asr/colab_runs/<名前>.json の program を見て呼ぶ）
  python asr/colab_bigtr.py one <モデル> <入力.tsv> <出力.jsonl> <計時.json>   # 1 つのモデル（GPU を確実に空けるため、モデルごとに別のプロセス）

入力: 判定の担当の文（番号, 元の言語, 訳す言語, 文）を、非公開の置き場 magi-bigtr-drop の BIGTR_IN から取る（無ければ自分の文だけ）。
出力: モデルごとの訳 {"id","pred","model"}（out-<モデル>.jsonl）と計時（time-<モデル>.json）を tar にして、同じ置き場の res-<モデル> に置く。判定の文と訳は画面にもログにも出さない（数だけ）。
自分の文（bigtr/own.tsv、公開）は 1 文ずつ訳して時間を測り、訳もログ（暗号化した記録）に残す。
起動の時間（入れる・落とす・読み込む）も測る。「前もって落として待つ」作り（利用者 12-29）の見積もりに使う。
プロンプトは TranslateGemma の公式の形（vLLM 向け Infomaniak-AI 版の chat_template と同じ文）を、どのモデルにも使う。貪欲。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(HERE)
WORK = '/content/bigtr'
SAVED = '/content/asr_saved'   # asr/colab_cell.py が見る「保存した」印
NE_DIGITS = str.maketrans('०१२३४५६७८९', '0123456789')   # アプリの NeNumberNormalizer と同じく、ネパール語の数字は算用数字で書く

MODELS = {
    # 名前: (Hugging Face の置き場（ログイン不要）, vLLM に渡す設定)
    # 4 ビット済み（GPTQ W4A16、17 GB）: 作者の測定で bf16 と chrF++ がほぼ同じ（62.39 対 62.51）。元は Infomaniak-AI/vllm-translategemma-27b-it
    'tg27': ('upshift/infomaniak-translategemma-27b-it-W4A16', {'limit_mm_per_prompt': {'image': 0}}),
    'qwen32': ('Qwen/Qwen3-32B-AWQ', {}),
    # PFN の翻訳専用（2026-11、53 言語に ja・ne・vi を含む）。INT4 で 17.2 GB。作者は BF16 の活性で評価（--dtype bfloat16）。PLaMo Community License
    'plamo31': ('pfnet/plamo-3-translate-31b-W4A16', {'trust_remote_code': True, 'dtype': 'bfloat16'}),
    # T4（15 GB、bf16 なし）向け: 12B の 4 ビット（8.4 GB）。作者の測定で 27B とほぼ同じ（chrF++ 60.88 対 62.39）
    'tg12': ('upshift/infomaniak-translategemma-12b-it-W4A16', {'limit_mm_per_prompt': {'image': 0}}),
}
NAMES = {'ja': 'Japanese', 'ne': 'Nepali', 'vi': 'Vietnamese'}


def prompt(src: str, tgt: str, text: str) -> str:
    s, t = NAMES[src], NAMES[tgt]
    return (f'You are a professional {s} ({src}) to {t} ({tgt}) translator. Your goal is to accurately convey the meaning and '
            f'nuances of the original {s} text while adhering to {t} grammar, vocabulary, and cultural sensitivities.\n'
            f'Produce only the {t} translation, without any additional explanations or commentary. '
            f'Please translate the following {s} text into {t}:\n\n\n{text.strip()}')


def read_tsv(path: str) -> list:
    with open(path, encoding='utf-8') as f:
        return [tuple(ln.rstrip('\n').split('\t')[:4]) for ln in f if ln.strip()]


def say(*a) -> None:
    print(*a, flush=True)


def one(model: str, src: str, out: str, timing: str) -> int:
    """1 つのモデルで、自分の文を 1 文ずつ、判定の文をまとめて訳す。"""
    from huggingface_hub import snapshot_download
    repo, extra = MODELS[model]
    t = {'model': model, 'repo': repo}
    t0 = time.time()
    path = snapshot_download(repo, cache_dir=f'{WORK}/hf', allow_patterns=['*.json', '*.safetensors', '*.jinja', '*.model', '*.txt', 'tokenizer*'])
    t['download_s'] = round(time.time() - t0)
    t['size_gb'] = round(sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs) / 1e9, 1)
    say(f'{model}: 落とした {t["size_gb"]} GB、{t["download_s"]} 秒')
    import torch
    from vllm import LLM, SamplingParams
    if torch.cuda.get_device_capability()[0] < 8:   # T4 は bf16 を持たない
        extra = {**extra, 'dtype': 'half'}
    t['gpu'] = torch.cuda.get_device_name()
    t0 = time.time()
    llm = LLM(model=path, max_model_len=1024, gpu_memory_utilization=0.95, max_num_seqs=16, seed=0,
              enforce_eager=os.environ.get('BIGTR_EAGER') == '1', **extra)   # L4 24 GB に 19 GB の重み: 残りを KV に
    t['load_s'] = round(time.time() - t0)
    say(f'{model}: 読み込み {t["load_s"]} 秒')
    keep = lambda: json.dump(t, open(timing, 'w'))   # 時間切れでも、そこまでの秒数を残す
    keep()
    plamo = model.startswith('plamo')
    sp = SamplingParams(temperature=0, max_tokens=400, stop=['<|plamo:tag|>', '<|plamo:bos|>'] if plamo else None)
    kw = {'chat_template_kwargs': {'enable_thinking': False}} if model.startswith('qwen') else {}
    msg = lambda r: [{'role': 'user', 'content': prompt(r[1], r[2], r[3]) if model.startswith('qwen') else f'<<<source>>>{r[1]}<<<target>>>{r[2]}<<<text>>>{r[3]}'}]

    def ask(rows: list) -> list:
        if plamo:   # README の PFML3 を手で書き、Completions と同じく先頭の印はトークナイザーに足させる
            return llm.generate([f'<|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>input<|plamo:msg|>{r[3].strip()}'
                                 f'<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>{r[2]}<|plamo:msg|>' for r in rows], sp, use_tqdm=False)
        return llm.chat([msg(r) for r in rows], sp, use_tqdm=False, **kw)

    def fix(r, text: str) -> str:
        import re
        text = re.sub(r'<think>.*?(</think>|$)', '', text, flags=re.S).strip()   # 考えの文は入れない（空の訳は空のまま）
        if len(text) > 1 and text[0] + text[-1] in ('""', '「」', '“”'):
            text = text[1:-1].strip()
        return text.translate(NE_DIGITS) if r[2] == 'ne' else text

    own = read_tsv(f'{TOP}/bigtr/own.tsv')
    ask([own[0]])   # 1 回目は準備が入るので測らない
    ms, toks = [], []
    for r in own:   # アプリと同じく 1 文ずつ: 話してから訳が返るまでの時間の目安
        t1 = time.time()
        o = ask([r])[0].outputs[0]
        ms.append(round((time.time() - t1) * 1000))
        toks.append(len(o.token_ids))
        say(f'  {r[0]} {r[1]}>{r[2]} {ms[-1]} ms {toks[-1]} tok | {fix(r, o.text)}')
    t['own_ms_median'] = sorted(ms)[len(ms) // 2]
    t['own_ms_max'] = max(ms)
    t['own_tok_per_s'] = round(sum(toks) / (sum(ms) / 1000), 1)
    keep()
    if src and os.path.exists(src):
        rows = read_tsv(src)
        import random
        random.Random(0).shuffle(rows)   # 種類が偏らないように混ぜる（途中で切れても、訳せた分で比べられる）
        t0, cut, n = time.time(), 0, 0
        with open(out, 'w', encoding='utf-8') as f:
            for k in range(0, len(rows), 100):   # 100 文ごとに書く
                part = rows[k:k + 100]
                outs = ask(part)
                cut += sum(1 for o in outs if o.outputs[0].finish_reason == 'length')
                for r, o in zip(part, outs):
                    f.write(json.dumps({'id': r[0], 'pred': fix(r, o.outputs[0].text), 'model': f'{model}:{repo}'}, ensure_ascii=False) + '\n')
                f.flush()
                n += len(part)
                say(f'  {n}/{len(rows)} 件 {time.time() - t0:.0f} 秒')
        t['bulk_n'], t['bulk_s'] = n, round(time.time() - t0)
        t['bulk_cut'] = cut
        say(f'{model}: 判定の文 {len(rows)} 件を {t["bulk_s"]} 秒（長さで切れた {cut} 件）')
    with open(timing, 'w') as f:
        json.dump(t, f)
    say('計時 ' + json.dumps(t, ensure_ascii=False))
    return 0


def run(hours: float) -> int:
    t_start = time.time()
    os.makedirs(WORK, exist_ok=True)
    sys.path.insert(0, f'{TOP}/bigtr')
    import drop
    src = ''
    name = os.environ.get('BIGTR_IN', '')
    if name:
        try:
            drop.get(name, f'{WORK}/in.tsv')
            src = f'{WORK}/in.tsv'
            say(f'判定の文: {len(read_tsv(src))} 件')
        except Exception as e:  # noqa: BLE001
            say(f'⚠️ 判定の文を取れません（自分の文だけ測ります）: {type(e).__name__}')
    t0 = time.time()
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', os.environ.get('BIGTR_VLLM', 'vllm'), 'numba'], capture_output=True, text=True)
    say(f'vLLM を入れた: {round(time.time() - t0)} 秒（終了コード {r.returncode}）' + (' ' + r.stderr[-800:] if r.returncode else ''))
    if r.returncode:
        open(SAVED, 'w').close()
        return 1
    done = []
    for m in [x for x in os.environ.get('BIGTR_MODELS', 'qwen32').split(',') if x]:
        left = hours * 3600 - (time.time() - t_start)
        if left < 900:
            say(f'⚠️ 残り {left / 60:.0f} 分なので {m} はやめます')
            break
        out, timing = f'{WORK}/out-{m}.jsonl', f'{WORK}/time-{m}.json'
        ok = False
        for eager in ('0', '1'):   # 読み込みで止まったら（メモリが足りないなど）、CUDA グラフなしで 1 回だけやり直す
            try:
                p = subprocess.run([sys.executable, '-u', __file__, 'one', m, src, out, timing], timeout=max(60, hours * 3600 - (time.time() - t_start) - 300),
                                   env={**os.environ, 'BIGTR_EAGER': eager})
                ok = p.returncode == 0
            except subprocess.TimeoutExpired:
                pass
            if ok or os.path.exists(timing):
                break
        say(f'{m}: {"終わり" if ok else "失敗"}（{(time.time() - t_start) / 60:.0f} 分たった）')
        have = [x for x in (out, timing) if os.path.exists(x)]
        if have:   # 置き場は 1 回の put で 1 版。続けて置くと、前の版がまだ見えずに消えることがあるので、まとめて 1 つにする
            import tarfile
            with tarfile.open(f'{WORK}/res-{m}.tar', 'w') as t:
                for x in have:
                    t.add(x, os.path.basename(x))
            for wait in (0, 60, 180):   # 置き場の版の作り直しがぶつかったときは、待って 3 回まで
                time.sleep(wait)
                try:
                    drop.put(f'res-{m}', f'{WORK}/res-{m}.tar')
                    done.append(m)
                    break
                except Exception as e:  # noqa: BLE001
                    say(f'⚠️ 置けませんでした（{type(e).__name__}）')
        if os.path.exists(out) and not ok:
            say(f'{m}: 途中で終わり。訳せた {sum(1 for _ in open(out))} 件を置きました')
    open(SAVED, 'w').close()   # 失敗でも書く: 無いと同じ仕事がもう一度走り、ユニットを 2 倍使う
    say('保管場所へ戻しました' if done else '⚠️ 訳は置けませんでした')
    return 0


if __name__ == '__main__':
    if sys.argv[1:2] == ['one']:
        sys.exit(one(*sys.argv[2:6]))
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('--max-hours', type=float, required=True)
    sys.exit(run(ap.parse_args().max_hours))
