"""Colab と同じ中身（Google が配っている公開のイメージ）の中で、音声の学習の部品が入って動き出すかを確かめる。

GPU の無い機械で動かすので、GPU の上の速さや VRAM は分からない。確かめるのは次の 5 つ:
  1. asr/kaggle_asr.py が作る実行プログラムの、部品を入れる所をそのまま動かして、NeMo が読めるか
  2. bitsandbytes に、この torch の CUDA 用の中身が入っているか
  3. TDT の損失（NeMo が numba で GPU 用に翻訳する）を、A100・L4・T4 用の命令に翻訳できるか
  4. 本物の土台モデルと作り物の小さなデータで、学習・検証・保存・再開ができるか
  5. 同じ機械で 2 回目を始めても動くか（部品はもう入っている）
  6. GPU の試運転に失敗したときの入れ直し（動いた実績のある torch に替える）をしても、学習できるか
--after <翻訳のコード>: 先に翻訳の Colab と同じ部品を入れ、同じやり方で元に戻してから確かめる（翻訳に続けて始めるときの状態）。
作り物のデータは雑音とネパール語の数の語だけ（録音や利用者のデータは使わない）。
"""
from __future__ import annotations

import glob
import io
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
WORK = '/tmp/envcheck'
T0 = time.time()


def say(*a):
    print(f'[{time.time() - T0:5.0f}s]', *a, flush=True)


def versions(*names):
    import importlib.metadata as md
    out = []
    for n in names:
        try:
            out.append(f'{n} {md.version(n)}')
        except md.PackageNotFoundError:
            out.append(f'{n} なし')
    return ' / '.join(out)


NAMES = ('torch', 'torchaudio', 'torchvision', 'numpy', 'numba', 'llvmlite', 'nemo_toolkit', 'bitsandbytes', 'lightning', 'transformers', 'protobuf')


def install(trial_fails: bool = False) -> bool:
    """実行プログラムの「部品を入れる所」をそのまま取り出して動かす（GPU があるかの確認だけ外す）。
    trial_fails: 1 回目の GPU の試運転が失敗したことにして、入れ直しの道を通す。"""
    from asr import kaggle_asr as ka
    os.environ.setdefault('KAGGLE_USERNAME', 'check')  # プログラムを書き出すだけ。Kaggle へはつながない
    os.makedirs(WORK, exist_ok=True)
    ka.gpu_kernel(f'{WORK}/k', 'HEAD', with_store=True, budget_h=6)
    src = open(f'{WORK}/k/entry.py', encoding='utf-8').read()
    a = src.index('    import importlib.metadata as md\n    pins = []')
    b = src.index('    # 保存済みラベルの直し表')
    part = 'import os, subprocess, sys, time\n' + re.sub(r'^    ', '', src[a:b], flags=re.M)
    assert part.count(' assert torch.cuda.is_available();') == 1
    part = part.replace(' assert torch.cuda.is_available();', '')
    sh = src[src.index('def sh('):src.index('def clone(')]
    code = f'{WORK}/w/code/asr'
    os.makedirs(code, exist_ok=True)
    real = open(f'{ROOT}/asr/gpu_smoke.py', encoding='utf-8').read()
    mark = f'{WORK}/trial_failed'
    if os.path.exists(mark):
        os.remove(mark)
    fail = f'import os, sys\nif not os.path.exists({mark!r}):\n    open({mark!r}, "w").close()\n    sys.exit(1)\n'
    open(f'{code}/gpu_smoke.py', 'w', encoding='utf-8').write(fail if trial_fails else real)
    part = part.replace('import os, subprocess, sys, time\n', f'import os, subprocess, sys, time\nW = {WORK + "/w"!r}\n', 1)
    open(f'{WORK}/install.py', 'w', encoding='utf-8').write(part.replace('import os, subprocess, sys, time\n', 'import os, subprocess, sys, time\n' + sh, 1))
    t = time.time()
    r = subprocess.run([sys.executable, '-u', f'{WORK}/install.py'])
    say(f'部品を入れる所: 終了コード {r.returncode}（{time.time() - t:.0f} 秒）')
    return r.returncode == 0


GPU_CHECK = r'''
import glob, os, torch
print("torch", torch.__version__, "CUDA", torch.version.cuda)
import bitsandbytes as bnb
v = (torch.version.cuda or "").replace(".", "")
libs = sorted(os.path.basename(p) for p in glob.glob(os.path.dirname(bnb.__file__) + "/libbitsandbytes_*.so"))
print("bitsandbytes の中身:", libs)
print("RESULT bnb", "OK" if f"libbitsandbytes_cuda{v}.so" in libs else f"NG（CUDA {v} 用が無い）")
import numba
from numba.cuda.cuda_paths import get_cuda_paths
print("numba", numba.__version__, {k: str(getattr(x, "info", x)) for k, x in get_cuda_paths().items()})
from numba import cuda, types
from numba.cuda.compiler import compile_ptx
import importlib.metadata as md
print("numba.cuda の実体", os.path.dirname(cuda.__file__), next((f"{n} {md.version(n)}" for n in ("numba-cuda",) if any(d.metadata["Name"] == n for d in md.distributions())), "numba に付属"))
from nemo.collections.asr.parts.numba.rnnt_loss.utils.cuda_utils import gpu_rnnt_kernel as g, reduce as d
f1, i1, i2 = types.Array(types.float32, 1, "C"), types.Array(types.int64, 1, "C"), types.Array(types.int64, 2, "C")
i, f = types.int64, types.float64
ab = (f1, f1, f1, f, f1, f1, i1, i1, i2, i, i, i, i, i, i1, i)
gr = (f1, f1, f1, f1, f1, f, f1, f1, f1, i1, i1, i2, i, i, i, i, i, i1, i, f, f)
need = ("external_stream", "select_device", "as_cuda_array", "is_available")
assert all(hasattr(cuda, n) for n in need), [n for n in need if not hasattr(cuda, n)]
import numba.cuda.dispatcher as D, numba.cuda.compiler as C
for cc, gpu in (((8, 0), "A100"), ((8, 9), "L4"), ((7, 5), "T4")):
    for m in (D, C):  # GPU の無い機械で翻訳だけを試すため、つながっている GPU の世代を聞かれたらこの値を答える
        m.get_current_device = lambda: type("Gpu", (), {"compute_capability": cc})()
    for k, sig in ((g.compute_tdt_alphas_kernel, ab), (g.compute_tdt_betas_kernel, ab), (g.compute_tdt_grad_kernel, gr),
                   (d._reduce_rows, (i, i, f1, f1, i)), (d._reduce_minus, (i, i, f1, f1, i))):
        assert len(compile_ptx(k.py_func, sig, cc=cc)[0]) > 5000, k
    print("RESULT nvvm OK", gpu)
'''


def data(d: str) -> None:
    """作り物の小さなデータ（asr/prep_data.py の出力と同じ形）。"""
    import numpy as np
    import sentencepiece as spm
    import soundfile as sf
    words = 'एक दुई तीन चार पाँच छ सात आठ नौ दस बीस तीस पानी घर बिहान दिउँसो आज भोलि हिजो राम्रो'.split()
    rng = np.random.default_rng(0)
    os.makedirs(f'{d}/shards', exist_ok=True)
    os.makedirs(f'{d}/manifests', exist_ok=True)
    os.makedirs(f'{d}/tokenizer', exist_ok=True)
    text = [' '.join(rng.choice(words, int(rng.integers(3, 9)))) for _ in range(400)]
    open(f'{WORK}/t.txt', 'w', encoding='utf-8').write('\n'.join(text))
    spm.SentencePieceTrainer.train(input=f'{WORK}/t.txt', model_prefix=f'{d}/tokenizer/tokenizer', vocab_size=60, model_type='bpe',
                                   character_coverage=1.0, bos_id=-1, eos_id=-1, hard_vocab_limit=False)
    sp = spm.SentencePieceProcessor(model_file=f'{d}/tokenizer/tokenizer.model')
    open(f'{d}/tokenizer/vocab.txt', 'w', encoding='utf-8').write('\n'.join(sp.id_to_piece(i) for i in range(1, sp.get_piece_size())))
    n = 0
    with open(f'{d}/shards/a.bin', 'wb') as f:
        for name, k, src in (('train_real', 24, 'real'), ('train_tts', 8, 'tts'), ('eval_explore', 4, 'real')):
            with open(f'{d}/manifests/{name}.jsonl', 'w', encoding='utf-8') as m:
                for _ in range(k):
                    dur = float(rng.uniform(2, 5))
                    b = io.BytesIO()
                    sf.write(b, (rng.standard_normal(int(dur * 16000)) * 0.05).astype('float32'), 16000, format='FLAC')
                    b = b.getvalue()
                    m.write(json.dumps({'shard': 'a.bin', 'off': f.tell(), 'len': len(b), 'dur': dur, 'text': text[n], 'src': src}, ensure_ascii=False) + '\n')
                    f.write(b)
                    n += 1


def train(d: str, base: str, steps: int, name: str = 'ck') -> bool:
    ck = f'{WORK}/{name}'
    if os.path.exists(f'{ck}/DONE'):  # 1 回目は歩数の上限まで進んで終わっている → 続きから
        os.remove(f'{ck}/DONE')
    cmd = [sys.executable, '-u', f'{ROOT}/asr/train_asr.py', '--data', d, '--base', base, '--ckpt-dir', ck, '--train-layers', '2', '--batch-sec', '24',
           '--max-steps', str(steps), '--epochs', '4', '--val-every', '2', '--save-every', '1', '--warmup', '2', '--workers', '1']
    r = subprocess.run(cmd, env=dict(os.environ, PYTHONUNBUFFERED='1', CUDA_VISIBLE_DEVICES=''), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    keep = [ln for ln in r.stdout.splitlines() if re.search(r'📈|🔎|⭐|⚠️|🛑|⏯️|✅|📐|🧠|Traceback|Error|学習データ|バッチ:', ln)]
    print('\n'.join(ln[:300] for ln in keep[-40:]), flush=True)
    st = json.load(open(f'{ck}/train_state.json')) if os.path.exists(f'{ck}/train_state.json') else {}
    ok = r.returncode == 0 and st.get('gs') == steps and os.path.exists(f'{ck}/last.ckpt') and os.path.exists(f'{ck}/best.ckpt')
    if not ok:
        print(r.stdout[-6000:], flush=True)
    say(f'学習 {steps} 歩まで: 終了コード {r.returncode} / 記録 {st.get("gs")} / 保存', sorted(os.path.basename(p) for p in glob.glob(ck + '/*')))
    return ok


TRANSLATION = r'''
import subprocess, sys
sys.path.insert(0, sys.argv[1] + "/runner")
import colab_next, colab_run
colab_next.save_pip()
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle", "six", *colab_run.PIP])
colab_next.undo_pip()
a, b = colab_next.pip_diff(__import__("json").load(open(colab_next.CONTENT + "/magi_pip_before.json")), colab_next.pip_list())
print("戻しきれなかった部品:", a, "/ 残った部品:", b)
'''


def main() -> int:
    say('Python', sys.version.split()[0], '/', versions(*NAMES))
    res = {}
    if '--after' in sys.argv:
        r = subprocess.run([sys.executable, '-c', TRANSLATION, sys.argv[sys.argv.index('--after') + 1]])
        res['0 翻訳の部品を入れて戻す'] = r.returncode == 0
        say('翻訳の部品を入れて、元に戻しました')
    res['1 部品を入れる'] = install()
    # 入れ直した部品は、このプログラムからは見えないことがある → 版は別のプロセスで見る
    subprocess.run([sys.executable, '-c', f'import sys; sys.path.insert(0, {ROOT!r}); from asr import colab_env_check as c; print("入れた後:", c.versions(*c.NAMES))'])
    r = subprocess.run([sys.executable, '-c', GPU_CHECK], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print('\n'.join(r.stdout.splitlines()[-25:]), flush=True)
    res['2 bitsandbytes の CUDA'] = 'RESULT bnb OK' in r.stdout
    res['3 損失の翻訳'] = r.stdout.count('RESULT nvvm OK') == 3 and r.returncode == 0
    d, base = f'{WORK}/data', f'{WORK}/base.nemo'
    subprocess.run([sys.executable, '-c', f'import sys; sys.path.insert(0, {ROOT!r}); from asr import colab_env_check as c; c.data({d!r})'], check=True)
    from asr import kaggle_asr as ka
    subprocess.run(['curl', '-sSL', '--fail', '--retry', '3', '-o', base, ka._base_url()], check=True)
    say('土台のモデル', round(os.path.getsize(base) / 1e9, 2), 'GB')
    res['4 学習・検証・保存'] = train(d, base, 3)
    res['4 再開'] = res['4 学習・検証・保存'] and train(d, base, 5)
    res['5 2 回目の部品'] = install()
    res['6 入れ直し'] = install(trial_fails=True)
    subprocess.run([sys.executable, '-c', f'import sys; sys.path.insert(0, {ROOT!r}); from asr import colab_env_check as c; print("入れ直した後:", c.versions(*c.NAMES))'])
    r = subprocess.run([sys.executable, '-c', GPU_CHECK], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print('\n'.join(r.stdout.splitlines()[-6:]), flush=True)
    res['6 入れ直した後の損失の翻訳'] = 'RESULT bnb OK' in r.stdout and r.stdout.count('RESULT nvvm OK') == 3
    # 新しい置き場で始める（作り物のデータでは検証の誤りがすぐ悪化し、続きから進めると「悪化したら止める」見張りが先に止める）
    res['6 入れ直した後の学習'] = res['6 入れ直し'] and train(d, base, 2, 'ck2')
    print()
    for k, v in res.items():
        print('RESULT', 'OK' if v else 'NG', k, flush=True)
    return 0 if all(res.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
