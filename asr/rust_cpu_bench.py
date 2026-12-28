"""パソコン版（MPtranslation の Rust、x86）の速さを、Colab の多いコアで測る（利用者「CPU の全コアを最大限に並列」「colabを活用する」12-28）。
コア数ごとに、訳（PLaMo）の速さと、出た値のハッシュ（スレッド数で変わらないこと）を出す。公開のモデルと公開の文だけを使う。

  python3 asr/rust_cpu_bench.py run --max-hours H
"""
import os
import subprocess
import sys
import time

TOP = '/content/rust_bench'
PLAMO = ('https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF/resolve/437115d67f543bcf630eac1cdc0735f8cdee4b2e/'
         'plamo-3-translate-0.8b-Q4_K_M.gguf')
PARAKEET = 'https://github.com/ichirocc/ColabMagi/releases/download/parakeet-ja-v5/Parakeet_ja_v5.zip'


def sh(cmd: str, cwd: str = TOP) -> None:
    print(f'$ {cmd}', flush=True)
    t = time.time()
    r = subprocess.run(cmd, shell=True, cwd=cwd, stdout=sys.stdout, stderr=subprocess.STDOUT, env={**os.environ, 'PATH': f'{os.path.expanduser("~")}/.cargo/bin:' + os.environ['PATH']})
    print(f'  ({time.time() - t:.0f} s, exit {r.returncode})', flush=True)


def main() -> None:
    os.makedirs(f'{TOP}/models', exist_ok=True)
    sh('lscpu | head -25; nproc; free -g')
    sh('curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal')
    sh('git clone -q --depth 1 https://github.com/ichirocc/MPtranslation.git mp')
    sh(f'curl -sL -o models/plamo-3-translate-0.8b-Q4_K_M.gguf {PLAMO} && curl -sL -o models/Parakeet_ja_v5.zip {PARAKEET} && ls -la models')
    core = f'{TOP}/mp/core-rs'
    sh('cargo build --release --example plamo_bench --example bench', cwd=core)
    n = os.cpu_count() or 4
    model = f'{TOP}/models/plamo-3-translate-0.8b-Q4_K_M.gguf'
    for th in sorted({1, 2, 4, 6, 8, 12, 16, n} & set(range(1, n + 1))):
        print(f'== plamo threads={th}', flush=True)
        sh(f'./target/release/examples/plamo_bench {model} {th} 32', cwd=core)
    print('== whole check (speech + translation)', flush=True)
    sh(f'./target/release/examples/bench {TOP}/models', cwd=core)
    print('全体の測定が終わりました', flush=True)


if __name__ == '__main__':
    main()
