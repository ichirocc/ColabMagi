"""Kaggle notebooks of the group-talk detector (asr/overlap). Started by .github/workflows/asr-overlap.yml.

  data DIR --sha SHA         CPU: fetch the public single-speaker corpora, mark speech (Silero), pack (asr/overlap/pack.py)
  gpu  DIR --sha SHA --hours H [--args "..."]   T4 x2: train (asr/overlap/train.py), output best.pt, ONNX, result.json

Only public recordings (SpeechBSD ja, OpenSLR 54 ne, VIVOS vi, LibriSpeech as TV). The user's recordings never go here.
SpeechBSD and VIVOS are non-commercial: the pack stays in the private notebook output and is not published.
"""
import argparse, json, os

REPO = 'https://github.com/ichirocc/ColabMagi.git'
DATA_SLUG, GPU_SLUG = 'magi-asr-overlap-data', 'magi-asr-overlap-gpu'

DATA = r'''
import os, subprocess, sys, time
t0 = time.time()
def sh(c): print('$', c, flush=True); subprocess.run(c, shell=True, check=True)
sh(f"git clone -q {__REPO__} /kaggle/tmp/cm && cd /kaggle/tmp/cm && git checkout -q {__SHA__}")
sh("pip install -q silero-vad==5.1.2 soundfile scipy onnxruntime")
D = '/tmp/ovl'
os.environ['OVL_DATA'] = D
os.makedirs(D, exist_ok=True)
for d in ('bsd', 'vivos', 'slr54', 'tv'): os.makedirs(f'{D}/{d}', exist_ok=True)
sh(f"curl -sL -o {D}/bsd/wav.tar.gz https://lotus.kuee.kyoto-u.ac.jp/~sshimizu/data/speechBSD_wav_20221026.tar.gz")
for p in ('train', 'dev', 'test'):
    sh(f"curl -sL -o {D}/bsd/{p}.json https://raw.githubusercontent.com/ku-nlp/speechBSD/main/txt/{p}.json")
sh(f"curl -sL -o {D}/vivos/vivos.tar.gz 'https://zenodo.org/records/7068130/files/vivos.tar.gz?download=1'")
sh(f"curl -sL -o {D}/slr54/utt_spk_text.tsv https://www.openslr.org/resources/54/utt_spk_text.tsv")
for z in '01':
    sh(f"curl -sL -o {D}/slr54/asr_nepali_{z}.zip https://www.openslr.org/resources/54/asr_nepali_{z}.zip")
sh(f"curl -sL https://www.openslr.org/resources/12/dev-clean.tar.gz | tar xz -C {D}/tv")
os.chdir('/kaggle/tmp/cm')
procs = [subprocess.Popen([sys.executable, '-m', 'asr.overlap.prep', lg]) for lg in ('ja', 'vi', 'ne')]
assert all(p.wait() == 0 for p in procs)
import glob, random, soundfile as sf
fs = sorted(glob.glob(f'{D}/tv/LibriSpeech/dev-clean/*/*/*.flac')); random.Random(1).shuffle(fs)
lists = {'tr': fs[:1500], 'dev': fs[1500:2000]}
for k, v in lists.items():
    out = []
    for f in v:
        x, _ = sf.read(f, dtype='int16'); p = f'{D}/tv/{os.path.basename(f)[:-5]}.wav'; sf.write(p, x, 16000, subtype='PCM_16'); out.append(p)
    open(f'{D}/tv/{k}.list', 'w').write('\n'.join(out) + '\n')
os.makedirs('/kaggle/working/pack', exist_ok=True)
sh(f"python -m asr.overlap.pack /kaggle/working/pack {D}/manifest_ja.tsv {D}/manifest_vi.tsv {D}/manifest_ne.tsv --tv {D}/tv/tr.list --tv-dev {D}/tv/dev.list")
for lg in ('ja', 'vi', 'ne'):
    sh(f"cut -f1-3 {D}/manifest_{lg}.tsv | sort | uniq -c | awk '{{print $2, $3}}' | sort | uniq -c > /kaggle/working/speakers_{lg}.txt")
print('elapsed_h', (time.time() - t0) / 3600)
'''

GPU = r'''
import json, os, subprocess, sys, time, glob, tempfile
HOURS, ARGS = __HOURS__, __ARGS__
# where this run writes: OVL_ROOT (two runs sharing one session get their own), else /kaggle/working
ROOT = os.environ.get('OVL_ROOT', '/kaggle/working')
os.makedirs(ROOT, exist_ok=True)
CM = tempfile.mkdtemp(prefix='cm-')
t0 = time.time()
def sh(c): print('$', c, flush=True); subprocess.run(c, shell=True, check=True)
sh(f"git clone -q {__REPO__} {CM}/cm && cd {CM}/cm && git checkout -q {__SHA__}")
sh("pip install -q onnx")
pack = os.path.dirname(glob.glob('/kaggle/input/**/index.npy', recursive=True)[0])
os.chdir(f'{CM}/cm')
import torch
n = max(1, torch.cuda.device_count())  # the GPUs this process may use (CUDA_VISIBLE_DEVICES counts)
# --standalone: a free port of its own, so two runs sharing one session do not both take 29500
r = subprocess.run(f"{sys.executable} -m torch.distributed.run --standalone --nproc_per_node={n} -m asr.overlap.train --pack {pack} --out {ROOT}/out --hours {HOURS} {ARGS}", shell=True)
res = {'elapsed_h': (time.time() - t0) / 3600, 'exit': r.returncode, 'gpus': n}
json.dump(res, open(f'{ROOT}/run.json', 'w')); print(res)
sys.exit(r.returncode)
'''


def write(kdir, slug, code, meta):
    os.makedirs(kdir, exist_ok=True)
    open(f'{kdir}/entry.py', 'w').write(code)
    u = os.environ['KAGGLE_USERNAME']
    json.dump({'id': f'{u}/{slug}', 'title': slug, 'code_file': 'entry.py', 'language': 'python', 'kernel_type': 'script',
               'is_private': True, 'enable_internet': True, 'competition_sources': [], 'model_sources': [], 'dataset_sources': [], **meta},
              open(f'{kdir}/kernel-metadata.json', 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what'); ap.add_argument('dir'); ap.add_argument('--sha', required=True)
    ap.add_argument('--hours', type=float, default=2.0); ap.add_argument('--args', default='')
    a = ap.parse_args()
    if a.what == 'data':
        write(a.dir, DATA_SLUG, DATA.replace('__REPO__', repr(REPO)).replace('__SHA__', repr(a.sha)), {'enable_gpu': False, 'kernel_sources': []})
    else:
        u = os.environ['KAGGLE_USERNAME']
        code = GPU.replace('__REPO__', repr(REPO)).replace('__SHA__', repr(a.sha)).replace('__HOURS__', repr(a.hours)).replace('__ARGS__', repr(a.args))
        write(a.dir, GPU_SLUG, code, {'enable_gpu': True, 'machine_shape': 'NvidiaTeslaT4', 'kernel_sources': [f'{u}/{DATA_SLUG}']})


if __name__ == '__main__':
    main()
