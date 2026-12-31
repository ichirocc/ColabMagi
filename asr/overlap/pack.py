"""Pack the single-speaker recordings for asr/overlap/train.py: one int16 array and an index.

  python -m asr.overlap.pack OUT MANIFEST... --tv LIST_TRAIN --tv-dev LIST_DEV

MANIFEST lines (asr/overlap/prep.py): lang, split, speaker, wav, frames20, speech20. Languages: ja=0, ne=1, vi=2;
splits train=0, dev=1, test=2 (test voices are packed too but never read by training).
"""
import sys, numpy as np, soundfile as sf

LANG = {'ja': 0, 'ne': 1, 'vi': 2}
SPLIT = {'train': 0, 'dev': 1, 'test': 2}


def main():
    a = sys.argv[1:]
    out = a[0]; tv = []; mans = []
    i = 1
    while i < len(a):
        if a[i] in ('--tv', '--tv-dev'):
            tv += [(l.strip(), 0 if a[i] == '--tv' else 1) for l in open(a[i + 1]) if l.strip()]; i += 2
        else:
            mans.append(a[i]); i += 1
    audio, idx, speech, spk = [], [], [], {}
    pos = so = 0
    for m in mans:
        for line in open(m, encoding='utf8'):
            lg, sp, who, path, _, s = line.rstrip('\n').split('\t')
            x, _ = sf.read(path, dtype='int16')
            n = len(x) // 320 * 320
            s = np.frombuffer(s.encode(), np.uint8)[: n // 320] - 48
            audio.append(x[:n]); speech.append(s)
            idx.append((pos, n, spk.setdefault(who, len(spk)), LANG[lg], SPLIT[sp], so))
            pos += n; so += len(s)
    np.save(f'{out}/audio.npy', np.concatenate(audio)); np.save(f'{out}/speech.npy', np.concatenate(speech).astype(np.uint8))
    np.save(f'{out}/index.npy', np.array(idx, np.int64))
    ta, ti, p = [], [], 0
    for path, s in tv:
        x, _ = sf.read(path, dtype='int16'); ta.append(x); ti.append((p, len(x), s)); p += len(x)
    np.save(f'{out}/tv.npy', np.concatenate(ta)); np.save(f'{out}/tv_index.npy', np.array(ti, np.int64))
    print('packed', len(idx), 'recordings,', pos / 16000 / 3600, 'h,', len(spk), 'speakers,', len(tv), 'TV recordings')


if __name__ == '__main__':
    main()
