"""Train the frame-level group-talk detector (asr/overlap/model.py) on the GPU, mixing the scenes on the GPU too.

  torchrun --nproc_per_node=N -m asr.overlap.train --pack DIR --out DIR [--hours H] [--batch B]

DIR of --pack holds what asr/overlap/pack.py wrote: audio.npy (int16, all single-speaker recordings one after another),
index.npy (start, length, speaker, language, split, speech offset), speech.npy (1/0 every 20 ms), tv.npy / tv_index.npy.
Only the CPU decides which recordings go where (a few numbers per scene); cutting, rooms, levels, TV, noise and the
labels are made on the GPU, so the GPU does not wait for the CPU. The log shows the GPU's data wait and VRAM peak.
Voices of the dev split are never trained on; the best step by the dev overlap F1 is kept and exported to ONNX.
"""
import argparse, json, math, os, random, time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from itertools import permutations
from asr.overlap.model import Detector, frames20, SLOTS

SR, HOP20 = 16000, 320
KINDS = ['overlap', 'overlap', 'overlap3', 'nopause', 'backchannel', 'short', 'one', 'tv', 'free', 'free']
TV_P = 0.1  # share of the other scenes that also get a TV (--tv-p)
SAME_SPK = 0  # 1: a track keeps one speaker for the whole scene (--same-spk); 0 = as trained before: later recordings of a track could be other people
TV_REAL = 0  # 1: a TV as it sounds in a room: gentle slopes (no cut-off band), voices of the talk's own languages too (--tv-real)
SAME_LANG = 0.0  # share of scenes whose first two people both speak Nepali or both Vietnamese (--same-lang); otherwise person 1 is always Japanese
TV_FULL = 0.0  # share of TVs with their low and high sound kept (real TVs play below 200 Hz; --tv-full)


class Pool:
    def __init__(self, pack, split, dev):
        idx = np.load(f'{pack}/index.npy')  # start, length, speaker, lang, split(0 train 1 dev 2 test), speech offset
        self.audio = torch.from_numpy(np.load(f'{pack}/audio.npy', mmap_mode='r')[:]).to(dev)
        sp = np.load(f'{pack}/speech.npy')
        self.speech = torch.from_numpy(sp).to(dev)
        keep = idx[:, 4] == split
        self.idx = idx[keep]
        # counted on the CPU once: on the GPU every int()/nonzero() here waits for the GPU (thousands of waits per step)
        self.talk = np.array([int(sp[o:o + l // HOP20].sum()) for _, l, _, _, _, o in self.idx])
        self.fl = []
        for _, l, _, _, _, o in self.idx:
            s = np.flatnonzero(sp[o:o + l // HOP20])
            self.fl.append((int(s[0]), int(s[-1]) + 1) if len(s) else (0, int(l) // HOP20))
        self.by_lang = {lg: np.nonzero(self.idx[:, 3] == lg)[0] for lg in np.unique(self.idx[:, 3])}
        o = np.argsort(self.idx[:, 2], kind='stable'); sp, st = np.unique(self.idx[o, 2], return_index=True)
        self.by_spk = {int(k): v for k, v in zip(sp, np.split(o, st[1:]))}
        tvi = np.load(f'{pack}/tv_index.npy')
        self.tv = torch.from_numpy(np.load(f'{pack}/tv.npy', mmap_mode='r')[:]).to(dev)
        self.tvi = tvi[tvi[:, 2] == (0 if split == 0 else 1)]

    def pick(self, rng, lang, not_spk, talk):
        c = self.by_lang[lang]
        for _ in range(200):
            i = int(c[rng.randrange(len(c))])
            if self.idx[i, 2] not in not_spk and self.talk[i] >= talk:
                return i
        return int(c[rng.randrange(len(c))])

    def pick_spk(self, rng, s, talk):
        c = self.by_spk[s]
        for _ in range(50):
            i = int(c[rng.randrange(len(c))])
            if self.talk[i] >= talk:
                return i
        return int(c[rng.randrange(len(c))])

    def first_last(self, i):
        return self.fl[i]


def plan_scene(pool, rng, L):
    """the segments of one scene: (track, recording, from frame, to frame, at sample), and its TV / SNR choice"""
    langs = list(pool.by_lang)
    ja = langs[0]
    other = langs[rng.randrange(len(langs))]
    lang_of = [ja, other, ja if rng.random() < 0.5 else other]
    if SAME_LANG and rng.random() < SAME_LANG:  # drawn only for --same-lang, so that the scenes without it stay the same
        x = langs[1 + rng.randrange(len(langs) - 1)]
        lang_of = [x, x, x if rng.random() < 0.5 else ja]
    kind = KINDS[rng.randrange(len(KINDS))]
    segs, spk, who = [], [], {}
    def rec(t, talk):
        if SAME_SPK:
            if t not in who:
                i = pool.pick(rng, lang_of[t], list(who.values()), talk); who[t] = int(pool.idx[i, 2]); return i
            return pool.pick_spk(rng, who[t], talk)
        if t < len(spk):
            return pool.pick(rng, lang_of[t], [s for k, s in enumerate(spk) if k != t], talk) if rng.random() < 0.3 else pool.pick(rng, lang_of[t], spk[:t], talk)
        i = pool.pick(rng, lang_of[t], spk, talk); spk.append(int(pool.idx[i, 2])); return i
    def put(t, i, at, crop=None):
        a, b = crop or (0, int(pool.idx[i, 1]) // HOP20)
        segs.append((t, i, a, b, max(0, at)))
        return max(0, at) + (b - a) * HOP20
    if kind in ('overlap', 'overlap3', 'nopause'):
        n = 3 if kind == 'overlap3' else 2
        ov = rng.choice([0.2, 0.5, 1.0, 2.0, rng.uniform(0.1, 2.5)])
        prev_end = rng.randrange(0, SR)
        for t in range(n):
            i = rec(t, 40); f, l = pool.first_last(i)
            start = prev_end if t == 0 else (prev_end - int(ov * SR) if kind != 'nopause' else prev_end + rng.randrange(0, SR // 10))
            at = start - f * HOP20
            put(t, i, at)
            prev_end = max(0, at) + l * HOP20
    elif kind == 'backchannel':
        i = rec(0, 100); f, l = pool.first_last(i); put(0, i, 0)
        j = rec(1, 10); a, _ = pool.first_last(j); n = int(rng.uniform(0.2, 0.6) * 50)
        put(1, j, ((f + l) // 2) * HOP20, (a, a + n))
    elif kind == 'short':
        i = rec(0, 40); f, l = pool.first_last(i); put(0, i, 0)
        j = rec(1, 10); a, _ = pool.first_last(j); n = int(rng.uniform(0.15, 0.5) * 50)
        s = l * HOP20 + int(rng.uniform(0.1, 0.4) * SR)
        e = put(1, j, s, (a, a + n))
        k = rec(0, 20); f2, _ = pool.first_last(k); put(0, k, e + int(rng.uniform(0.1, 0.4) * SR) - f2 * HOP20)
    elif kind in ('one', 'tv'):
        t = 0
        while t < L:
            i = rec(0, 20); f, l = pool.first_last(i)
            t = put(0, i, t - f * HOP20) - (int(pool.idx[i, 1]) // HOP20 - l) * HOP20 + int(rng.uniform(0.2, 0.8) * SR)
    else:  # free: up to 3 people, gaps from -1 to 1 s
        n = rng.choice([1, 2, 2, 3]); t = 0
        while t < L:
            p = rng.randrange(n); i = rec(p, 20); f, l = pool.first_last(i)
            t = put(p, i, t - f * HOP20) - (int(pool.idx[i, 1]) // HOP20 - l) * HOP20 + int(rng.uniform(-1.0, 1.0) * SR)
    # a random window of L samples around the scene's middle part
    end = max(s[4] + (s[3] - s[2]) * HOP20 for s in segs)
    shift = rng.randrange(0, max(1, end - L + SR)) if end > L else 0
    tv = kind == 'tv' or rng.random() < TV_P
    snr = rng.choice([None, 20.0, 10.0, 5.0, rng.uniform(0, 25)])
    real = {'tv_recs': []}
    if TV_REAL:  # drawn only for --tv-real, so that the scenes without it stay the ones of the earlier runs
        if tv and rng.random() < 0.6:  # the TV speaks one of the talk's languages: recordings of people not in the scene
            t = 0
            while t < L:
                i = pool.pick(rng, langs[rng.randrange(len(langs))], list(who.values()) if SAME_SPK else spk, 20); real['tv_recs'].append(i); t += int(pool.idx[i, 1])
        real.update(tv_lo=rng.uniform(50, 300), tv_hi=rng.uniform(3000, 7500), tv_ord=(rng.choice([1, 2]), rng.choice([1, 2])),
                    tv_flat=rng.random() < 0.2, tv_db_real=15 * rng.random())
    return {**real, 'segs': segs, 'shift': shift, 'tv': tv, 'snr': snr, 'kind': kind,
            'tv_k': rng.randrange(len(pool.tvi)), 'tv_db': 3 + 9 * rng.random(), 'color': rng.random(),
            'tv_band': (40 + 160 * rng.random(), 5000 + 3000 * rng.random()) if rng.random() < TV_FULL else (200, 5000)}


def rooms(n, dev, gen):
    """n room responses (direct sound + exponentially dying noise, RT60 0.2-0.7 s)"""
    R = int(0.7 * SR)
    rt = torch.rand(n, 1, device=dev, generator=gen) * 0.5 + 0.2
    t = torch.arange(R, device=dev)[None] / SR
    h = torch.randn(n, R, device=dev, generator=gen) * torch.exp(-6.9 * t / rt) * 0.2
    h[:, 0] = 1.0
    return h / h.norm(dim=1, keepdim=True)


def fftconv(x, h):
    n = 1 << math.ceil(math.log2(x.shape[-1] + h.shape[-1]))
    return torch.fft.irfft(torch.fft.rfft(x, n) * torch.fft.rfft(h, n), n)[..., :x.shape[-1]]


def gather_runs(src, starts, lengths, dev):
    """the runs src[starts[i] : starts[i] + lengths[i]] one after another, by one gather on the device"""
    lengths = torch.as_tensor(lengths, device=dev, dtype=torch.long)
    starts = torch.as_tensor(starts, device=dev, dtype=torch.long)
    if lengths.numel() == 0 or int(lengths.sum()) == 0:
        return torch.zeros(0, device=dev, dtype=src.dtype), lengths
    first = torch.cumsum(lengths, 0) - lengths
    pos = torch.arange(int(lengths.sum()), device=dev) - torch.repeat_interleave(first, lengths)
    return src[torch.repeat_interleave(starts, lengths) + pos], lengths


def build(pool, plans, L, dev, gen):
    """the batch of scenes: every recording is cut and placed by one gather and one scatter on the device"""
    B = len(plans); Fr = L // HOP20
    xs, xd, xl, fs, fd, fl = [], [], [], [], [], []  # audio: source start, target start, length; the same for 20 ms frames
    for b, p in enumerate(plans):
        for t, i, a, e, at in p['segs']:
            st, ln, _, _, _, so = pool.idx[i]
            n = min(e * HOP20, ln) - a * HOP20
            at -= p['shift']
            lo = max(0, -at); hi = min(n, L - at)
            if hi > lo:
                xs.append(st + a * HOP20 + lo); xd.append((b * SLOTS + t) * L + at + lo); xl.append(hi - lo)
            f0 = at // HOP20
            flo = max(0, -f0); fhi = min(e - a, Fr - f0)
            if fhi > flo:
                fs.append(so + a + flo); fd.append((b * SLOTS + t) * Fr + f0 + flo); fl.append(fhi - flo)
    tr = torch.zeros(B * SLOTS * L, device=dev)
    v, lens = gather_runs(pool.audio, xs, xl, dev)
    if v.numel():
        dst, _ = gather_runs(torch.arange(B * SLOTS * L, device=dev), xd, xl, dev)
        tr.index_add_(0, dst, v.float() / 32768.0)
    act = torch.zeros(B * SLOTS * Fr, device=dev)
    v, _ = gather_runs(pool.speech, fs, fl, dev)
    if v.numel():
        dst, _ = gather_runs(torch.arange(B * SLOTS * Fr, device=dev), fd, fl, dev)
        act.index_put_((dst,), v.float(), accumulate=True)
    act = act.clamp(max=1.0).view(B, SLOTS, Fr)
    # rooms on half of the tracks, levels -6..0 dB around a common level
    flat = tr.view(B * SLOTS, L)
    wet = torch.rand(B * SLOTS, device=dev, generator=gen) < 0.5
    if wet.any():
        flat[wet] = fftconv(flat[wet], rooms(int(wet.sum()), dev, gen))
    r = flat.pow(2).mean(1).sqrt().clamp_min(1e-5)
    g = 0.05 / r * 10 ** (-(torch.rand(B * SLOTS, device=dev, generator=gen) * 6) / 20)
    y = (flat * g[:, None]).view(B, SLOTS, L).sum(1)
    level = y.pow(2).mean(1).sqrt().clamp_min(1e-4)
    fr = torch.fft.rfftfreq(L, 1 / SR, device=dev)
    tvb = [b for b, p in enumerate(plans) if p['tv']]
    if tvb:  # a TV: a small speaker's band in a room, 3-12 dB under the people
        s = torch.zeros(len(tvb) * L, device=dev)
        own = [j for j, b in enumerate(tvb) if not plans[b]['tv_recs']]
        if own:  # the pack's TV recordings
            ks = [pool.tvi[plans[tvb[j]]['tv_k']] for j in own]
            v, lens = gather_runs(pool.tv, [k[0] for k in ks], [min(k[1], L) for k in ks], dev)
            dst, _ = gather_runs(torch.arange(len(tvb) * L, device=dev), [j * L for j in own], lens.tolist(), dev)
            s[dst] = v.float() / 32768.0
        ss, sd, sl = [], [], []
        for j, b in enumerate(tvb):
            t = 0
            for i in plans[b]['tv_recs']:
                n = min(int(pool.idx[i, 1]), L - t)
                if n > 0: ss.append(int(pool.idx[i, 0])); sd.append(j * L + t); sl.append(n); t += n
        if ss:
            v, lens = gather_runs(pool.audio, ss, sl, dev)
            dst, _ = gather_runs(torch.arange(len(tvb) * L, device=dev), sd, lens.tolist(), dev)
            s[dst] = v.float() / 32768.0
        if TV_REAL:  # gentle slopes of a small speaker (first or second order), one TV in five untouched
            lo = torch.tensor([plans[b]['tv_lo'] for b in tvb], device=dev)[:, None]; hi = torch.tensor([plans[b]['tv_hi'] for b in tvb], device=dev)[:, None]
            k = torch.tensor([plans[b]['tv_ord'][0] for b in tvb], device=dev)[:, None]; m = torch.tensor([plans[b]['tv_ord'][1] for b in tvb], device=dev)[:, None]
            x = (fr.clamp_min(1.0)[None] / lo) ** k
            h = x / torch.sqrt(1 + x * x) / torch.sqrt(1 + (fr[None] / hi) ** (2 * m))
            flat_tv = torch.tensor([plans[b]['tv_flat'] for b in tvb], device=dev)[:, None]
            s = torch.fft.irfft(torch.fft.rfft(s.view(len(tvb), L)) * torch.where(flat_tv, torch.ones_like(h), h), L)
        else:
            lo = torch.tensor([plans[b]['tv_band'][0] for b in tvb], device=dev)[:, None]
            hi = torch.tensor([plans[b]['tv_band'][1] for b in tvb], device=dev)[:, None]
            s = torch.fft.irfft(torch.fft.rfft(s.view(len(tvb), L)) * ((fr > lo) & (fr < hi)), L)
        s = fftconv(s, rooms(len(tvb), dev, gen))
        db = torch.tensor([plans[b].get('tv_db_real', plans[b]['tv_db']) for b in tvb], device=dev)
        idx = torch.tensor(tvb, device=dev)
        y[idx] += s / s.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-6) * (level[idx] * 10 ** (-db / 20))[:, None]
    nb = [b for b, p in enumerate(plans) if p['snr'] is not None]
    if nb:  # noise from white to brown, at the scene's SNR against the people
        w = torch.randn(len(nb), L, device=dev, generator=gen)
        color = torch.tensor([plans[b]['color'] for b in nb], device=dev)
        n = torch.fft.irfft(torch.fft.rfft(w) / fr.clamp_min(20)[None].pow(color[:, None]), L)
        snr = torch.tensor([plans[b]['snr'] for b in nb], device=dev)
        idx = torch.tensor(nb, device=dev)
        y[idx] += n / n.pow(2).mean(1, keepdim=True).sqrt() * (level[idx] / 10 ** (snr / 20))[:, None]
    y = y / y.abs().amax(1, keepdim=True).clamp_min(1.0) * 0.99
    # labels: activity, count, the start of a voice while or soon after another voice
    count = act.sum(1).clamp(max=3).long()
    on = (act[:, :, 1:] > act[:, :, :-1]).float()
    others = act.sum(1, keepdim=True) - act
    recent = F.max_pool1d(others, 25, 1, 12)[:, :, 1:]  # another voice within 0.25 s each side
    change = F.pad(((on * (recent > 0)).sum(1) > 0).float(), (1, 0))
    change = F.max_pool1d(change[:, None], 3, 1, 1)[:, 0]
    return y, act, count, change


def pit_bce(logits, act):
    """the activity loss under the best order of the 3 slots"""
    best = None
    for perm in permutations(range(SLOTS)):
        l = F.binary_cross_entropy_with_logits(logits, act[:, list(perm)].transpose(1, 2), reduction='none').mean((1, 2))
        best = l if best is None else torch.minimum(best, l)
    return best.mean()


def losses(model, y, act, count, change):
    c, a, ch = model(y)
    n = min(c.shape[1], count.shape[1])
    lc = F.cross_entropy(c[:, :n].reshape(-1, 4).float(), count[:, :n].reshape(-1))
    la = pit_bce(a[:, :n].float(), act[:, :, :n])
    lch = F.binary_cross_entropy_with_logits(ch[:, :n].float(), change[:, :n], pos_weight=torch.tensor(5.0, device=y.device))
    return lc + la + 0.5 * lch, (c[:, :n].argmax(-1), count[:, :n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pack', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--hours', type=float, default=2.0); ap.add_argument('--batch', type=int, default=96)
    ap.add_argument('--seconds', type=float, default=6.0); ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--dim', type=int, default=256); ap.add_argument('--arch', default='gru'); ap.add_argument('--steps', type=int, default=0)
    ap.add_argument('--tv-p', type=float, default=0.1); ap.add_argument('--tv-kinds', type=int, default=1)
    ap.add_argument('--tv-full', type=float, default=0.0); ap.add_argument('--tv-real', type=int, default=0)
    ap.add_argument('--same-spk', type=int, default=0)
    ap.add_argument('--same-lang', type=float, default=0.0)
    args = ap.parse_args()
    global TV_P, TV_FULL, TV_REAL, SAME_SPK, SAME_LANG; SAME_SPK, SAME_LANG = args.same_spk, args.same_lang
    TV_P, TV_FULL, TV_REAL = args.tv_p, args.tv_full, args.tv_real; KINDS.extend(['tv'] * (args.tv_kinds - 1))  # more scenes with a TV that is not a person
    ddp = 'RANK' in os.environ
    if ddp:
        dist.init_process_group('nccl'); rank = dist.get_rank(); world = dist.get_world_size()
    else:
        rank, world = 0, 1
    dev = torch.device(f'cuda:{rank}' if torch.cuda.is_available() else 'cpu')
    if dev.type == 'cuda': torch.cuda.set_device(dev)
    L = int(args.seconds * SR)
    pool, dpool = Pool(args.pack, 0, dev), Pool(args.pack, 1, dev)
    model = Detector(args.dim, arch=args.arch).to(dev)
    if ddp: model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler(enabled=dev.type == 'cuda')
    rng = random.Random(1000 + rank); gen = torch.Generator(device=dev); gen.manual_seed(1000 + rank)
    t0 = time.time(); step = 0; wait = busy = 0.0; best = -1.0; log = []
    total = args.steps or 10 ** 9
    os.makedirs(args.out, exist_ok=True)
    if dev.type == 'cuda':
        torch.backends.cudnn.benchmark = True  # the input length is fixed, so the fastest kernels are picked once
    stop = torch.zeros(1, device=dev)
    while step < total:
        if step % 20 == 0:  # rank 0's clock decides for every rank; a rank that stops alone leaves the other waiting forever
            stop.fill_(float(time.time() - t0 >= args.hours * 3600))
            if ddp:
                dist.broadcast(stop, 0)
            if stop.item():
                break
        a = time.time()
        with torch.no_grad():
            y, act, count, change = build(pool, [plan_scene(pool, rng, L) for _ in range(args.batch)], L, dev, gen)
        if dev.type == 'cuda': torch.cuda.synchronize()
        b = time.time(); wait += b - a
        lr = args.lr * min(1.0, (step + 1) / 500)
        for g_ in opt.param_groups: g_['lr'] = lr
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == 'cuda'):
            loss, _ = losses(model, y, act, count, change)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt); scaler.update()
        if dev.type == 'cuda': torch.cuda.synchronize()
        busy += time.time() - b; step += 1
        if step % 200 == 0 and rank == 0:
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == 'cuda' else 0
            ev = evaluate(model.module if ddp else model, dpool, L, dev)
            line = {'step': step, 'loss': round(float(loss), 4), 'h': round((time.time() - t0) / 3600, 3), **ev}
            print(json.dumps(line) + f'  VRAMピーク {mem:.1f}GiB データ待ち {100 * wait / max(1e-6, wait + busy):.0f}%', flush=True)
            log.append(line); wait = busy = 0.0
            if ev['ov_f1'] > best:
                best = ev['ov_f1']; torch.save((model.module if ddp else model).state_dict(), f'{args.out}/best.pt')
            json.dump({'best_ov_f1': best, 'log': log, 'args': vars(args)}, open(f'{args.out}/result.json', 'w'))
    if rank == 0:
        if not os.path.exists(f'{args.out}/best.pt'):
            torch.save((model.module if ddp else model).state_dict(), f'{args.out}/best.pt')
        m = Detector(args.dim, arch=args.arch); m.load_state_dict(torch.load(f'{args.out}/best.pt', map_location='cpu')); m.eval()
        export(m, f'{args.out}/overlap_detector.onnx')
    if ddp: dist.destroy_process_group()


@torch.no_grad()
def evaluate(model, dpool, L, dev, n=8, batch=64):
    """overlap F1 and count accuracy on dev voices (the same scenes every time)"""
    model.eval()
    rng = random.Random(7); gen = torch.Generator(device=dev); gen.manual_seed(7)
    tp = fp = fn = right = tot = 0
    for _ in range(n):
        y, act, count, change = build(dpool, [plan_scene(dpool, rng, L) for _ in range(batch)], L, dev, gen)
        _, (said, true) = losses(model, y, act, count, change)
        tp += int(((said >= 2) & (true >= 2)).sum()); fp += int(((said >= 2) & (true < 2)).sum()); fn += int(((said < 2) & (true >= 2)).sum())
        right += int((said == true).sum()); tot += true.numel()
    model.train()
    p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {'ov_p': round(p, 3), 'ov_r': round(r, 3), 'ov_f1': round(2 * p * r / max(1e-9, p + r), 4), 'count_acc': round(right / tot, 4)}


def export(m, path):
    x = torch.randn(1, SR * 4)
    torch.onnx.export(m, (x,), path, input_names=['wav'], output_names=['count', 'activity', 'change'],
                      dynamic_axes={'wav': {1: 'T'}, 'count': {1: 'N'}, 'activity': {1: 'N'}, 'change': {1: 'N'}},
                      opset_version=17, dynamo=False)


if __name__ == '__main__':
    main()
