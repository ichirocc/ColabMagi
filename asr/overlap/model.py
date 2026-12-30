"""Frame-level group-talk detector: every 20 ms, how many people speak (0, 1, 2, 3+), the activity of up to 3 people
(order free, trained with permutation-invariant loss), and where a new voice starts. Streaming: only a short look-ahead
(the convolutions see 3 frames = 60 ms ahead), a one-way GRU carries the past.

The log-mel features are part of the graph (STFT + mel matrix), so the app's Rust runtime gets the same features as
training without a separate copy. Every operation is one the app's Rust ONNX runtime runs (STFT, MatMul, Conv, GRU, ...).
"""
import math
import torch
import torch.nn as nn

SR, HOP, NFFT, MELS, SLOTS = 16000, 160, 400, 80, 3


def mel_matrix(n_fft=NFFT, mels=MELS, sr=SR, lo=20.0, hi=8000.0):
    def hz2mel(f): return 1127.0 * math.log(1.0 + f / 700.0)
    m = torch.linspace(hz2mel(lo), hz2mel(hi), mels + 2)
    f = 700.0 * (torch.exp(m / 1127.0) - 1.0)
    bins = torch.linspace(0, sr / 2, n_fft // 2 + 1)
    w = torch.zeros(n_fft // 2 + 1, mels)
    for i in range(mels):
        a, c, b = f[i], f[i + 1], f[i + 2]
        w[:, i] = torch.clamp(torch.minimum((bins - a) / (c - a), (b - bins) / (b - c)), min=0.0)
    return w


class Features(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('window', torch.hann_window(NFFT), persistent=False)
        self.register_buffer('mel', mel_matrix(), persistent=False)

    def forward(self, wav):  # (B, T) -> (B, frames10, MELS)
        spec = torch.stft(wav, NFFT, HOP, window=self.window, center=False, return_complex=False)  # (B, F, N, 2)
        re, im = spec[..., 0], spec[..., 1]
        power = (re * re + im * im).transpose(1, 2)  # (B, N, F); Mul and Add only (the app's runtime has no Pow)
        return torch.log(power.matmul(self.mel) + 1e-6)


class Detector(nn.Module):
    """arch 'gru': a one-way GRU carries the past. arch 'conv': dilated one-sided convolutions instead (2.5 s of past),
    for NPUs that take convolutions but not recurrent layers; run it on fixed-length windows."""
    def __init__(self, dim=256, layers=2, arch='gru'):
        super().__init__()
        self.arch = arch
        self.feat = Features()
        self.norm = nn.LayerNorm(MELS)
        # 10 ms -> 20 ms, then three convolutions, each seeing 1 frame ahead (60 ms look-ahead in all)
        self.sub = nn.Conv1d(MELS, dim, 4, stride=2)
        self.convs = nn.ModuleList([nn.Conv1d(dim, dim, 3) for _ in range(3)])
        if arch == 'gru':
            self.gru = nn.GRU(dim, dim, layers, batch_first=True)
        else:
            self.dil = [1, 2, 4, 8, 16, 32, 1, 2, 4, 8, 16, 32]
            self.past = nn.ModuleList([nn.Conv1d(dim, dim, 3, dilation=d) for d in self.dil])
        self.count = nn.Linear(dim, 4)
        self.act = nn.Linear(dim, SLOTS)
        self.change = nn.Linear(dim, 1)

    def forward(self, wav):
        return self.from_mel(self.feat(wav))

    def from_mel(self, mel):  # (B, N10, MELS) log-mel from Features
        x = self.norm(mel).transpose(1, 2)  # (B, MELS, N10)
        x = torch.relu(self.sub(nn.functional.pad(x, (1, 1))))
        for c in self.convs:
            x = x + torch.relu(c(nn.functional.pad(x, (1, 1))))
        if self.arch == 'gru':
            h, _ = self.gru(x.transpose(1, 2))
        else:
            for c, d in zip(self.past, self.dil):
                x = x + torch.relu(c(nn.functional.pad(x, (2 * d, 0))))
            h = x.transpose(1, 2)
        return self.count(h), self.act(h), self.change(h).squeeze(-1)


class FromMel(nn.Module):
    """the detector without its features, for NPU export: fixed-length log-mel in (Features is computed on the CPU)"""
    def __init__(self, det):
        super().__init__()
        self.det = det

    def forward(self, mel):
        return self.det.from_mel(mel)


def frames20(samples):
    """the number of 20 ms frames the detector gives for `samples` samples"""
    n10 = (samples - NFFT) // HOP + 1
    return (n10 + 2 - 4) // 2 + 1
