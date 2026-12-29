"""現場トラブル音響シミュレーター（仕様書 §3.4）と無音・環境音チャンクの生成。numpy / scipy のみ。

すべて 16kHz・モノラル・float32。乱数は呼び出し側の np.random.Generator を使う（再現できるように）。
禁止事項（§3.1）: 極端な倍速化はしない。話速は 0.88〜1.12x（上限 1.25x を超える値は受け付けない）。
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import fftconvolve, resample_poly, butter, sosfilt

SR = 16000
MAX_SPEED = 1.25  # 安全圏の上限（§3.1）。これより速い値はエラーにする
MIN_SPEED = 0.75
BEHIND_DB = (5.0, 20.0)  # うしろで話している人の声が、話し手の声より何 dB 小さいか（asr_model.ShardAudio.behind）


@dataclass
class AugConfig:
    p_speed: float = 0.70
    speed_range: tuple = (0.88, 1.12)
    p_reverb: float = 0.50
    rt60_range: tuple = (0.08, 0.22)
    pad_range: tuple = (0.15, 0.45)
    p_beep: float = 0.25
    beep_freqs: tuple = (2000, 2500, 3000)
    beep_ms: tuple = (60, 120)
    p_noise: float = 0.60
    snr_range: tuple = (12.0, 28.0)
    max_seconds: float = 12.0


def trim_silence(x: np.ndarray, sr: int = SR, frame_ms: float = 20, rel_db: float = -40.0, keep_s: float = 0.05) -> np.ndarray:
    """発話前後の無音を切る（エネルギーで判定する簡易 VAD）。全部が無音なら元のまま返す。"""
    n = max(1, int(sr * frame_ms / 1000))
    if len(x) < 2 * n:
        return x
    frames = len(x) // n
    e = np.sqrt(np.mean(x[:frames * n].reshape(frames, n) ** 2, axis=1) + 1e-12)
    thr = e.max() * (10 ** (rel_db / 20))
    idx = np.nonzero(e > thr)[0]
    if idx.size == 0:
        return x
    keep = int(sr * keep_s)
    a = max(0, idx[0] * n - keep)
    b = min(len(x), (idx[-1] + 1) * n + keep)
    return x[a:b]


def change_speed(x: np.ndarray, factor: float) -> np.ndarray:
    """再生速度を factor 倍にする（sox の speed と同じく音程も変わる）。0.75〜1.25 以外は拒否。"""
    if not (MIN_SPEED <= factor <= MAX_SPEED):
        raise ValueError(f'話速 {factor} は安全圏外（{MIN_SPEED}〜{MAX_SPEED}）')
    if abs(factor - 1.0) < 1e-3:
        return x
    fr = Fraction(factor).limit_denominator(50)
    # factor 倍速 = 長さ 1/factor 倍 → up=den, down=num で resample
    return resample_poly(x, fr.denominator, fr.numerator).astype(np.float32)


def synth_rir(rng: np.random.Generator, rt60: float, sr: int = SR) -> np.ndarray:
    """指数減衰ノイズの簡易インパルス応答（RT60 秒）。直接音 1.0 から始まる。"""
    n = max(8, int(sr * rt60 * 1.2))
    t = np.arange(n) / sr
    env = np.exp(-6.9078 * t / rt60)  # 60dB 減衰
    h = rng.standard_normal(n) * env * 0.3
    h[0] = 1.0
    return (h / np.sqrt(np.sum(h ** 2))).astype(np.float32)


def add_reverb(x: np.ndarray, rng: np.random.Generator, rt60: float) -> np.ndarray:
    y = fftconvolve(x, synth_rir(rng, rt60))[:len(x)]
    peak_in, peak_out = np.max(np.abs(x)) + 1e-9, np.max(np.abs(y)) + 1e-9
    return (y * (peak_in / peak_out)).astype(np.float32)


def beep(rng: np.random.Generator, freq: float, ms: float, amp: float, sr: int = SR) -> np.ndarray:
    """リモコンの「ピッ」。立ち上がり・立ち下がり 5ms で耳障りなクリックを避ける。"""
    n = int(sr * ms / 1000)
    t = np.arange(n) / sr
    s = np.sin(2 * np.pi * freq * t)
    ramp = min(n // 2, int(sr * 0.005))
    if ramp > 0:
        w = np.ones(n)
        w[:ramp] = np.linspace(0, 1, ramp)
        w[-ramp:] = np.linspace(1, 0, ramp)
        s = s * w
    return (amp * s).astype(np.float32)


def hum(n: int, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """電源ハム 50/60/120Hz（倍音つき）。"""
    t = np.arange(n) / sr
    base = rng.choice([50.0, 60.0, 120.0])
    y = np.zeros(n)
    for k, a in ((1, 1.0), (2, 0.5), (3, 0.25)):
        y += a * np.sin(2 * np.pi * base * k * t + rng.uniform(0, 2 * np.pi))
    return y.astype(np.float32)


def bed_motor(n: int, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """電動ベッドの駆動音のまね: 低い周波数の唸り（揺らぎつき）＋帯域を絞ったざらつき。"""
    t = np.arange(n) / sr
    f0 = rng.uniform(80, 220) * (1 + 0.03 * np.sin(2 * np.pi * rng.uniform(0.5, 3) * t))
    phase = 2 * np.pi * np.cumsum(f0) / sr
    whine = sum(a * np.sin(k * phase) for k, a in ((1, 1.0), (2, 0.6), (3, 0.3), (5, 0.15)))
    sos = butter(4, [60, 1200], btype='bandpass', fs=sr, output='sos')
    grit = sosfilt(sos, rng.standard_normal(n)) * 0.6
    y = whine + grit
    return (y / (np.max(np.abs(y)) + 1e-9)).astype(np.float32)


def mix_at_snr(x: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    px = np.mean(x ** 2) + 1e-12
    pn = np.mean(noise ** 2) + 1e-12
    return (x + noise * np.sqrt(px / (pn * 10 ** (snr_db / 10)))).astype(np.float32)


def background(n: int, rng: np.random.Generator) -> np.ndarray:
    """ホワイトノイズ＋ハム（＋ときどきベッド駆動音）。"""
    y = rng.standard_normal(n).astype(np.float32) * rng.uniform(0.3, 1.0)
    y += hum(n, rng) * rng.uniform(0.2, 1.0)
    if rng.random() < 0.5:
        y += bed_motor(n, rng) * rng.uniform(0.3, 1.2)
    return y


def simulate(x: np.ndarray, rng: np.random.Generator, cfg: AugConfig | None = None) -> np.ndarray:
    """話速 → 残響 → 前後の余白（ときどきピッ音）→ 背景ノイズ の順に現場の音を再現する。"""
    cfg = cfg or AugConfig()
    x = x.astype(np.float32)
    if rng.random() < cfg.p_speed:
        f = float(rng.uniform(*cfg.speed_range))
        if len(x) / f <= cfg.max_seconds * SR:  # 遅くして 12 秒を超えるなら話速は変えない
            x = change_speed(x, f)
    if rng.random() < cfg.p_reverb:
        x = add_reverb(x, rng, float(rng.uniform(*cfg.rt60_range)))
    lead = int(SR * rng.uniform(*cfg.pad_range))
    tail = int(SR * rng.uniform(*cfg.pad_range))
    room = max(0, int(cfg.max_seconds * SR) - len(x))  # 余白で 12 秒を超えない
    lead, tail = min(lead, room // 2), min(tail, room - min(lead, room // 2))
    peak = float(np.max(np.abs(x))) + 1e-6
    pre = np.zeros(lead, np.float32)
    if lead > 0 and rng.random() < cfg.p_beep:
        b = beep(rng, float(rng.choice(cfg.beep_freqs)), float(rng.uniform(*cfg.beep_ms)), peak * rng.uniform(0.3, 0.9))
        if len(b) < lead:  # 発話の直前（余白の後ろ寄り）に置く
            s = max(0, lead - len(b) - int(SR * rng.uniform(0.02, 0.12)))
            pre[s:s + len(b)] += b
    y = np.concatenate([pre, x, np.zeros(tail, np.float32)])
    if rng.random() < cfg.p_noise:
        y = mix_at_snr(y, background(len(y), rng), float(rng.uniform(*cfg.snr_range)))
    m = np.max(np.abs(y))
    if m > 0.99:
        y = y * (0.99 / m)
    return y.astype(np.float32)


def room_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """静かな部屋の音（低い音ほど大きい雑音）。"""
    m = next_fast_len(n + SR, real=True)      # 計算の速い長さにする（学習中の音作りでいちばん重い所だった）
    f = rfft(rng.standard_normal(m, dtype=np.float32))
    f /= np.sqrt(np.maximum(np.arange(len(f)), 60 * len(f) / (SR / 2)))
    return irfft(f, m)[:n].astype(np.float32)


def soft(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """小さな声: 声と部屋の音の差が小さい。音量そのものは、モデルが聞く前にそろえるので関係しない。"""
    return mix_at_snr(x, room_noise(len(x), rng), float(rng.uniform(3, 20)))


def far(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """マイクから離れた声: 口から直接届く音より、部屋の響きの割合が大きい（直接の音が、響きより DRR dB 大きい）。声が下がるぶん、部屋の音も近づく。"""
    rt60, drr, n = rng.uniform(0.3, 0.7), rng.uniform(-8, 6), int(SR * 0.7)
    tail = rng.standard_normal(n) * np.exp(-6.9078 * np.arange(n) / SR / rt60)
    tail[: int(SR * rng.uniform(0.002, 0.012))] = 0      # 最初の反射が届くまでの間
    tail *= 10 ** (-drr / 20) / np.sqrt(np.sum(tail ** 2))
    tail[0] = 1
    y = fftconvolve(x, tail)[:len(x)].astype(np.float32)
    return mix_at_snr(y, room_noise(len(x), rng), float(rng.uniform(12, 30)))


HARD = {'soft': soft, 'far': far}      # 聞き取りにくい声の作り方（asr_model.ShardAudio の hard）


def change_volume(x: np.ndarray, rng: np.random.Generator, db: tuple = (-35.0, 5.0)) -> np.ndarray:
    """音量だけを変える（割れる手前で止める）。小さい声を「何も無い」と扱わせないため。幅は DeNA の対話向け追加学習と同じ。"""
    g = 10 ** (float(rng.uniform(*db)) / 20)
    return (x * min(g, 0.99 / (float(np.max(np.abs(x))) + 1e-9))).astype(np.float32)


def silence_chunk(rng: np.random.Generator, seconds: float | None = None) -> np.ndarray:
    """正解が空文字の無音・環境音チャンク（§3.2-3）。小さな部屋の音・ハム・ベッド駆動音・ピッ音を混ぜる。"""
    s = float(seconds if seconds is not None else rng.uniform(0.6, 8.0))
    n = int(SR * s)
    kind = rng.integers(0, 4)
    if kind == 0:      # 静かな部屋（ほぼ無音）
        y = rng.standard_normal(n).astype(np.float32) * 10 ** (rng.uniform(-75, -50) / 20)
    elif kind == 1:    # ハム＋ホワイトノイズ
        y = (hum(n, rng) * 0.5 + rng.standard_normal(n) * 0.3).astype(np.float32)
    elif kind == 2:    # 電動ベッドが動いている
        y = bed_motor(n, rng) + rng.standard_normal(n).astype(np.float32) * 0.05
    else:              # リモコンのピッ音だけ（1〜3回）
        y = rng.standard_normal(n).astype(np.float32) * 0.01
        for _ in range(int(rng.integers(1, 4))):
            b = beep(rng, float(rng.choice((2000, 2500, 3000))), float(rng.uniform(60, 120)), 0.5)
            p = int(rng.integers(0, max(1, n - len(b))))
            y[p:p + len(b)] += b[:n - p]
    if kind != 0:
        y = y / (np.max(np.abs(y)) + 1e-9) * 10 ** (rng.uniform(-35, -8) / 20)
    if rng.random() < 0.4:
        y = add_reverb(y, rng, float(rng.uniform(0.08, 0.22)))
    return y.astype(np.float32)
