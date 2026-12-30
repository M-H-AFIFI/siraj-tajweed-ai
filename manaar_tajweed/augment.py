from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence
import numpy as np
from scipy import signal

from . import inventory as _inv

SAMPLE_RATE = 16_000
SOUNDS_ALL = _inv.SOUNDS_ALL
NUM_PHONEMES = _inv.NUM_PHONEMES

BLANK_ID = 0
CHAR_TO_ID = {ch: idx + 1 for idx, ch in enumerate(SOUNDS_ALL)}
ID_TO_CHAR = {idx + 1: ch for idx, ch in enumerate(SOUNDS_ALL)}
NOISE_ID = CHAR_TO_ID["§"]

HARAKAT_NONE = 0
HARAKAT_SUKUN = 1
HARAKAT_FATHA = 2
HARAKAT_KASRA = 3
HARAKAT_DAMMA = 4
HARAKAT_MADD_ALIF = 5
HARAKAT_MADD_YA = 6
HARAKAT_MADD_WAW = 7
HARAKAT_CLASSES = 8

TAJWEED_SHADDAH = 0
TAJWEED_GHUNNAH = 1
TAJWEED_TAFKHEEM = 2
TAJWEED_QALQALAH = 3
TAJWEED_MADD_HOLD = 4
TAJWEED_QUALITY = 5
TAJWEED_CHANNELS = 6

SHORT_VOWELS = ("a", "i", "u")
LONG_VOWELS = ("ā", "ī", "ū")
ALL_VOWELS = set(SHORT_VOWELS + LONG_VOWELS)
SHORT_TO_LONG = {"a": "ā", "i": "ī", "u": "ū"}
LONG_TO_SHORT = {"ā": "a", "ī": "i", "ū": "u"}

VOWEL_TO_HARAKAT = {
    "a": HARAKAT_FATHA,
    "i": HARAKAT_KASRA,
    "u": HARAKAT_DAMMA,
    "ā": HARAKAT_MADD_ALIF,
    "ī": HARAKAT_MADD_YA,
    "ū": HARAKAT_MADD_WAW,
}

HEAVY_CONSONANTS = set(_inv.HEAVY_PHONEMES)
QALQALAH_TO_PLAIN = {"Q": "ق", "T": "ط", "B": "ب", "J": "ج", "D": "د"}
PLAIN_TO_QALQALAH = {v: k for k, v in QALQALAH_TO_PLAIN.items()}
GHUNNAH_HIDDEN = {"ŋ": "ن", "ɱ": "م"}

HEAVY_TO_LIGHT_PAIR = {
    "ʀ": "ر",
    "ɫ": "ل",
    "ص": "س",
    "ط": "ت",
    "ق": "ك",
    "ض": "د",
    "ظ": "ذ",
}
LIGHT_TO_HEAVY_PAIR = {
    "ر": "ʀ",
    "ل": "ɫ",
    "س": "ص",
    "ت": "ط",
    "ك": "ق",
    "د": "ض",
    "ذ": "ظ",
}

MAKHARIJ_CONFUSABLE = {
    "ص": ("س",),
    "س": ("ص", "ث"),
    "ط": ("ت",),
    "ت": ("ط",),
    "ح": ("ه", "خ"),
    "ه": ("ح",),
    "ع": ("ء",),
    "ء": ("ع",),
    "ق": ("ك",),
    "ك": ("ق",),
    "ض": ("د", "ظ"),
    "د": ("ض",),
    "ذ": ("ز", "ظ"),
    "ز": ("ذ",),
    "ظ": ("ذ", "ز"),
    "ث": ("س", "ت"),
    "غ": ("خ",),
    "خ": ("غ", "ح"),
}

# Canonical Arabic vowel (F1, F2, F3) centres in Hz for spectral-envelope morphing.
VOWEL_FORMANTS_HZ: dict[str, tuple[float, float, float]] = {
    "a": (720.0, 1420.0, 2550.0),
    "i": (310.0, 2280.0, 2920.0),
    "u": (340.0, 840.0, 2380.0),
    "ā": (750.0, 1360.0, 2520.0),
    "ī": (295.0, 2340.0, 2960.0),
    "ū": (325.0, 800.0, 2350.0),
}

COUNTERFACTUAL_KINDS = (
    "internal_harakat_swap",
    "word_final_irab_swap",
    "short_vowel_elongation",
    "madd_truncation",
    "sukun_vowel_insertion",
    "harakat_deletion",
    "qalqalah_attenuation",
    "shaddah_ghunnah_shortening",
    "tafkheem_to_tarqeeq",
    "tarqeeq_to_tafkheem",
    "makharij_swap",
)


@dataclass
class AugmentedSample:
    audio: np.ndarray
    phoneme_ids: list[int]
    harakat_targets: list[int]
    tajweed_targets: np.ndarray
    orig_phoneme_ids: list[int]
    orig_harakat_targets: list[int]
    orig_tajweed_targets: np.ndarray
    is_counterfactual: bool
    error_kind: str
    edit_index: int
    expected_char: str
    said_char: str
    spans_samples: list[tuple[int, int]]
    word_end_indices: list[int]
    snr_db: float = 40.0


class VowelDonorBank:
    def __init__(self, max_per_vowel: int = 96) -> None:
        self.max_per_vowel = max_per_vowel
        self._clips: dict[str, list[np.ndarray]] = {v: [] for v in ("a", "i", "u", "ā", "ī", "ū")}

    def harvest(
        self,
        audio: np.ndarray,
        phoneme_ids: Sequence[int],
        spans_samples: Sequence[tuple[int, int]],
        rng: np.random.Generator | None = None,
    ) -> None:
        if len(phoneme_ids) != len(spans_samples) or audio.size < 800:
            return
        gen = rng or np.random.default_rng()
        for pid, (s0, s1) in zip(phoneme_ids, spans_samples):
            ch = ID_TO_CHAR.get(int(pid), "")
            if ch not in self._clips:
                continue
            dur = s1 - s0
            min_len = 560 if ch in SHORT_VOWELS else 1440
            max_len = 2800 if ch in SHORT_VOWELS else 8000
            if dur < min_len or dur > max_len or s0 < 0 or s1 > audio.size:
                continue
            clip = audio[s0:s1].astype(np.float32, copy=True)
            rms = float(np.sqrt(np.mean(clip * clip) + 1e-10))
            if rms < 0.008:
                continue
            bucket = self._clips[ch]
            if len(bucket) < self.max_per_vowel:
                bucket.append(clip)
            else:
                idx = int(gen.integers(0, self.max_per_vowel))
                bucket[idx] = clip

    def sample(self, vowel: str, target_len: int, target_rms: float, rng: np.random.Generator) -> np.ndarray | None:
        bucket = self._clips.get(vowel)
        if not bucket:
            return None
        clip = bucket[int(rng.integers(0, len(bucket)))]
        if clip.size < 160:
            return None
        ratio = max(0.35, min(3.2, float(target_len) / float(clip.size)))
        stretched = phase_vocoder_stretch(clip, ratio)
        if stretched.size != target_len:
            stretched = _fit_length(stretched, target_len)
        rms = float(np.sqrt(np.mean(stretched * stretched) + 1e-10))
        if rms > 1e-6:
            stretched = stretched * (target_rms / rms)
        return stretched.astype(np.float32, copy=False)


def _rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def _fit_length(x: np.ndarray, target_len: int) -> np.ndarray:
    if target_len <= 0:
        return np.zeros(0, dtype=np.float32)
    if x.size == 0:
        return np.zeros(target_len, dtype=np.float32)
    if x.size == target_len:
        return x.astype(np.float32, copy=False)
    grid_old = np.linspace(0.0, 1.0, num=x.size, endpoint=True)
    grid_new = np.linspace(0.0, 1.0, num=target_len, endpoint=True)
    return np.interp(grid_new, grid_old, x).astype(np.float32)


def splice_segment(
    audio: np.ndarray,
    s0: int,
    s1: int,
    replacement: np.ndarray,
    fade_samples: int = 96,
) -> tuple[np.ndarray, int]:
    n = audio.size
    s0 = max(0, min(n, int(s0)))
    s1 = max(s0, min(n, int(s1)))
    rep = replacement.astype(np.float32, copy=False)

    f_left = min(fade_samples, s0, rep.size // 3)
    f_right = min(fade_samples, n - s1, rep.size // 3)

    left = audio[:s0].astype(np.float32, copy=True)
    right = audio[s1:].astype(np.float32, copy=True)
    mid = rep.copy()

    if f_left > 4:
        w = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, f_left, dtype=np.float32))
        mid[:f_left] = left[-f_left:] * (1.0 - w) + mid[:f_left] * w
        left = left[:-f_left]
    if f_right > 4:
        w = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, f_right, dtype=np.float32))
        mid[-f_right:] = mid[-f_right:] * (1.0 - w) + right[:f_right] * w
        right = right[f_right:]

    out = np.concatenate([left, mid, right]).astype(np.float32, copy=False)
    return out, int(out.size - n)


def phase_vocoder_stretch(x: np.ndarray, rate_duration: float, n_fft: int = 512, hop: int = 128) -> np.ndarray:
    if x.size < n_fft or abs(rate_duration - 1.0) < 0.03:
        target = max(1, int(round(x.size * rate_duration)))
        return _fit_length(x, target)

    f, t, stft = signal.stft(
        x.astype(np.float32, copy=False),
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        boundary="zeros",
        padded=True,
    )
    n_bins, n_frames = stft.shape
    if n_frames < 3:
        return _fit_length(x, max(1, int(round(x.size * rate_duration))))

    time_step = 1.0 / max(0.2, min(4.5, float(rate_duration)))
    steps = np.arange(0.0, n_frames - 1, time_step, dtype=np.float64)
    if steps.size == 0:
        steps = np.array([0.0], dtype=np.float64)

    omega = 2.0 * math.pi * hop * np.arange(n_bins, dtype=np.float64) / n_fft
    mag = np.abs(stft)
    ang = np.angle(stft)

    idx0 = np.floor(steps).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, n_frames - 1)
    frac = (steps - idx0)[None, :]

    out_mag = (1.0 - frac) * mag[:, idx0] + frac * mag[:, idx1]
    dphi = ang[:, idx1] - ang[:, idx0] - omega[:, None]
    dphi = (dphi + math.pi) % (2.0 * math.pi) - math.pi
    phase_acc = np.zeros((n_bins, steps.size), dtype=np.float64)
    phase_acc[:, 0] = ang[:, 0]
    if steps.size > 1:
        phase_acc[:, 1:] = ang[:, [0]] + np.cumsum(omega[:, None] + dphi[:, :-1], axis=1)

    stretched_stft = out_mag * np.exp(1j * phase_acc)
    _, y = signal.istft(
        stretched_stft,
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        input_onesided=True,
        boundary=True,
    )
    target_len = max(1, int(round(x.size * rate_duration)))
    y = y.astype(np.float32, copy=False)
    if y.size >= target_len:
        return y[:target_len]
    return np.pad(y, (0, target_len - y.size))


def vtlp_spectral_warp(
    x: np.ndarray,
    alpha: float,
    f_hi: float = 4800.0,
    n_fft: int = 512,
    hop: int = 128,
) -> np.ndarray:
    if x.size < n_fft or abs(alpha - 1.0) < 0.004:
        return x.astype(np.float32, copy=False)

    orig_len = x.size
    _, _, stft = signal.stft(
        x.astype(np.float32, copy=False),
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
    )
    n_bins = stft.shape[0]
    freqs = np.linspace(0.0, SAMPLE_RATE * 0.5, n_bins, dtype=np.float64)
    nyq = SAMPLE_RATE * 0.5
    boundary = min(f_hi, nyq * 0.85)
    src_f = np.where(
        freqs <= boundary * alpha,
        freqs / alpha,
        nyq - (nyq - boundary) / max(1e-4, nyq - boundary * alpha) * (nyq - freqs),
    )
    src_f = np.clip(src_f, 0.0, nyq)
    src_bins = src_f / nyq * (n_bins - 1)
    b0 = np.floor(src_bins).astype(np.int64)
    b1 = np.minimum(b0 + 1, n_bins - 1)
    w = (src_bins - b0)[:, None]

    mag = np.abs(stft)
    smooth_kernel = np.hanning(13)
    smooth_kernel /= smooth_kernel.sum()
    env = signal.convolve2d(mag, smooth_kernel[:, None], mode="same", boundary="symm") + 1e-7
    fine = mag / env
    warped_env = (1.0 - w) * env[b0, :] + w * env[b1, :]
    new_stft = (fine * warped_env) * np.exp(1j * np.angle(stft))

    _, y = signal.istft(
        new_stft,
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
    )
    y = y.astype(np.float32, copy=False)
    if y.size >= orig_len:
        return y[:orig_len]
    return np.pad(y, (0, orig_len - y.size))


def morph_vowel_formants(seg: np.ndarray, src_vowel: str, dst_vowel: str) -> np.ndarray:
    if seg.size < 256:
        return seg.astype(np.float32, copy=False)
    src_f = VOWEL_FORMANTS_HZ.get(src_vowel, VOWEL_FORMANTS_HZ["a"])
    dst_f = VOWEL_FORMANTS_HZ.get(dst_vowel, VOWEL_FORMANTS_HZ["i"])

    orig_len = seg.size
    orig_rms = _rms(seg)
    n_fft = min(512, max(128, 1 << int(math.floor(math.log2(seg.size)))))
    hop = n_fft // 4
    _, _, stft = signal.stft(seg.astype(np.float32, copy=False), fs=SAMPLE_RATE, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    n_bins = stft.shape[0]
    freqs = np.linspace(0.0, SAMPLE_RATE * 0.5, n_bins, dtype=np.float64)

    def _template(formants: tuple[float, float, float]) -> np.ndarray:
        bws = (110.0, 160.0, 240.0)
        gains = (1.0, 0.82, 0.45)
        env = np.full_like(freqs, 0.06)
        for fk, bw, g in zip(formants, bws, gains):
            env += g * np.exp(-0.5 * ((freqs - fk) / bw) ** 2)
        return env

    ratio = (_template(dst_f) / (_template(src_f) + 1e-4))[:, None]
    ratio = np.clip(ratio, 0.12, 8.5)
    morphed = stft * ratio
    _, y = signal.istft(morphed, fs=SAMPLE_RATE, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    y = y[:orig_len] if y.size >= orig_len else np.pad(y, (0, orig_len - y.size))
    new_rms = _rms(y)
    if new_rms > 1e-7:
        y = y * (orig_rms / new_rms)
    return y.astype(np.float32, copy=False)


def warp_f2_tafkheem(seg: np.ndarray, make_heavy: bool) -> np.ndarray:
    if seg.size < 256:
        return seg.astype(np.float32, copy=False)
    orig_len = seg.size
    orig_rms = _rms(seg)
    n_fft = min(512, max(128, 1 << int(math.floor(math.log2(seg.size)))))
    hop = n_fft // 4
    _, _, stft = signal.stft(seg.astype(np.float32, copy=False), fs=SAMPLE_RATE, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    n_bins = stft.shape[0]
    freqs = np.linspace(0.0, SAMPLE_RATE * 0.5, n_bins, dtype=np.float64)
    nyq = SAMPLE_RATE * 0.5

    f2_scale = 0.75 if make_heavy else 1.30
    src_f = freqs.copy()
    mask = (freqs >= 500.0) & (freqs <= 3200.0)
    centre = 1450.0
    src_f[mask] = centre + (freqs[mask] - centre) / f2_scale
    src_f = np.clip(src_f, 0.0, nyq)
    src_bins = src_f / nyq * (n_bins - 1)
    b0 = np.floor(src_bins).astype(np.int64)
    b1 = np.minimum(b0 + 1, n_bins - 1)
    w = (src_bins - b0)[:, None]

    mag = np.abs(stft)
    warped_mag = (1.0 - w) * mag[b0, :] + w * mag[b1, :]

    if make_heavy:
        tilt = 1.0 + 0.85 * np.exp(-0.5 * ((freqs - 720.0) / 220.0) ** 2) - 0.45 * np.exp(-0.5 * ((freqs - 2100.0) / 420.0) ** 2)
    else:
        tilt = 1.0 - 0.50 * np.exp(-0.5 * ((freqs - 720.0) / 220.0) ** 2) + 0.90 * np.exp(-0.5 * ((freqs - 2150.0) / 420.0) ** 2)

    out_stft = (warped_mag * np.clip(tilt[:, None], 0.2, 3.5)) * np.exp(1j * np.angle(stft))
    _, y = signal.istft(out_stft, fs=SAMPLE_RATE, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    y = y[:orig_len] if y.size >= orig_len else np.pad(y, (0, orig_len - y.size))
    new_rms = _rms(y)
    if new_rms > 1e-7:
        y = y * (orig_rms / new_rms)
    return y.astype(np.float32, copy=False)


def synthesize_synthetic_rir(rng: np.random.Generator) -> np.ndarray:
    rt60 = float(rng.uniform(0.10, 0.36))
    length = int(min(0.60, rt60 * 1.15) * SAMPLE_RATE)
    rir = np.zeros(length, dtype=np.float32)
    rir[0] = 1.0

    n_early = int(rng.integers(4, 11))
    early_delays = rng.integers(int(0.003 * SAMPLE_RATE), max(int(0.005 * SAMPLE_RATE), min(length - 1, int(0.038 * SAMPLE_RATE))), size=n_early)
    decay_rate = 6.907755 / max(0.05, rt60)
    for d in early_delays:
        amp = float(rng.uniform(0.08, 0.34)) * math.exp(-decay_rate * (d / SAMPLE_RATE))
        rir[int(d)] += amp * (1.0 if rng.random() < 0.5 else -1.0)

    tail_start = min(length, int(0.022 * SAMPLE_RATE))
    if tail_start < length:
        t = np.arange(tail_start, length, dtype=np.float32) / SAMPLE_RATE
        drr_scale = float(rng.uniform(0.04, 0.18))
        noise = rng.standard_normal(length - tail_start).astype(np.float32)
        b, a = signal.butter(2, 3600.0 / (SAMPLE_RATE * 0.5), btype="low")
        noise = signal.lfilter(b, a, noise).astype(np.float32)
        rir[tail_start:] += drr_scale * noise * np.exp(-decay_rate * t)

    norm = float(np.sqrt(np.sum(rir * rir) + 1e-12))
    return (rir / norm).astype(np.float32, copy=False)


def synthesize_ambient_noise(num_samples: int, rng: np.random.Generator) -> np.ndarray:
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    white = rng.standard_normal(num_samples).astype(np.float32)
    b_pink = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786], dtype=np.float64)
    a_pink = np.array([1.0, -2.494956002, 2.017265875, -0.522189400], dtype=np.float64)
    pink = signal.lfilter(b_pink, a_pink, white).astype(np.float32)

    t = np.arange(num_samples, dtype=np.float32) / SAMPLE_RATE
    hum_f0 = float(rng.choice([50.0, 60.0, 100.0, 120.0]))
    hum = float(rng.uniform(0.0, 0.35)) * np.sin(2.0 * math.pi * hum_f0 * t + float(rng.uniform(0, 2 * math.pi)))

    babble_weight = float(rng.uniform(0.0, 0.65))
    if babble_weight > 0.1 and num_samples > 320:
        sos = signal.butter(3, [320.0 / 8000.0, 2800.0 / 8000.0], btype="bandpass", output="sos")
        babble = signal.sosfilt(sos, rng.standard_normal(num_samples)).astype(np.float32)
        mod_freq = float(rng.uniform(2.5, 5.5))
        env = 0.55 + 0.45 * np.sin(2.0 * math.pi * mod_freq * t + float(rng.uniform(0, 2 * math.pi)))
        pink = pink + babble_weight * babble * env

    noise = pink + hum.astype(np.float32)
    if rng.random() < 0.18 and num_samples > 800:
        pos = int(rng.integers(0, num_samples - 400))
        width = int(rng.integers(120, 400))
        burst = rng.standard_normal(width).astype(np.float32) * np.hanning(width).astype(np.float32)
        noise[pos : pos + width] += float(rng.uniform(0.5, 1.8)) * burst

    rms = _rms(noise)
    return (noise / max(rms, 1e-7)).astype(np.float32, copy=False)


def apply_mobile_channel(
    audio: np.ndarray,
    rng: np.random.Generator,
    p_vtlp: float = 0.18,
    p_rir: float = 0.35,
    p_bandpass: float = 0.60,
    p_mems_tilt: float = 0.50,
    p_noise: float = 0.60,
    snr_range_db: tuple[float, float] = (12.0, 30.0),
) -> tuple[np.ndarray, float]:
    # Mild VTLP (+/-3%) and MEMS tilt preserve F1/F2 vowel and tafkheem boundaries while simulating phone mics.
    if audio.size < 320:
        return audio.astype(np.float32, copy=False), 40.0

    y = audio.astype(np.float32, copy=True)

    if rng.random() < p_vtlp:
        alpha = float(rng.uniform(0.97, 1.03))
        y = vtlp_spectral_warp(y, alpha)

    if rng.random() < p_rir:
        rir = synthesize_synthetic_rir(rng)
        conv = signal.fftconvolve(y, rir, mode="full")[: y.size]
        y = conv.astype(np.float32, copy=False)

    if rng.random() < p_mems_tilt:
        tilt_coef = float(rng.uniform(-0.20, 0.25))
        y = signal.lfilter([1.0, -tilt_coef], [1.0], y).astype(np.float32)
        if rng.random() < 0.45:
            f0 = float(rng.uniform(2700.0, 4100.0))
            b_pk, a_pk = signal.iirpeak(f0 / (SAMPLE_RATE * 0.5), Q=2.2)
            gain = float(rng.uniform(0.08, 0.24))
            y = (y + gain * signal.lfilter(b_pk, a_pk, y)).astype(np.float32)

    if rng.random() < p_bandpass:
        low_hz = float(rng.uniform(65.0, 105.0))
        high_hz = float(rng.uniform(6600.0, 7450.0))
        sos = signal.butter(4, [low_hz / 8000.0, high_hz / 8000.0], btype="bandpass", output="sos")
        y = signal.sosfilt(sos, y).astype(np.float32)

    snr_db = 40.0
    if rng.random() < p_noise:
        snr_db = float(rng.uniform(snr_range_db[0], snr_range_db[1]))
        frame = 320
        n_fr = y.size // frame
        if n_fr >= 2:
            fr_rms = np.sqrt(np.mean(y[: n_fr * frame].reshape(n_fr, frame) ** 2, axis=1) + 1e-12)
            active = fr_rms[fr_rms >= np.percentile(fr_rms, 45)]
            speech_rms = float(np.mean(active)) if active.size else _rms(y)
        else:
            speech_rms = _rms(y)
        if speech_rms > 1e-5:
            noise = synthesize_ambient_noise(y.size, rng)
            noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
            y = y + (noise * noise_rms).astype(np.float32)

    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1e-6:
        target_peak = float(rng.uniform(0.18, 0.95))
        y = y * min(3.5, target_peak / peak)
        y = np.clip(y, -1.0, 1.0).astype(np.float32, copy=False)

    return y, snr_db


def generate_noise_crop(duration_sec: float, rng: np.random.Generator) -> AugmentedSample:
    n = max(int(0.8 * SAMPLE_RATE), int(round(duration_sec * SAMPLE_RATE)))
    mode = float(rng.random())
    if mode < 0.30:
        audio = (rng.standard_normal(n) * float(rng.uniform(1e-5, 6e-4))).astype(np.float32)
        pids: list[int] = []
        htargets: list[int] = []
        ttargets = np.zeros((0, TAJWEED_CHANNELS), dtype=np.float32)
        spans: list[tuple[int, int]] = []
    else:
        audio = synthesize_ambient_noise(n, rng) * float(rng.uniform(0.015, 0.22))
        if mode > 0.65 and n > 3200:
            b_len = int(rng.integers(1600, min(6400, n)))
            b_pos = int(rng.integers(0, max(1, n - b_len)))
            sos = signal.butter(3, [400.0 / 8000.0, 3800.0 / 8000.0], btype="bandpass", output="sos")
            breath = signal.sosfilt(sos, rng.standard_normal(b_len)).astype(np.float32)
            breath *= np.hanning(b_len).astype(np.float32) * float(rng.uniform(0.12, 0.45))
            audio[b_pos : b_pos + b_len] += breath
            pids = [NOISE_ID]
            htargets = [HARAKAT_NONE]
            ttargets = np.zeros((1, TAJWEED_CHANNELS), dtype=np.float32)
            spans = [(b_pos, b_pos + b_len)]
        else:
            pids = []
            htargets = []
            ttargets = np.zeros((0, TAJWEED_CHANNELS), dtype=np.float32)
            spans = []

    audio = np.clip(audio, -1.0, 1.0).astype(np.float32, copy=False)
    return AugmentedSample(
        audio=audio,
        phoneme_ids=list(pids),
        harakat_targets=list(htargets),
        tajweed_targets=ttargets.copy(),
        orig_phoneme_ids=list(pids),
        orig_harakat_targets=list(htargets),
        orig_tajweed_targets=ttargets.copy(),
        is_counterfactual=False,
        error_kind="noise_only",
        edit_index=-1,
        expected_char="§",
        said_char="§",
        spans_samples=spans,
        word_end_indices=[],
        snr_db=0.0,
    )


def estimate_phoneme_spans(
    audio: np.ndarray,
    phoneme_ids: Sequence[int],
    tajweed_targets: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    n_tokens = len(phoneme_ids)
    n_samples = int(audio.size)
    if n_tokens == 0 or n_samples == 0:
        return []

    frame = 160
    n_fr = max(1, n_samples // frame)
    trimmed = audio[: n_fr * frame].reshape(n_fr, frame)
    energy = np.mean(trimmed * trimmed, axis=1) + 1e-10
    log_e = np.log(energy)
    thresh = max(float(np.percentile(log_e, 15)) + 1.2, float(np.max(log_e)) - 7.5)
    voiced_idx = np.flatnonzero(log_e >= thresh)
    if voiced_idx.size >= 2:
        speech_s0 = max(0, int(voiced_idx[0]) * frame - 160)
        speech_s1 = min(n_samples, int(voiced_idx[-1] + 1) * frame + 240)
    else:
        speech_s0, speech_s1 = 0, n_samples

    if speech_s1 - speech_s0 < n_tokens * 80:
        speech_s0, speech_s1 = 0, n_samples

    weights = np.ones(n_tokens, dtype=np.float64)
    for i, pid in enumerate(phoneme_ids):
        ch = ID_TO_CHAR.get(int(pid), "")
        if ch in LONG_VOWELS:
            w = 3.1
        elif ch in SHORT_VOWELS:
            w = 1.15
        elif ch in ("ŋ", "ɱ"):
            w = 1.95
        elif ch in QALQALAH_TO_PLAIN:
            w = 1.25
        else:
            w = 0.95
        if tajweed_targets is not None and i < tajweed_targets.shape[0]:
            if tajweed_targets[i, TAJWEED_MADD_HOLD] > 0.5 and ch in LONG_VOWELS:
                w = max(w, 3.4)
            if tajweed_targets[i, TAJWEED_SHADDAH] > 0.5 or tajweed_targets[i, TAJWEED_GHUNNAH] > 0.5:
                w *= 1.55
        weights[i] = w

    cum = np.concatenate([[0.0], np.cumsum(weights)])
    cum /= max(cum[-1], 1e-8)
    s0_fr = min(n_fr - 1, max(0, speech_s0 // frame))
    s1_fr = max(s0_fr + 1, min(n_fr, (speech_s1 + frame - 1) // frame))
    act = np.where(log_e[s0_fr:s1_fr] >= thresh, 1.0, 0.04).astype(np.float64)
    act_cum = np.concatenate([[0.0], np.cumsum(act)])
    if act_cum[-1] > 1e-6 and act_cum.size >= 2:
        act_cum /= act_cum[-1]
        frame_grid = np.linspace(float(speech_s0), float(speech_s1), num=act_cum.size, endpoint=True)
        edges = np.round(np.interp(cum, act_cum, frame_grid)).astype(np.int64)
    else:
        edges = np.round(speech_s0 + cum * (speech_s1 - speech_s0)).astype(np.int64)
    spans: list[tuple[int, int]] = []
    for i in range(n_tokens):
        a = int(edges[i])
        b = max(a + 64, int(edges[i + 1]))
        b = min(n_samples, b)
        a = min(a, max(0, b - 32))
        spans.append((a, b))
    return spans


def derive_targets_from_phonemes(
    phoneme_ids: Sequence[int],
    quality: float = 1.0,
    consonant_carries_vowel: bool = True,
    prev_tajweed: np.ndarray | None = None,
) -> tuple[list[int], np.ndarray]:
    n = len(phoneme_ids)
    chars = [ID_TO_CHAR.get(int(p), "") for p in phoneme_ids]
    harakat = [HARAKAT_NONE] * n
    tajweed = np.zeros((n, TAJWEED_CHANNELS), dtype=np.float32)
    if prev_tajweed is not None and prev_tajweed.shape == (n, TAJWEED_CHANNELS):
        tajweed[:] = prev_tajweed
    else:
        tajweed[:, TAJWEED_QUALITY] = float(quality)

    for i, ch in enumerate(chars):
        if not ch or ch == "§":
            harakat[i] = HARAKAT_NONE
            tajweed[i, :] = 0.0
            continue
        if ch in VOWEL_TO_HARAKAT:
            harakat[i] = VOWEL_TO_HARAKAT[ch]
            if ch in LONG_VOWELS and prev_tajweed is None:
                tajweed[i, TAJWEED_MADD_HOLD] = 1.0
            if ch == "ā" and i > 0 and chars[i - 1] in HEAVY_CONSONANTS:
                tajweed[i, TAJWEED_TAFKHEEM] = 1.0
        else:
            nxt = chars[i + 1] if i + 1 < n else ""
            if nxt in VOWEL_TO_HARAKAT:
                harakat[i] = VOWEL_TO_HARAKAT[nxt] if consonant_carries_vowel else HARAKAT_NONE
            else:
                harakat[i] = HARAKAT_SUKUN
            if ch in HEAVY_CONSONANTS:
                tajweed[i, TAJWEED_TAFKHEEM] = 1.0
            if ch in QALQALAH_TO_PLAIN:
                tajweed[i, TAJWEED_QALQALAH] = 1.0
            if ch in ("ŋ", "ɱ"):
                tajweed[i, TAJWEED_GHUNNAH] = 1.0
        tajweed[i, TAJWEED_QUALITY] = float(quality)
    return harakat, tajweed


def _detect_consonant_carries_vowel(phoneme_ids: Sequence[int], harakat_targets: Sequence[int]) -> bool:
    for i in range(len(phoneme_ids) - 1):
        c0 = ID_TO_CHAR.get(int(phoneme_ids[i]), "")
        c1 = ID_TO_CHAR.get(int(phoneme_ids[i + 1]), "")
        if c0 and c0 not in ALL_VOWELS and c1 in VOWEL_TO_HARAKAT and i < len(harakat_targets):
            return int(harakat_targets[i]) == VOWEL_TO_HARAKAT[c1]
    return True


def _shift_spans_after(spans: list[tuple[int, int]], idx: int, new_end: int, delta: int) -> list[tuple[int, int]]:
    out = list(spans)
    s0, _ = out[idx]
    out[idx] = (s0, max(s0 + 32, new_end))
    for j in range(idx + 1, len(out)):
        a, b = out[j]
        out[j] = (max(0, a + delta), max(32, b + delta))
    return out


def _synthesize_vowel_burst(vowel: str, length: int, f0_hz: float, rms: float) -> np.ndarray:
    t = np.arange(length, dtype=np.float64) / SAMPLE_RATE
    phase = 2.0 * math.pi * f0_hz * t
    glottal = np.zeros_like(t)
    for h in range(1, 18):
        if h * f0_hz >= SAMPLE_RATE * 0.45:
            break
        glottal += (1.0 / (h ** 1.15)) * np.sin(h * phase)

    formants = VOWEL_FORMANTS_HZ[vowel]
    bws = (100.0, 150.0, 230.0)
    voiced = np.zeros_like(t)
    for fk, bw, gain in zip(formants, bws, (1.0, 0.75, 0.35)):
        b_res, a_res = signal.iirpeak(fk / (SAMPLE_RATE * 0.5), Q=max(2.0, fk / bw))
        voiced += gain * signal.lfilter(b_res, a_res, glottal)

    env = np.hanning(length) ** 0.5
    voiced *= env
    cur_rms = _rms(voiced)
    if cur_rms > 1e-8:
        voiced *= rms / cur_rms
    return voiced.astype(np.float32, copy=False)


class CounterfactualSynthesizer:
    def __init__(self, donor_bank: VowelDonorBank | None = None) -> None:
        self.donor_bank = donor_bank if donor_bank is not None else VowelDonorBank()

    def synthesize(
        self,
        audio: np.ndarray,
        phoneme_ids: Sequence[int],
        harakat_targets: Sequence[int] | None = None,
        tajweed_targets: np.ndarray | None = None,
        spans_samples: Sequence[tuple[int, int]] | None = None,
        word_end_indices: Sequence[int] | None = None,
        preferred_kind: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> AugmentedSample:
        gen = rng or np.random.default_rng()
        pids = [int(x) for x in phoneme_ids]
        n_tok = len(pids)

        if tajweed_targets is not None and tajweed_targets.shape == (n_tok, TAJWEED_CHANNELS):
            ttargets = tajweed_targets.astype(np.float32, copy=True)
        else:
            _, ttargets = derive_targets_from_phonemes(pids)

        if harakat_targets is not None and len(harakat_targets) == n_tok:
            htargets = [int(x) for x in harakat_targets]
            carry = _detect_consonant_carries_vowel(pids, htargets)
        else:
            carry = True
            htargets, _ = derive_targets_from_phonemes(pids, consonant_carries_vowel=carry, prev_tajweed=ttargets)

        spans = list(spans_samples) if spans_samples is not None and len(spans_samples) == n_tok else estimate_phoneme_spans(audio, pids, ttargets)
        word_ends = sorted({int(i) for i in (word_end_indices or []) if 0 <= int(i) < n_tok})

        orig_pids = list(pids)
        orig_htargets = list(htargets)
        orig_ttargets = ttargets.copy()

        self.donor_bank.harvest(audio, pids, spans, rng=gen)

        chars = [ID_TO_CHAR.get(p, "") for p in pids]
        word_end_set = set(word_ends)

        candidates_by_kind: dict[str, list[int]] = {
            "word_final_irab_swap": [i for i in word_end_set if i < n_tok - 1 and chars[i] in SHORT_VOWELS],
            "internal_harakat_swap": [i for i in range(n_tok) if chars[i] in SHORT_VOWELS and i not in word_end_set],
            "short_vowel_elongation": [i for i in range(n_tok) if chars[i] in SHORT_VOWELS],
            "madd_truncation": [i for i in range(n_tok) if chars[i] in LONG_VOWELS],
            "sukun_vowel_insertion": [
                i
                for i in range(max(0, n_tok - 1))
                if chars[i]
                and chars[i] not in ALL_VOWELS
                and chars[i] != "§"
                and htargets[i] == HARAKAT_SUKUN
                and ttargets[i, TAJWEED_SHADDAH] < 0.5
                and (i + 1 >= n_tok or chars[i + 1] != chars[i])
            ],
            "harakat_deletion": [
                i
                for i in range(1, n_tok - 1)
                if chars[i] in SHORT_VOWELS and chars[i - 1] not in ALL_VOWELS and chars[i + 1] not in ALL_VOWELS
            ],
            "qalqalah_attenuation": [i for i in range(n_tok) if chars[i] in QALQALAH_TO_PLAIN],
            "shaddah_ghunnah_shortening": [
                i
                for i in range(n_tok)
                if (ttargets[i, TAJWEED_SHADDAH] > 0.5 or ttargets[i, TAJWEED_GHUNNAH] > 0.5 or chars[i] in GHUNNAH_HIDDEN)
                and chars[i] not in ALL_VOWELS
            ],
            "tafkheem_to_tarqeeq": [
                i for i in range(n_tok) if chars[i] in HEAVY_CONSONANTS or (ttargets[i, TAJWEED_TAFKHEEM] > 0.5 and chars[i] not in ALL_VOWELS)
            ],
            "tarqeeq_to_tafkheem": [i for i in range(n_tok) if chars[i] in LIGHT_TO_HEAVY_PAIR],
            "makharij_swap": [i for i in range(n_tok) if chars[i] in MAKHARIJ_CONFUSABLE],
        }
        if not candidates_by_kind["word_final_irab_swap"] and len(candidates_by_kind["internal_harakat_swap"]) >= 2:
            candidates_by_kind["word_final_irab_swap"] = candidates_by_kind["internal_harakat_swap"][1:-1] or candidates_by_kind["internal_harakat_swap"]

        available = [k for k in COUNTERFACTUAL_KINDS if candidates_by_kind.get(k)]
        if not available or audio.size < 640:
            return AugmentedSample(
                audio=audio.astype(np.float32, copy=True),
                phoneme_ids=pids,
                harakat_targets=htargets,
                tajweed_targets=ttargets,
                orig_phoneme_ids=orig_pids,
                orig_harakat_targets=orig_htargets,
                orig_tajweed_targets=orig_ttargets,
                is_counterfactual=False,
                error_kind="clean",
                edit_index=-1,
                expected_char="",
                said_char="",
                spans_samples=spans,
                word_end_indices=word_ends,
            )

        if preferred_kind and candidates_by_kind.get(preferred_kind):
            kind = preferred_kind
        else:
            kind_weights = {
                "internal_harakat_swap": 2.2,
                "word_final_irab_swap": 2.2,
                "short_vowel_elongation": 1.6,
                "madd_truncation": 1.8,
                "sukun_vowel_insertion": 1.7,
                "harakat_deletion": 1.4,
                "qalqalah_attenuation": 1.2,
                "shaddah_ghunnah_shortening": 1.6,
                "tafkheem_to_tarqeeq": 1.3,
                "tarqeeq_to_tafkheem": 1.1,
                "makharij_swap": 1.2,
            }
            probs = np.array([kind_weights.get(k, 1.0) for k in available], dtype=np.float64)
            probs /= probs.sum()
            kind = str(gen.choice(available, p=probs))

        idx = int(gen.choice(candidates_by_kind[kind]))
        s0, s1 = spans[idx]
        seg = audio[s0:s1]
        expected_char = chars[idx]
        said_char = expected_char
        new_audio = audio.astype(np.float32, copy=True)

        if kind in ("internal_harakat_swap", "word_final_irab_swap"):
            choices = [v for v in SHORT_VOWELS if v != expected_char]
            said_char = str(gen.choice(choices))
            seg_len = max(320, s1 - s0)
            seg_rms = max(_rms(seg), _rms(audio) * 0.7, 0.015)
            donor = self.donor_bank.sample(said_char, seg_len, seg_rms, gen) if gen.random() < 0.5 else None
            rep = donor if donor is not None else morph_vowel_formants(seg, expected_char, said_char)
            new_audio, delta = splice_segment(new_audio, s0, s1, rep)
            spans = _shift_spans_after(spans, idx, s0 + rep.size, delta)
            pids[idx] = CHAR_TO_ID[said_char]
            htargets[idx] = VOWEL_TO_HARAKAT[said_char]
            if carry and idx > 0 and chars[idx - 1] not in ALL_VOWELS:
                htargets[idx - 1] = VOWEL_TO_HARAKAT[said_char]

        elif kind == "short_vowel_elongation":
            said_char = SHORT_TO_LONG[expected_char]
            stretch = float(gen.uniform(2.45, 3.35))
            rep = phase_vocoder_stretch(seg, stretch)
            if rep.size < int(0.17 * SAMPLE_RATE):
                rep = phase_vocoder_stretch(seg, max(stretch, (0.19 * SAMPLE_RATE) / max(160, seg.size)))
            new_audio, delta = splice_segment(new_audio, s0, s1, rep)
            spans = _shift_spans_after(spans, idx, s0 + rep.size, delta)
            pids[idx] = CHAR_TO_ID[said_char]
            htargets[idx] = VOWEL_TO_HARAKAT[said_char]
            if carry and idx > 0 and chars[idx - 1] not in ALL_VOWELS:
                htargets[idx - 1] = VOWEL_TO_HARAKAT[said_char]
            ttargets[idx, TAJWEED_MADD_HOLD] = 1.0
            if said_char == "ā" and idx > 0 and chars[idx - 1] in HEAVY_CONSONANTS:
                ttargets[idx, TAJWEED_TAFKHEEM] = 1.0

        elif kind == "madd_truncation":
            said_char = LONG_TO_SHORT[expected_char]
            target_dur = int(gen.uniform(0.055, 0.095) * SAMPLE_RATE)
            ratio = min(0.42, max(0.20, float(target_dur) / max(320, seg.size)))
            rep = phase_vocoder_stretch(seg, ratio)
            new_audio, delta = splice_segment(new_audio, s0, s1, rep)
            spans = _shift_spans_after(spans, idx, s0 + rep.size, delta)
            pids[idx] = CHAR_TO_ID[said_char]
            htargets[idx] = VOWEL_TO_HARAKAT[said_char]
            if carry and idx > 0 and chars[idx - 1] not in ALL_VOWELS:
                htargets[idx - 1] = VOWEL_TO_HARAKAT[said_char]
            ttargets[idx, TAJWEED_MADD_HOLD] = 0.0

        elif kind == "sukun_vowel_insertion":
            ins_vowel = str(gen.choice(SHORT_VOWELS))
            said_char = ins_vowel
            ins_len = int(gen.uniform(0.068, 0.112) * SAMPLE_RATE)
            ref_rms = max(_rms(seg), _rms(audio) * 0.75, 0.02)
            donor = self.donor_bank.sample(ins_vowel, ins_len, ref_rms, gen)
            if donor is None:
                f0 = float(gen.uniform(115.0, 215.0))
                donor = _synthesize_vowel_burst(ins_vowel, ins_len, f0, ref_rms)
            new_audio, delta = splice_segment(new_audio, s1, s1, donor, fade_samples=64)
            pids.insert(idx + 1, CHAR_TO_ID[ins_vowel])
            if carry:
                htargets[idx] = VOWEL_TO_HARAKAT[ins_vowel]
            htargets.insert(idx + 1, VOWEL_TO_HARAKAT[ins_vowel])
            ins_t = np.zeros((1, TAJWEED_CHANNELS), dtype=np.float32)
            ins_t[0, TAJWEED_QUALITY] = ttargets[idx, TAJWEED_QUALITY]
            ttargets = np.concatenate([ttargets[: idx + 1], ins_t, ttargets[idx + 1 :]], axis=0)
            ins_span = (s1, s1 + max(64, delta))
            shifted_tail = [(max(0, a + delta), max(32, b + delta)) for (a, b) in spans[idx + 1 :]]
            spans = spans[: idx + 1] + [ins_span] + shifted_tail
            word_ends = [w + (1 if w >= idx else 0) for w in word_ends]

        elif kind == "harakat_deletion":
            said_char = ""
            keep_stub = seg[: min(64, seg.size // 6)] * 0.15
            new_audio, delta = splice_segment(new_audio, s0, s1, keep_stub, fade_samples=64)
            del pids[idx]
            del htargets[idx]
            htargets[idx - 1] = HARAKAT_SUKUN
            ttargets = np.concatenate([ttargets[:idx], ttargets[idx + 1 :]], axis=0)
            shifted_tail = [(max(0, a + delta), max(32, b + delta)) for (a, b) in spans[idx + 1 :]]
            spans = spans[:idx] + shifted_tail
            word_ends = [w - (1 if w >= idx else 0) for w in word_ends if w != idx]
            idx = idx - 1

        elif kind == "qalqalah_attenuation":
            said_char = QALQALAH_TO_PLAIN[expected_char]
            mid = max(1, int(seg.size * 0.38))
            damped = seg.copy()
            env = np.linspace(1.0, 0.08, max(1, seg.size - mid), dtype=np.float32)
            b_lp, a_lp = signal.butter(2, 950.0 / 8000.0, btype="low")
            tail = signal.lfilter(b_lp, a_lp, damped[mid:]).astype(np.float32) * env
            damped = np.concatenate([damped[:mid], tail[: max(32, tail.size // 2)]])
            new_audio, delta = splice_segment(new_audio, s0, s1, damped, fade_samples=48)
            spans = _shift_spans_after(spans, idx, s0 + damped.size, delta)
            pids[idx] = CHAR_TO_ID[said_char]
            ttargets[idx, TAJWEED_QALQALAH] = 0.0

        elif kind == "shaddah_ghunnah_shortening":
            ratio = float(gen.uniform(0.34, 0.46))
            rep = phase_vocoder_stretch(seg, ratio)
            if expected_char in GHUNNAH_HIDDEN:
                said_char = GHUNNAH_HIDDEN[expected_char]
                if rep.size > 128:
                    b_notch, a_notch = signal.iirnotch(320.0 / 8000.0, Q=1.6)
                    rep = signal.lfilter(b_notch, a_notch, rep).astype(np.float32)
                pids[idx] = CHAR_TO_ID[said_char]
            new_audio, delta = splice_segment(new_audio, s0, s1, rep, fade_samples=64)
            spans = _shift_spans_after(spans, idx, s0 + rep.size, delta)
            ttargets[idx, TAJWEED_SHADDAH] = 0.0
            ttargets[idx, TAJWEED_GHUNNAH] = 0.0

        elif kind == "tafkheem_to_tarqeeq":
            said_char = HEAVY_TO_LIGHT_PAIR.get(expected_char, expected_char)
            span_end = spans[idx + 1][1] if (idx + 1 < len(spans) and chars[idx + 1] in ALL_VOWELS) else s1
            joint_seg = new_audio[s0:span_end]
            rep = warp_f2_tafkheem(joint_seg, make_heavy=False)
            new_audio, _ = splice_segment(new_audio, s0, span_end, rep, fade_samples=64)
            if said_char in CHAR_TO_ID:
                pids[idx] = CHAR_TO_ID[said_char]
            ttargets[idx, TAJWEED_TAFKHEEM] = 0.0
            if idx + 1 < len(chars) and chars[idx + 1] == "ā":
                ttargets[idx + 1, TAJWEED_TAFKHEEM] = 0.0

        elif kind == "tarqeeq_to_tafkheem":
            said_char = LIGHT_TO_HEAVY_PAIR.get(expected_char, expected_char)
            span_end = spans[idx + 1][1] if (idx + 1 < len(spans) and chars[idx + 1] in ALL_VOWELS) else s1
            joint_seg = new_audio[s0:span_end]
            rep = warp_f2_tafkheem(joint_seg, make_heavy=True)
            new_audio, _ = splice_segment(new_audio, s0, span_end, rep, fade_samples=64)
            if said_char in CHAR_TO_ID:
                pids[idx] = CHAR_TO_ID[said_char]
            ttargets[idx, TAJWEED_TAFKHEEM] = 1.0
            if idx + 1 < len(chars) and chars[idx + 1] == "ā":
                ttargets[idx + 1, TAJWEED_TAFKHEEM] = 1.0

        elif kind == "makharij_swap":
            options = MAKHARIJ_CONFUSABLE[expected_char]
            said_char = str(gen.choice(options))
            was_heavy = expected_char in HEAVY_CONSONANTS
            now_heavy = said_char in HEAVY_CONSONANTS
            span_end = spans[idx + 1][1] if (idx + 1 < len(spans) and chars[idx + 1] in ALL_VOWELS) else s1
            joint_seg = new_audio[s0:span_end]
            if was_heavy != now_heavy:
                rep = warp_f2_tafkheem(joint_seg, make_heavy=now_heavy)
            else:
                alpha = float(gen.choice([0.80, 1.24]))
                rep = vtlp_spectral_warp(joint_seg, alpha, f_hi=6500.0)
            new_audio, _ = splice_segment(new_audio, s0, span_end, rep, fade_samples=64)
            pids[idx] = CHAR_TO_ID[said_char]
            ttargets[idx, TAJWEED_TAFKHEEM] = 1.0 if now_heavy else 0.0

        new_audio = np.clip(new_audio, -1.0, 1.0).astype(np.float32, copy=False)
        return AugmentedSample(
            audio=new_audio,
            phoneme_ids=pids,
            harakat_targets=htargets,
            tajweed_targets=ttargets,
            orig_phoneme_ids=orig_pids,
            orig_harakat_targets=orig_htargets,
            orig_tajweed_targets=orig_ttargets,
            is_counterfactual=True,
            error_kind=kind,
            edit_index=idx,
            expected_char=expected_char,
            said_char=said_char,
            spans_samples=spans,
            word_end_indices=word_ends,
        )
