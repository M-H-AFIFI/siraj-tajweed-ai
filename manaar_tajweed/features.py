from __future__ import annotations

import math
from typing import Tuple, Union

import numpy as np
import torch
import torch.nn as nn

SAMPLE_RATE = 16_000
WIDTH = 82
BANDS = 80
WINDOW = 400
HUM = 7
STEP = 160
SIZE = 512
PAST = 1_000
VOICE = -13.5
PRIOR = 50.0
PRIOR_MEAN = -8.0
PRIOR_SPREAD = 16.0
SMALLEST = 1.1920928955078125e-7


def _mel(hertz: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    return 1127.0 * np.log(1.0 + np.asarray(hertz, dtype=np.float64) / 700.0)


def build_window_shape() -> np.ndarray:
    idx = np.arange(WINDOW, dtype=np.float64)
    return np.power(0.5 - 0.5 * np.cos(2.0 * math.pi * idx / (WINDOW - 1)), 0.85)


def build_mel_filterbank() -> np.ndarray:
    low = float(_mel(20.0))
    step = (float(_mel(7_600.0)) - low) / (BANDS + 1)
    # Use the 256 FFT bins strictly below Nyquist (0 .. SIZE / 2 - 1).
    bins_mel = _mel(np.arange(SIZE // 2, dtype=np.float64) * (SAMPLE_RATE / float(SIZE)))
    fb = np.zeros((BANDS, SIZE // 2), dtype=np.float64)
    for band in range(BANDS):
        left = low + band * step
        centre = left + step
        right = centre + step
        weights = np.minimum((bins_mel - left) / (centre - left), (right - bins_mel) / (right - centre))
        fb[band] = np.maximum(0.0, weights)
    return fb


WINDOW_SHAPE_NP = build_window_shape()
MEL_FILTERS_NP = build_mel_filterbank()


def _to_float32_pcm(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D waveform, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), abs(info.max)))
        return (arr.astype(np.float32) / scale).astype(np.float32)
    return arr.astype(np.float32, copy=False)


def _sequential_band_mean_f32(bands_f32: np.ndarray) -> np.ndarray:
    # Sequential float32 sum keeps frames right on the -13.5 voice gate identical across streaming and batch paths.
    total = np.zeros(bands_f32.shape[0], dtype=np.float32)
    for i in range(BANDS):
        total = np.float32(total + bands_f32[:, i])
    return np.float32(total / np.float32(BANDS))


def extract_features(
    samples: np.ndarray,
    return_loudness: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    pcm = _to_float32_pcm(samples)
    n_samples = pcm.shape[0]
    if n_samples < WINDOW:
        empty_rows = np.zeros((0, WIDTH), dtype=np.float32)
        if return_loudness:
            return empty_rows, np.zeros((0,), dtype=np.float32)
        return empty_rows

    n_frames = 1 + (n_samples - WINDOW) // STEP
    frame_starts = np.arange(n_frames, dtype=np.int64)[:, None] * STEP
    sample_idx = frame_starts + np.arange(WINDOW, dtype=np.int64)[None, :]
    frames_f64 = pcm[sample_idx].astype(np.float64)

    mean_f64 = frames_f64.sum(axis=1, keepdims=True) / float(WINDOW)
    centered = frames_f64 - mean_f64
    prev = np.concatenate([centered[:, :1], centered[:, :-1]], axis=1)
    windowed = (centered - 0.97 * prev) * WINDOW_SHAPE_NP[None, :]

    spec = np.fft.rfft(windowed, n=SIZE, axis=1)[:, : SIZE // 2]
    power_spec = spec.real * spec.real + spec.imag * spec.imag
    energies = power_spec @ MEL_FILTERS_NP.T
    bands_f32 = np.log(np.maximum(energies, SMALLEST)).astype(np.float32)

    mean_f32 = _sequential_band_mean_f32(bands_f32)
    is_voice = (mean_f32 >= np.float32(VOICE)).astype(np.float64)

    b64 = bands_f32.astype(np.float64)
    cs_v = np.concatenate([[0.0], np.cumsum(is_voice, dtype=np.float64)])
    cs_b = np.vstack([np.zeros((1, BANDS), dtype=np.float64), np.cumsum(b64 * is_voice[:, None], axis=0)])
    cs_b2 = np.vstack([np.zeros((1, BANDS), dtype=np.float64), np.cumsum((b64 * b64) * is_voice[:, None], axis=0)])

    hi = np.arange(1, n_frames + 1, dtype=np.int64)
    lo = np.maximum(0, np.arange(n_frames, dtype=np.int64) - (PAST - 1))
    voice_count = (cs_v[hi] - cs_v[lo])[:, None]
    sum_b = cs_b[hi] - cs_b[lo]
    sum_b2 = cs_b2[hi] - cs_b2[lo]

    count = voice_count + PRIOR
    centre = (sum_b + PRIOR * PRIOR_MEAN) / count
    spread = (sum_b2 + PRIOR * (PRIOR_SPREAD + PRIOR_MEAN * PRIOR_MEAN)) / count - centre * centre
    norm = ((b64 - centre) / np.sqrt(np.maximum(0.01, spread))).astype(np.float32)

    col80 = ((mean_f32.astype(np.float64) - PRIOR_MEAN) * 0.25).astype(np.float32)
    col81 = np.zeros_like(col80)
    if n_frames > 1:
        col81[1:] = col80[1:] - col80[:-1]

    rows = np.concatenate([norm, col80[:, None], col81[:, None]], axis=1).astype(np.float32, copy=False)
    if not return_loudness:
        return rows

    hum_free_power = energies[:, HUM:].sum(axis=1)
    loudness = np.log(np.maximum(hum_free_power, SMALLEST)).astype(np.float32)
    return rows, loudness


class SoundFeatures:
    """Causal streaming 82-dim feature buffer with a 1000-frame voice-gated CMVN ring buffer."""

    def __init__(self) -> None:
        self.frames: int = 0
        self._kept: int = 0
        self._rows_list: list[np.ndarray] = []
        self._loudness_list: list[float] = []
        self._waiting = np.zeros((0,), dtype=np.float32)
        self._past = np.zeros((PAST, BANDS), dtype=np.float32)
        self._past_is_voice = np.zeros((PAST,), dtype=bool)
        self._sum = np.zeros((BANDS,), dtype=np.float64)
        self._sum_sq = np.zeros((BANDS,), dtype=np.float64)
        self._voice_count: int = 0
        self._last_energy: np.float32 = np.float32(0.0)

    def add(self, samples: np.ndarray, count: int | None = None) -> None:
        pcm = _to_float32_pcm(samples)
        if count is not None:
            pcm = pcm[:count]
        if pcm.size == 0:
            return
        self._waiting = np.concatenate([self._waiting, pcm]) if self._waiting.size else pcm.copy()
        n_total = self._waiting.shape[0]
        if n_total < WINDOW:
            return

        n_new = 1 + (n_total - WINDOW) // STEP
        starts = np.arange(n_new, dtype=np.int64)[:, None] * STEP
        idx = starts + np.arange(WINDOW, dtype=np.int64)[None, :]
        frames_f64 = self._waiting[idx].astype(np.float64)
        consumed = n_new * STEP
        self._waiting = self._waiting[consumed:].copy()

        mean_f64 = frames_f64.sum(axis=1, keepdims=True) / float(WINDOW)
        centered = frames_f64 - mean_f64
        prev = np.concatenate([centered[:, :1], centered[:, :-1]], axis=1)
        windowed = (centered - 0.97 * prev) * WINDOW_SHAPE_NP[None, :]
        spec = np.fft.rfft(windowed, n=SIZE, axis=1)[:, : SIZE // 2]
        power_spec = spec.real * spec.real + spec.imag * spec.imag
        energies = power_spec @ MEL_FILTERS_NP.T
        bands_batch = np.log(np.maximum(energies, SMALLEST)).astype(np.float32)
        loud_batch = np.log(np.maximum(energies[:, HUM:].sum(axis=1), SMALLEST)).astype(np.float32)
        means_f32 = _sequential_band_mean_f32(bands_batch)

        for k in range(n_new):
            bands = bands_batch[k]
            mean_val = means_f32[k]
            slot = self.frames % PAST
            if self.frames >= PAST and self._past_is_voice[slot]:
                old = self._past[slot].astype(np.float64)
                self._sum -= old
                self._sum_sq -= old * old
                self._voice_count -= 1

            is_voice = bool(mean_val >= np.float32(VOICE))
            self._past[slot] = bands
            self._past_is_voice[slot] = is_voice
            if is_voice:
                b64 = bands.astype(np.float64)
                self._sum += b64
                self._sum_sq += b64 * b64
                self._voice_count += 1

            denom = float(self._voice_count) + PRIOR
            centre = (self._sum + PRIOR * PRIOR_MEAN) / denom
            spread = (self._sum_sq + PRIOR * (PRIOR_SPREAD + PRIOR_MEAN * PRIOR_MEAN)) / denom - centre * centre
            norm = ((bands.astype(np.float64) - centre) / np.sqrt(np.maximum(0.01, spread))).astype(np.float32)

            energy = np.float32((float(mean_val) - PRIOR_MEAN) * 0.25)
            delta = np.float32(energy - self._last_energy) if self.frames > 0 else np.float32(0.0)
            self._last_energy = energy

            row = np.empty((WIDTH,), dtype=np.float32)
            row[:BANDS] = norm
            row[BANDS] = energy
            row[BANDS + 1] = delta
            self._rows_list.append(row)
            self._loudness_list.append(float(loud_batch[k]))
            self.frames += 1

    def loudness(self, frame: int) -> float:
        return self._loudness_list[frame - self._kept]

    def rows(self, from_frame: int = 0, count: int | None = None) -> np.ndarray:
        start = from_frame - self._kept
        end = (self.frames - self._kept) if count is None else (start + count)
        sliced = self._rows_list[start:end]
        if not sliced:
            return np.zeros((0, WIDTH), dtype=np.float32)
        return np.stack(sliced, axis=0)

    def forget(self, frame: int) -> None:
        if frame <= self._kept:
            return
        drop = frame - self._kept
        del self._rows_list[:drop]
        del self._loudness_list[:drop]
        self._kept = frame


class TorchSoundFeatures(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("window_shape", torch.from_numpy(WINDOW_SHAPE_NP), persistent=False)
        self.register_buffer("mel_filters", torch.from_numpy(MEL_FILTERS_NP.T.copy()), persistent=False)

    @torch.no_grad()
    def forward(
        self,
        waveforms: torch.Tensor,
        sample_lengths: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if waveforms.dim() == 1:
            waveforms = waveforms.unsqueeze(0)
        bsz, n_samples = waveforms.shape
        device = waveforms.device

        if sample_lengths is None:
            sample_lengths = torch.full((bsz,), n_samples, dtype=torch.long, device=device)
        else:
            sample_lengths = sample_lengths.to(device=device, dtype=torch.long)

        lengths_10ms = torch.where(
            sample_lengths >= WINDOW,
            1 + torch.div(sample_lengths - WINDOW, STEP, rounding_mode="floor"),
            torch.zeros_like(sample_lengths),
        )

        if n_samples < WINDOW:
            return waveforms.new_zeros((bsz, 0, WIDTH), dtype=torch.float32), lengths_10ms

        # Promote through float32 before float64 windowing so PCM quantization matches extract_features.
        pcm_f64 = waveforms.to(torch.float32).to(torch.float64)
        frames = pcm_f64.unfold(dimension=1, size=WINDOW, step=STEP)
        t_steps = frames.size(1)

        mean_f64 = frames.sum(dim=-1, keepdim=True) / float(WINDOW)
        centered = frames - mean_f64
        prev = torch.cat([centered[:, :, :1], centered[:, :, :-1]], dim=-1)
        windowed = (centered - 0.97 * prev) * self.window_shape.view(1, 1, WINDOW)

        spec = torch.fft.rfft(windowed, n=SIZE, dim=-1)[:, :, : SIZE // 2]
        power_spec = spec.real * spec.real + spec.imag * spec.imag
        energies = torch.matmul(power_spec, self.mel_filters)
        bands_f32 = torch.log(torch.clamp(energies, min=SMALLEST)).to(torch.float32)

        t_idx = torch.arange(t_steps, device=device, dtype=torch.long).unsqueeze(0)
        valid_mask = t_idx < lengths_10ms.unsqueeze(1)

        total_f32 = torch.zeros((bsz, t_steps), dtype=torch.float32, device=device)
        for i in range(BANDS):
            total_f32 = total_f32 + bands_f32[:, :, i]
        mean_f32 = total_f32 / float(BANDS)
        is_voice = ((mean_f32 >= float(VOICE)) & valid_mask).to(torch.float64)

        b64 = bands_f32.to(torch.float64)
        v_col = is_voice.unsqueeze(-1)
        zero_v = torch.zeros((bsz, 1), dtype=torch.float64, device=device)
        zero_b = torch.zeros((bsz, 1, BANDS), dtype=torch.float64, device=device)

        cs_v = torch.cat([zero_v, torch.cumsum(is_voice, dim=1)], dim=1)
        cs_b = torch.cat([zero_b, torch.cumsum(b64 * v_col, dim=1)], dim=1)
        cs_b2 = torch.cat([zero_b, torch.cumsum((b64 * b64) * v_col, dim=1)], dim=1)

        hi = torch.arange(1, t_steps + 1, device=device, dtype=torch.long)
        lo = torch.clamp(torch.arange(t_steps, device=device, dtype=torch.long) - (PAST - 1), min=0)

        voice_count = (cs_v[:, hi] - cs_v[:, lo]).unsqueeze(-1)
        sum_b = cs_b[:, hi] - cs_b[:, lo]
        sum_b2 = cs_b2[:, hi] - cs_b2[:, lo]

        count = voice_count + PRIOR
        centre = (sum_b + PRIOR * PRIOR_MEAN) / count
        spread = (sum_b2 + PRIOR * (PRIOR_SPREAD + PRIOR_MEAN * PRIOR_MEAN)) / count - centre * centre
        norm = ((b64 - centre) / torch.sqrt(torch.clamp(spread, min=0.01))).to(torch.float32)

        col80 = ((mean_f32.to(torch.float64) - PRIOR_MEAN) * 0.25).to(torch.float32)
        col81 = torch.zeros_like(col80)
        if t_steps > 1:
            col81[:, 1:] = col80[:, 1:] - col80[:, :-1]

        features = torch.cat([norm, col80.unsqueeze(-1), col81.unsqueeze(-1)], dim=-1)
        features = features.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        return features, lengths_10ms


def extract_features_batch(
    waveforms: torch.Tensor,
    sample_lengths: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    extractor = TorchSoundFeatures().to(waveforms.device)
    return extractor(waveforms, sample_lengths)
