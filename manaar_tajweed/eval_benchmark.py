from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import numpy as np
import onnxruntime as ort
from sklearn.metrics import roc_auc_score
import torch

from . import augment as aug
from . import datasets as ds
from . import export_onnx as exp_onnx
from . import features as feat
from . import inventory as inv
from .losses import spans_from_ctc_spikes
from .model import ManaarConformerConfig, ManaarConformerV1

NEVER = -1.0e9
CORE_FRAMES = 10

QDAT_UTHMANI_VERSE = "قَالُوا۟ لَا عِلْمَ لَنَآ إِلَّا مَا عَلَّمْتَنَآ إِنَّكَ أَنتَ ٱلْعَلِيمُ ٱلْحَكِيمُ"


@dataclass
class DecodedViews:
    frames: int
    phoneme_log_probs: np.ndarray  # [T_20, 45], noise merged into blank/silence col 0
    raw_phoneme_log_probs: np.ndarray  # [T_20, 45]
    harakat_log_probs: np.ndarray  # [T_20, 8]
    tajweed_probs: np.ndarray  # [T_20, 6]


def _log_softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    shifted = x - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True) + 1e-12)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _log_add(a: float, b: float) -> float:
    hi = a if a >= b else b
    lo = b if a >= b else a
    if hi - lo > 40.0:
        return hi
    return hi + math.log1p(math.exp(lo - hi))


def build_predictor_from_onnx(onnx_path: Path, intra_threads: int = 2) -> Callable[[np.ndarray], DecodedViews]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def _predict(rows_10ms: np.ndarray) -> DecodedViews:
        t10 = int(rows_10ms.shape[0])
        feats = rows_10ms[None, :, :].astype(np.float32, copy=False)
        lens = np.array([t10], dtype=np.int64)
        ph, hk, tj, l20 = sess.run(
            ["phonemes", "harakat_logits", "tajweed_logits", "lengths_20ms"],
            {"features": feats, "lengths_10ms": lens},
        )
        t20 = int(l20[0])
        return logits_to_views(ph[0, :t20], hk[0, :t20], tj[0, :t20])

    return _predict


def build_predictor_from_torch(model: ManaarConformerV1, device: torch.device) -> Callable[[np.ndarray], DecodedViews]:
    model.eval()

    @torch.no_grad()
    def _predict(rows_10ms: np.ndarray) -> DecodedViews:
        t10 = int(rows_10ms.shape[0])
        feats_t = torch.from_numpy(rows_10ms[None, :, :]).to(device=device, dtype=torch.float32)
        lens_t = torch.tensor([t10], device=device, dtype=torch.long)
        ph, hk, tj, l20 = model(feats_t, lens_t)
        t20 = int(l20[0].item())
        return logits_to_views(
            ph[0, :t20].float().cpu().numpy(),
            hk[0, :t20].float().cpu().numpy(),
            tj[0, :t20].float().cpu().numpy(),
        )

    return _predict


def logits_to_views(ph_logits: np.ndarray, hk_logits: np.ndarray, tj_logits: np.ndarray) -> DecodedViews:
    raw_ph_lp = _log_softmax_np(ph_logits.astype(np.float64), axis=-1)
    ph_lp = raw_ph_lp.copy()
    # Fold breath/cough token '§' into blank column 0 so non-speech pauses do not penalize CTC forced alignment.
    ph_lp[:, 0] = np.logaddexp(ph_lp[:, 0], ph_lp[:, inv.NOISE_ID])
    hk_lp = _log_softmax_np(hk_logits.astype(np.float64), axis=-1)
    tj_p = _sigmoid_np(tj_logits.astype(np.float64))
    return DecodedViews(
        frames=int(ph_logits.shape[0]),
        phoneme_log_probs=ph_lp.astype(np.float32),
        raw_phoneme_log_probs=raw_ph_lp.astype(np.float32),
        harakat_log_probs=hk_lp.astype(np.float32),
        tajweed_probs=tj_p.astype(np.float32),
    )


def ctc_greedy_decode(views: DecodedViews) -> list[int]:
    best = np.argmax(views.raw_phoneme_log_probs, axis=-1)
    out: list[int] = []
    prev = -1
    for tok in best.tolist():
        if tok != prev and tok != inv.BLANK_ID and tok != inv.NOISE_ID:
            out.append(int(tok))
        prev = tok
    return out


def levenshtein_distance(ref: Sequence[int], hyp: Sequence[int]) -> int:
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def heard_cost(views: DecodedViews, fr: int, until: int, sounds: Sequence[int]) -> float:
    if until <= fr:
        return -NEVER
    L = len(sounds)
    states = 2 * L + 1
    lp = views.phoneme_log_probs
    now = np.full(states, NEVER, dtype=np.float64)
    now[0] = float(lp[fr, 0])
    if states > 1:
        now[1] = float(lp[fr, sounds[0]])

    s_idx = np.arange(states)
    is_odd = (s_idx % 2) == 1
    tok_idx = np.minimum(s_idx // 2, max(0, L - 1))
    state_tok = np.where(is_odd, np.asarray(sounds, dtype=np.int64)[tok_idx] if L > 0 else 0, 0)
    can_skip2 = np.zeros(states, dtype=bool)
    for s in range(3, states, 2):
        can_skip2[s] = sounds[s // 2] != sounds[s // 2 - 1]

    for t in range(fr + 1, until):
        nxt = now.copy()
        nxt[1:] = np.logaddexp(nxt[1:], now[:-1])
        if states > 3:
            skip_vals = np.where(can_skip2[2:], now[:-2], NEVER)
            nxt[2:] = np.logaddexp(nxt[2:], skip_vals)
        now = nxt + lp[t, state_tok]

    return float(-_log_add(float(now[states - 1]), float(now[states - 2])) if states > 1 else -float(now[0]))


def heard_place_first_last(views: DecodedViews, fr: int, until: int, sounds: Sequence[int]) -> tuple[list[int], list[int]]:
    L = len(sounds)
    if L == 0 or until <= fr:
        return [fr] * L, [fr] * L
    states = 2 * L + 1
    count = until - fr
    lp = views.phoneme_log_probs
    steps = np.zeros((count, states), dtype=np.uint8)
    now = np.full(states, NEVER, dtype=np.float64)
    now[0] = float(lp[fr, 0])
    now[1] = float(lp[fr, sounds[0]])

    s_idx = np.arange(states)
    is_odd = (s_idx % 2) == 1
    tok_idx = np.minimum(s_idx // 2, max(0, L - 1))
    state_tok = np.where(is_odd, np.asarray(sounds, dtype=np.int64)[tok_idx], 0)
    can_skip2 = np.zeros(states, dtype=bool)
    for s in range(3, states, 2):
        can_skip2[s] = sounds[s // 2] != sounds[s // 2 - 1]

    for t in range(1, count):
        c0 = now
        c1 = np.empty_like(now)
        c1[0] = NEVER
        c1[1:] = now[:-1]
        c2 = np.full_like(now, NEVER)
        if states > 2:
            c2[2:] = np.where(can_skip2[2:], now[:-2], NEVER)
        best = c0.copy()
        st = np.zeros(states, dtype=np.uint8)
        m1 = c1 > best
        best = np.where(m1, c1, best)
        st = np.where(m1, np.uint8(1), st)
        m2 = c2 > best
        best = np.where(m2, c2, best)
        st = np.where(m2, np.uint8(2), st)
        steps[t] = st
        now = best + lp[fr + t, state_tok]

    s_cur = states - 1 if now[states - 1] >= now[states - 2] else states - 2
    first_t = [fr] * L
    last_t = [-1] * L
    for t in range(count - 1, -1, -1):
        if (s_cur % 2) == 1:
            k = s_cur // 2
            first_t[k] = fr + t
            if last_t[k] < 0:
                last_t[k] = fr + t
        s_cur -= int(steps[t, s_cur])
    for k in range(L):
        if last_t[k] < first_t[k]:
            last_t[k] = first_t[k]
    return first_t, last_t


def heard_place(views: DecodedViews, fr: int, until: int, sounds: Sequence[int]) -> list[int]:
    first_t, _ = heard_place_first_last(views, fr, until, sounds)
    return first_t


def heard_token_spans(
    views: DecodedViews,
    phoneme_ids: Sequence[int],
    tajweed_targets: np.ndarray | None = None,
    silence_prob_threshold: float = 0.92,
) -> tuple[list[int], list[int]]:
    n_tok = len(phoneme_ids)
    if n_tok == 0 or views.frames <= 0:
        return [], []
    first_t, last_t = heard_place_first_last(views, 0, views.frames, phoneme_ids)
    is_held: list[bool] = []
    for k, pid in enumerate(phoneme_ids):
        ch = inv.id_to_sound(int(pid))
        held = ch in inv.LONG_VOWELS
        if tajweed_targets is not None and k < tajweed_targets.shape[0]:
            row = tajweed_targets[k]
            held = held or bool(row[inv.MADD_HOLD] > 0.5 or row[inv.SHADDAH] > 0.5 or row[inv.GHUNNAH] > 0.5)
        is_held.append(held)
    blank_mask = (np.exp(views.phoneme_log_probs[:, 0].astype(np.float64)) > silence_prob_threshold).tolist()
    return spans_from_ctc_spikes(
        first_t=first_t,
        last_t=last_t,
        t_valid=views.frames,
        is_held_token=is_held,
        blank_or_noise_mask=blank_mask,
    )


def _harakat_llr(views: DecodedViews, fr: int, until: int, exp_cls: int, wrong_cls: int) -> float:
    if exp_cls == wrong_cls or until <= fr:
        return 0.0
    end = min(until, fr + CORE_FRAMES)
    hk = views.harakat_log_probs[fr:end]
    q = np.clip(views.tajweed_probs[fr:end, inv.QUALITY], 0.2, 1.0)
    diff = (hk[:, exp_cls] - hk[:, wrong_cls]).astype(np.float64)
    active = np.clip(1.0 - np.exp(hk[:, inv.NONE_SILENCE].astype(np.float64)), 0.05, 1.0) * q
    w_sum = float(np.sum(active))
    if w_sum > 1e-4:
        return float(np.sum(diff * active) / w_sum)
    return float(np.mean(diff))


def _mean_channel(views: DecodedViews, fr: int, until: int, ch: int) -> float:
    if until <= fr:
        return 0.5
    end = min(until, fr + CORE_FRAMES)
    vals = views.tajweed_probs[fr:end, ch].astype(np.float64)
    q = np.clip(views.tajweed_probs[fr:end, inv.QUALITY].astype(np.float64), 0.2, 1.0)
    w = float(np.sum(q))
    return float(np.sum(vals * q) / w) if w > 0.0 else 0.5


def _peak_channel(views: DecodedViews, fr: int, until: int, ch: int) -> float:
    a = max(0, fr - 1)
    b = min(views.frames, max(a + 1, min(until, fr + 6)))
    vals = np.sort(views.tajweed_probs[a:b, ch])[::-1]
    if vals.size == 0:
        return 0.5
    return float(0.5 * (vals[0] + vals[1])) if vals.size >= 2 else float(vals[0])


def _logit(p: float) -> float:
    c = min(1.0 - 1e-4, max(1e-4, float(p)))
    return math.log(c / (1.0 - c))


def score_fused_llr(
    views: DecodedViews,
    expected_pids: Sequence[int],
    step_idx: int,
    error_kind: str,
    expected_char: str,
    said_char: str,
) -> float:
    # Fused CTC + harakat_logits + tajweed_logits log-likelihood ratio (negative => mistake favored over reference).
    L = len(expected_pids)
    if views.frames < 4 or L < 2 or not (0 <= step_idx < L):
        return 0.0

    starts = heard_place(views, 0, views.frames, expected_pids)
    first = max(0, step_idx - 2)
    until_tok = min(L, step_idx + 3)
    fr = max(0, starts[step_idx - 2] - 2) if step_idx > 1 else max(0, starts[0] - 6)
    end = min(
        views.frames,
        starts[min(L - 1, step_idx + 2)] + 8,
        starts[step_idx + 3] + 1 if (step_idx + 3 < L) else views.frames,
    )
    if end <= fr + 1:
        fr, end = 0, views.frames

    own = list(expected_pids[first:until_tok])
    rel = step_idx - first
    span_a = max(0, min(views.frames - 1, starts[step_idx]))
    span_b = max(span_a + 1, min(views.frames, starts[step_idx + 1] if step_idx + 1 < L else end))

    if error_kind in ("internal_harakat_swap", "word_final_irab_swap"):
        wrong = list(own)
        wrong[rel] = inv.sound_to_id(said_char)
        ctc = heard_cost(views, fr, end, wrong) - heard_cost(views, fr, end, own)
        adj = 1.3 * _harakat_llr(views, span_a, span_b, inv.VOWEL_TO_HARAKAT[expected_char], inv.VOWEL_TO_HARAKAT[said_char])
        return ctc + adj

    if error_kind == "short_vowel_elongation":
        wrong = list(own)
        wrong[rel] = inv.sound_to_id(said_char)
        ctc = heard_cost(views, fr, end, wrong) - heard_cost(views, fr, end, own)
        adj = 1.2 * _harakat_llr(views, span_a, span_b, inv.VOWEL_TO_HARAKAT[expected_char], inv.VOWEL_TO_HARAKAT[said_char]) - 0.8 * _logit(
            _mean_channel(views, span_a, span_b, inv.MADD_HOLD)
        )
        return ctc + adj

    if error_kind == "madd_truncation":
        wrong = list(own)
        wrong[rel] = inv.sound_to_id(said_char)
        ctc = heard_cost(views, fr, end, wrong) - heard_cost(views, fr, end, own)
        adj = 1.0 * _harakat_llr(views, span_a, span_b, inv.VOWEL_TO_HARAKAT[expected_char], inv.VOWEL_TO_HARAKAT[said_char]) + 0.8 * _logit(
            _mean_channel(views, span_a, span_b, inv.MADD_HOLD)
        )
        return ctc + adj

    if error_kind == "sukun_vowel_insertion":
        plain_ch = inv.QALQALAH_TO_BASE.get(expected_char, expected_char)
        wrong = list(own[:rel]) + [inv.sound_to_id(plain_ch), inv.sound_to_id(said_char)] + list(own[rel + 1 :])
        ctc = heard_cost(views, fr, end, wrong) - heard_cost(views, fr, end, own)
        ext_b = min(views.frames, span_b + 4)
        adj = 1.2 * _harakat_llr(views, span_a, ext_b, inv.SUKUN, inv.VOWEL_TO_HARAKAT[said_char])
        return ctc + adj

    if error_kind == "harakat_deletion":
        if len(own) <= 1:
            return 0.0
        wrong = list(own[:rel]) + list(own[rel + 1 :])
        ctc = heard_cost(views, fr, end, wrong) - heard_cost(views, fr, end, own)
        adj = 1.2 * _harakat_llr(views, span_a, span_b, inv.VOWEL_TO_HARAKAT[expected_char], inv.SUKUN)
        return ctc + adj

    if error_kind == "qalqalah_attenuation":
        wrong = list(own)
        wrong[rel] = inv.sound_to_id(said_char)
        ctc = heard_cost(views, fr, end, wrong) - heard_cost(views, fr, end, own)
        adj = 0.9 * _logit(_peak_channel(views, span_a, span_b, inv.QALQALAH))
        return ctc + adj

    if error_kind == "shaddah_ghunnah_shortening":
        ctc = 0.0
        if said_char != expected_char and said_char in inv.CHAR_TO_ID:
            wrong = list(own)
            wrong[rel] = inv.sound_to_id(said_char)
            ctc = heard_cost(views, fr, end, wrong) - heard_cost(views, fr, end, own)
        sh_p = _peak_channel(views, span_a, span_b, inv.SHADDAH)
        gh_p = _mean_channel(views, span_a, span_b, inv.GHUNNAH)
        active_p = max(sh_p, gh_p) if expected_char in ("ن", "م", "ŋ", "ɱ") else sh_p
        return ctc + 0.95 * _logit(active_p)

    if error_kind == "tafkheem_to_tarqeeq":
        ctc = 0.0
        if said_char != expected_char and said_char in inv.CHAR_TO_ID:
            wrong = list(own)
            wrong[rel] = inv.sound_to_id(said_char)
            ctc = heard_cost(views, fr, end, wrong) - heard_cost(views, fr, end, own)
        return ctc + _logit(_mean_channel(views, span_a, span_b, inv.TAFKHEEM))

    if error_kind == "tarqeeq_to_tafkheem":
        ctc = 0.0
        if said_char != expected_char and said_char in inv.CHAR_TO_ID:
            wrong = list(own)
            wrong[rel] = inv.sound_to_id(said_char)
            ctc = heard_cost(views, fr, end, wrong) - heard_cost(views, fr, end, own)
        return ctc - _logit(_mean_channel(views, span_a, span_b, inv.TAFKHEEM))

    if error_kind == "makharij_swap":
        wrong = list(own)
        wrong[rel] = inv.sound_to_id(said_char)
        ctc = heard_cost(views, fr, end, wrong) - heard_cost(views, fr, end, own)
        exp_h = expected_char in inv.HEAVY_PHONEMES
        said_h = said_char in inv.HEAVY_PHONEMES
        adj = 0.0
        if exp_h != said_h:
            tfk = 0.8 * _logit(_mean_channel(views, span_a, span_b, inv.TAFKHEEM))
            adj = tfk if exp_h else -tfk
        return ctc + adj

    return 0.0


def _binary_metrics_from_clean_vs_err(clean_scores: Sequence[float], err_scores: Sequence[float]) -> dict[str, Any]:
    pos = [-float(s) for s in err_scores]
    neg = [-float(s) for s in clean_scores]
    if len(pos) < 2 or len(neg) < 2:
        return {"count_clean": len(neg), "count_error": len(pos), "roc_auc": None, "recall_at_1pct_fp": None, "threshold_1pct_fp": None}

    y_true = np.array([0] * len(neg) + [1] * len(pos), dtype=np.int32)
    y_score = np.array(neg + pos, dtype=np.float64)
    auc = float(roc_auc_score(y_true, y_score))

    anom_thresh_1pct = float(np.quantile(np.asarray(neg, dtype=np.float64), 0.99))
    anom_thresh_5pct = float(np.quantile(np.asarray(neg, dtype=np.float64), 0.95))
    rec_1pct = float(np.mean(np.asarray(pos, dtype=np.float64) > anom_thresh_1pct))
    rec_5pct = float(np.mean(np.asarray(pos, dtype=np.float64) > anom_thresh_5pct))

    return {
        "count_clean": len(neg),
        "count_error": len(pos),
        "roc_auc": round(auc, 4),
        "recall_at_1pct_fp": round(rec_1pct, 4),
        "recall_at_5pct_fp": round(rec_5pct, 4),
        "calibrated_limit_1pct_fp": round(-anom_thresh_1pct, 3),
        "calibrated_limit_5pct_fp": round(-anom_thresh_5pct, 3),
        "clean_median_llr": round(float(np.median(clean_scores)), 3),
        "error_median_llr": round(float(np.median(err_scores)), 3),
    }


def evaluate_heldout_reciters(
    predict_fn: Callable[[np.ndarray], DecodedViews],
    eval_records: Sequence[ds.UtteranceRecord],
    book: ds.QuranPhoneticsBook,
    max_utterances: int = 180,
    seed: int = 2026,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    synth = aug.CounterfactualSynthesizer()

    total_edit = 0
    total_ref_tok = 0
    harakat_conf = np.zeros((inv.HARAKAT_CLASSES, inv.HARAKAT_CLASSES), dtype=np.int64)
    harakat_y_true: list[int] = []
    harakat_y_scores: list[np.ndarray] = []
    internal_harakat_correct = 0
    internal_harakat_total = 0
    final_irab_correct = 0
    final_irab_total = 0
    tj_true_by_ch: list[list[int]] = [[] for _ in range(inv.TAJWEED_CHANNELS)]
    tj_score_by_ch: list[list[float]] = [[] for _ in range(inv.TAJWEED_CHANNELS)]

    clean_scores_by_kind: dict[str, list[float]] = {k: [] for k in aug.COUNTERFACTUAL_KINDS}
    err_scores_by_kind: dict[str, list[float]] = {k: [] for k in aug.COUNTERFACTUAL_KINDS}

    wrong_word_clean_costs: list[float] = []
    wrong_word_mismatch_costs: list[float] = []
    waqf_stop_false_flags = 0
    waqf_stop_trials = 0

    all_eval = list(eval_records)
    if len(all_eval) > max_utterances:
        perm_idx = np.random.default_rng(seed).permutation(len(all_eval))[:max_utterances]
        selected = [all_eval[int(i)] for i in perm_idx]
    else:
        selected = all_eval
    usable_crops: list[tuple[np.ndarray, np.ndarray, ds.WordSlicePhonetics, ds.UtteranceRecord]] = []

    for rec in selected:
        full_audio = rec.audio_array if rec.audio_array is not None else ds.load_cached_pcm(rec.audio_path)  # type: ignore[arg-type]
        crop = ds._select_breath_crop(rec, full_audio, book, rng, is_train=False)
        if crop is None:
            continue
        c0, c1, phon = crop
        if len(phon.phoneme_ids) < 4:
            continue
        prefix = full_audio[max(0, c0 - ds.CMVN_CONTEXT_SAMPLES) : c0]
        crop_wav = full_audio[c0:c1].astype(np.float32, copy=True)
        spans = aug.estimate_phoneme_spans(crop_wav, phon.phoneme_ids, phon.tajweed_targets)
        synth.donor_bank.harvest(crop_wav, phon.phoneme_ids, spans, rng=rng)
        usable_crops.append((prefix, crop_wav, phon, rec))

    for idx, (prefix, crop_wav, phon, rec) in enumerate(usable_crops):
        combined = np.concatenate([prefix, crop_wav]) if prefix.size > 0 else crop_wav
        rows = feat.extract_features(combined)[prefix.size // feat.STEP :]
        if rows.shape[0] < 24:
            continue

        views = predict_fn(rows)
        hyp_pids = ctc_greedy_decode(views)
        total_edit += levenshtein_distance(phon.phoneme_ids, hyp_pids)
        total_ref_tok += len(phon.phoneme_ids)

        span_starts, span_ends = heard_token_spans(views, phon.phoneme_ids, phon.tajweed_targets)
        word_end_set = set(phon.word_end_indices)
        for k, true_h in enumerate(phon.harakat_targets):
            a = span_starts[k]
            b = span_ends[k]
            b_core = max(a + 1, min(views.frames, min(b, a + CORE_FRAMES)))
            ch = inv.id_to_sound(phon.phoneme_ids[k])

            if true_h > 0 and ((true_h == inv.SUKUN and not inv.is_vowel(ch)) or (true_h > inv.SUKUN and inv.is_vowel(ch))):
                mean_hk = np.mean(views.harakat_log_probs[a:b_core, 1:], axis=0)
                pred_h = int(np.argmax(mean_hk)) + 1
                harakat_conf[true_h, pred_h] += 1
                harakat_y_true.append(int(true_h))
                harakat_y_scores.append(mean_hk.astype(np.float64))
                if true_h in (inv.FATHA, inv.KASRA, inv.DAMMA):
                    if k in word_end_set:
                        final_irab_total += 1
                        if pred_h == true_h:
                            final_irab_correct += 1
                    else:
                        internal_harakat_total += 1
                        if pred_h == true_h:
                            internal_harakat_correct += 1

            if ch and ch != inv.NOISE_CHAR and k < phon.tajweed_targets.shape[0]:
                t_row = phon.tajweed_targets[k]
                if not inv.is_vowel(ch):
                    tj_true_by_ch[inv.SHADDAH].append(1 if t_row[inv.SHADDAH] > 0.5 else 0)
                    tj_score_by_ch[inv.SHADDAH].append(_peak_channel(views, a, b_core, inv.SHADDAH))
                    tj_true_by_ch[inv.GHUNNAH].append(1 if t_row[inv.GHUNNAH] > 0.5 else 0)
                    tj_score_by_ch[inv.GHUNNAH].append(_mean_channel(views, a, b_core, inv.GHUNNAH))
                    tj_true_by_ch[inv.TAFKHEEM].append(1 if t_row[inv.TAFKHEEM] > 0.5 else 0)
                    tj_score_by_ch[inv.TAFKHEEM].append(_mean_channel(views, a, b_core, inv.TAFKHEEM))
                    tj_true_by_ch[inv.QALQALAH].append(1 if t_row[inv.QALQALAH] > 0.5 else 0)
                    tj_score_by_ch[inv.QALQALAH].append(_peak_channel(views, a, b_core, inv.QALQALAH))
                else:
                    tj_true_by_ch[inv.MADD_HOLD].append(1 if t_row[inv.MADD_HOLD] > 0.5 else 0)
                    tj_score_by_ch[inv.MADD_HOLD].append(_mean_channel(views, a, b_core, inv.MADD_HOLD))
                tj_true_by_ch[inv.QUALITY].append(1)
                tj_score_by_ch[inv.QUALITY].append(float(np.mean(views.tajweed_probs[a:b_core, inv.QUALITY])))

        if idx < 48:
            nc = aug.generate_noise_crop(1.8, rng)
            nc_rows = feat.extract_features(nc.audio)
            if nc_rows.shape[0] >= 20:
                nc_views = predict_fn(nc_rows)
                tj_true_by_ch[inv.QUALITY].append(0)
                tj_score_by_ch[inv.QUALITY].append(float(np.mean(nc_views.tajweed_probs[:, inv.QUALITY])))

        if rec.surah > 0 and rec.ayah > 0:
            words = book.words_of(rec.surah, rec.ayah)
            if words and words[-1].joined and words[-1].joined != words[-1].sounds:
                waqf_stop_trials += 1
                wasl_phon = book.slice_phonetics(rec.surah, rec.ayah, 0, len(words), starts_after_pause=True, stops_at_end=False)
                stop_cost = heard_cost(views, 0, views.frames, phon.phoneme_ids)
                wasl_cost = heard_cost(views, 0, views.frames, wasl_phon.phoneme_ids)
                if (wasl_cost - stop_cost) < -3.0:
                    waqf_stop_false_flags += 1

        own_cost_per_tok = heard_cost(views, 0, views.frames, phon.phoneme_ids) / max(4, len(phon.phoneme_ids))
        wrong_word_clean_costs.append(-own_cost_per_tok)
        other_phon = usable_crops[(idx + 7) % len(usable_crops)][2]
        if other_phon.phoneme_ids != phon.phoneme_ids:
            other_cost_per_tok = heard_cost(views, 0, views.frames, other_phon.phoneme_ids) / max(4, len(other_phon.phoneme_ids))
            wrong_word_mismatch_costs.append(-other_cost_per_tok)

        for kind in aug.COUNTERFACTUAL_KINDS:
            if len(err_scores_by_kind[kind]) >= 90:
                continue
            cf = synth.synthesize(
                audio=crop_wav,
                phoneme_ids=phon.phoneme_ids,
                harakat_targets=phon.harakat_targets,
                tajweed_targets=phon.tajweed_targets,
                word_end_indices=phon.word_end_indices,
                preferred_kind=kind,
                rng=rng,
            )
            if not cf.is_counterfactual or cf.error_kind != kind:
                continue

            orig_step = (cf.edit_index + 1) if kind == "harakat_deletion" else cf.edit_index
            if not (0 <= orig_step < len(phon.phoneme_ids)):
                continue

            said_probe = cf.said_char
            clean_llr = score_fused_llr(views, phon.phoneme_ids, orig_step, kind, cf.expected_char, said_probe)

            cf_combined = np.concatenate([prefix, cf.audio]) if prefix.size > 0 else cf.audio
            cf_rows = feat.extract_features(cf_combined)[prefix.size // feat.STEP :]
            if cf_rows.shape[0] < 24:
                continue
            cf_views = predict_fn(cf_rows)
            err_llr = score_fused_llr(cf_views, phon.phoneme_ids, orig_step, kind, cf.expected_char, said_probe)

            clean_scores_by_kind[kind].append(clean_llr)
            err_scores_by_kind[kind].append(err_llr)

    per = float(total_edit) / float(max(1, total_ref_tok))
    active_conf = harakat_conf[1:, 1:]
    internal_short_conf = harakat_conf[2:5, 2:5]
    harakat_acc = float(np.trace(active_conf)) / float(max(1, active_conf.sum()))
    short_vowel_acc = float(np.trace(internal_short_conf)) / float(max(1, internal_short_conf.sum()))
    sukun_recall = float(harakat_conf[inv.SUKUN, inv.SUKUN]) / float(max(1, harakat_conf[inv.SUKUN, 1:].sum()))
    madd_conf = harakat_conf[5:8, 5:8]
    madd_vowel_acc = float(np.trace(madd_conf)) / float(max(1, harakat_conf[5:8, 1:].sum()))

    harakat_per_class_auc: dict[str, float | None] = {}
    if len(harakat_y_true) >= 10:
        y_arr = np.asarray(harakat_y_true, dtype=np.int32)
        s_mat = np.vstack(harakat_y_scores)
        valid_aucs: list[float] = []
        for cls_id in range(1, inv.HARAKAT_CLASSES):
            cls_name = inv.HARAKAT_NAMES[cls_id]
            bin_y = (y_arr == cls_id).astype(np.int32)
            if 0 < int(bin_y.sum()) < bin_y.size:
                val_auc = round(float(roc_auc_score(bin_y, s_mat[:, cls_id - 1])), 4)
                harakat_per_class_auc[cls_name] = val_auc
                valid_aucs.append(val_auc)
            else:
                harakat_per_class_auc[cls_name] = None
        harakat_per_class_auc["MACRO_AVG"] = round(float(np.mean(valid_aucs)), 4) if valid_aucs else None

    tajweed_channel_auc: dict[str, float | None] = {}
    valid_tj_aucs: list[float] = []
    for ch_id in range(inv.TAJWEED_CHANNELS):
        ch_name = inv.TAJWEED_NAMES[ch_id]
        yb = np.asarray(tj_true_by_ch[ch_id], dtype=np.int32)
        sb = np.asarray(tj_score_by_ch[ch_id], dtype=np.float64)
        if yb.size >= 6 and 0 < int(yb.sum()) < yb.size:
            c_auc = round(float(roc_auc_score(yb, sb)), 4)
            tajweed_channel_auc[ch_name] = c_auc
            valid_tj_aucs.append(c_auc)
        else:
            tajweed_channel_auc[ch_name] = None
    tajweed_channel_auc["MACRO_AVG"] = round(float(np.mean(valid_tj_aucs)), 4) if valid_tj_aucs else None

    suite_metrics = {
        kind: _binary_metrics_from_clean_vs_err(clean_scores_by_kind[kind], err_scores_by_kind[kind])
        for kind in aug.COUNTERFACTUAL_KINDS
    }
    wrong_word_metrics = _binary_metrics_from_clean_vs_err(
        wrong_word_clean_costs,
        wrong_word_mismatch_costs,
    )

    return {
        "utterances_evaluated": len(usable_crops),
        "total_reference_phonemes": total_ref_tok,
        "per": round(per, 4),
        "harakat_7class_accuracy": round(harakat_acc, 4),
        "short_harakat_aiu_accuracy": round(short_vowel_acc, 4),
        "internal_short_harakat_accuracy": round(internal_harakat_correct / float(max(1, internal_harakat_total)), 4),
        "word_final_irab_accuracy": round(final_irab_correct / float(max(1, final_irab_total)), 4),
        "sukun_accuracy": round(sukun_recall, 4),
        "madd_long_vowel_accuracy": round(madd_vowel_acc, 4),
        "harakat_per_class_roc_auc": harakat_per_class_auc,
        "tajweed_per_channel_roc_auc": tajweed_channel_auc,
        "harakat_confusion_labels": list(inv.HARAKAT_NAMES[1:]),
        "harakat_confusion_matrix": active_conf.tolist(),
        "waqf_stop_control": {
            "trials": waqf_stop_trials,
            "false_positive_flags": waqf_stop_false_flags,
            "false_positive_rate": round(waqf_stop_false_flags / float(max(1, waqf_stop_trials)), 4),
        },
        "wrong_word_detection": wrong_word_metrics,
        "mistake_suites": suite_metrics,
    }


def evaluate_qdat_learners(
    predict_fn: Callable[[np.ndarray], DecodedViews],
    qdat_clips: Sequence[ds.QdatClip],
    book: ds.QuranPhoneticsBook,
) -> dict[str, Any]:
    phon = book.phonemize_uthmani_text(QDAT_UTHMANI_VERSE, stop_at_end=True)
    if phon is None or not phon.phoneme_ids:
        return {"evaluated": 0}

    pids = phon.phoneme_ids
    chars = [inv.id_to_sound(p) for p in pids]
    marks = phon.marks

    munfasil_idxs = [i for i, (c, m) in enumerate(zip(chars, marks)) if m == "f" or (c == "ā" and i + 1 < len(chars) and chars[i + 1] == "ء")]
    tight_noon_idxs = [i for i, (c, m) in enumerate(zip(chars, marks)) if c == "ن" and m in ("g", "d")]
    ikhfa_idxs = [i for i, c in enumerate(chars) if c == "ŋ"]

    y_munfasil, s_munfasil = [], []
    y_noon, s_noon = [], []
    y_ikhfa, s_ikhfa = [], []

    for clip in qdat_clips:
        rows = feat.extract_features(clip.audio)
        if rows.shape[0] < 30:
            continue
        views = predict_fn(rows)
        starts = heard_place(views, 0, views.frames, pids)

        cv_lens = [
            starts[i + 1] - starts[i - 1]
            for i in range(1, len(pids) - 1)
            if chars[i] in inv.SHORT_VOWELS and not inv.is_vowel(chars[i - 1]) and 3 <= (starts[i + 1] - starts[i - 1]) <= 45
        ]
        pace = float(np.median(cv_lens)) if len(cv_lens) >= 2 else 9.5

        if munfasil_idxs:
            scores_m = []
            for idx in munfasil_idxs:
                a = starts[idx]
                b = starts[idx + 1] if idx + 1 < len(starts) else views.frames
                b = max(a + 1, min(views.frames, b))
                hold_ratio = (b - max(0, starts[idx - 1])) / max(pace, 3.0)
                madd_p = _mean_channel(views, a, b, inv.MADD_HOLD)
                hk_llr = _harakat_llr(views, a, b, inv.MADD_ALIF, inv.FATHA)
                scores_m.append(1.1 * hold_ratio + 0.8 * _logit(madd_p) + 0.6 * hk_llr)
            y_munfasil.append(int(clip.separate_tide))
            s_munfasil.append(float(np.mean(scores_m)))

        if tight_noon_idxs:
            idx = tight_noon_idxs[0]
            a = starts[idx]
            b = max(a + 1, min(views.frames, starts[idx + 1] if idx + 1 < len(starts) else views.frames))
            hold_ratio = (b - a) / max(pace * 0.5, 2.0)
            gh_p = _mean_channel(views, a, b, inv.GHUNNAH)
            sh_p = _peak_channel(views, a, b, inv.SHADDAH)
            y_noon.append(int(clip.the_tight_noon))
            s_noon.append(0.9 * hold_ratio + 0.85 * _logit(gh_p) + 0.55 * _logit(sh_p))

        if ikhfa_idxs:
            idx = ikhfa_idxs[0]
            a = starts[idx]
            b = max(a + 1, min(views.frames, starts[idx + 1] if idx + 1 < len(starts) else views.frames))
            hold_ratio = (b - a) / max(pace * 0.5, 2.0)
            gh_p = _mean_channel(views, a, b, inv.GHUNNAH)
            id_ng = inv.sound_to_id("ŋ")
            id_n = inv.sound_to_id("ن")
            ph_diff = float(np.mean(views.raw_phoneme_log_probs[a:b, id_ng] - views.raw_phoneme_log_probs[a:b, id_n]))
            y_ikhfa.append(int(clip.concealment))
            s_ikhfa.append(0.7 * hold_ratio + 0.85 * _logit(gh_p) + 0.8 * ph_diff)

    def _safe_auc(y: list[int], s: list[float]) -> dict[str, Any]:
        arr_y = np.asarray(y, dtype=np.int32)
        arr_s = np.asarray(s, dtype=np.float64)
        if arr_y.size < 4 or len(np.unique(arr_y)) < 2:
            return {"count": int(arr_y.size), "positive_rate": float(np.mean(arr_y)) if arr_y.size else 0.0, "roc_auc": None}
        return {
            "count": int(arr_y.size),
            "positive_rate": round(float(np.mean(arr_y)), 4),
            "roc_auc": round(float(roc_auc_score(arr_y, arr_s)), 4),
        }

    return {
        "clips_evaluated": len(y_munfasil),
        "unique_speakers": len({c.speaker_id for c in qdat_clips}),
        "madd_munfasil_separate_tide": _safe_auc(y_munfasil, s_munfasil),
        "ghunnah_mushaddad_tight_noon": _safe_auc(y_noon, s_noon),
        "ikhfa_noon_concealment": _safe_auc(y_ikhfa, s_ikhfa),
    }


def derive_calibrated_thresholds(heldout_report: dict[str, Any]) -> dict[str, float]:
    suites = heldout_report.get("mistake_suites", {})

    def _pick(suite_key: str, default_val: float, lo: float, hi: float) -> float:
        m = suites.get(suite_key) or {}
        cal = m.get("calibrated_limit_1pct_fp")
        if cal is None:
            return default_val
        return round(float(min(hi, max(lo, float(cal)))), 2)

    vowel_int = _pick("internal_harakat_swap", -2.6, -4.5, -1.6)
    vowel_irab = _pick("word_final_irab_swap", -2.6, -4.5, -1.6)
    return {
        "VOWEL": round(min(vowel_int, vowel_irab), 2),
        "OVERLONG": _pick("short_vowel_elongation", -2.8, -4.8, -1.8),
        "SHORTENED": _pick("madd_truncation", -2.6, -4.6, -1.7),
        "SUKUN_VOWEL": _pick("sukun_vowel_insertion", -2.8, -4.8, -1.8),
        "DROPPED_VOWEL": _pick("harakat_deletion", -3.2, -5.2, -2.0),
        "QALQALAH": _pick("qalqalah_attenuation", -3.0, -4.8, -1.8),
        "NOON": _pick("shaddah_ghunnah_shortening", -2.5, -4.5, -1.6),
        "WEIGHT": _pick("tafkheem_to_tarqeeq", -2.5, -4.5, -1.6),
        "LETTER": _pick("makharij_swap", -3.2, -5.2, -2.0),
        "TAFKHEEM_HEAD": -1.65,
        "TARQEEQ_HEAD": -1.75,
        "GHUNNAH_HEAD": -1.75,
        "HELD_LONGEST": 3.25,
        "HELD_CONNECTED": 2.75,
        "HELD_SEPARATE": 1.85,
        "HELD_NATURAL": 1.15,
        "HELD_GHUNNAH": 1.70,
        "HELD_HIDDEN": 1.30,
        "HELD_SHADDAH": 1.25,
        "HELD_OVERLONG": 1.55,
    }


def run_full_benchmark(
    onnx_path: Path,
    report_out_path: Path,
    cache_root: Path,
    repo_root: Path | None = None,
    eval_records: Sequence[ds.UtteranceRecord] | None = None,
    max_eval_utterances: int = 200,
    max_qdat_clips: int | None = 600,
    training_summary: dict[str, Any] | None = None,
    onnx_export_report: dict[str, Any] | None = None,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    root = repo_root or Path(__file__).resolve().parents[1]
    book = ds.QuranPhoneticsBook(root)

    if onnx_export_report is None and checkpoint_path is not None and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = ckpt.get("ema_state_dict") or ckpt.get("model_state_dict") or ckpt
        pt_model = ManaarConformerV1(ManaarConformerConfig())
        pt_model.load_state_dict(state, strict=False)
        onnx_export_report = exp_onnx.verify_exported_onnx(pt_model, onnx_path)

    if eval_records is None:
        eval_specs = [r for r in ds.EVERYAYAH_RECITERS if r.split == "eval"]
        eval_records = ds.fetch_everyayah_corpus(
            book=book,
            cache_root=cache_root,
            repo_root=root,
            reciters=eval_specs,
            max_ayahs_eval_reciter=max_eval_utterances // max(1, len(eval_specs)) + 20,
        )

    predict_fn = build_predictor_from_onnx(onnx_path, intra_threads=2)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    bench_x = np.random.default_rng(7).standard_normal((1, 100, feat.WIDTH)).astype(np.float32)
    bench_l = np.array([100], dtype=np.int64)
    for _ in range(5):
        sess.run(None, {"features": bench_x, "lengths_10ms": bench_l})
    t0 = time.perf_counter()
    for _ in range(30):
        sess.run(None, {"features": bench_x, "lengths_10ms": bench_l})
    latency_ms = ((time.perf_counter() - t0) * 1000.0) / 30.0

    heldout_metrics = evaluate_heldout_reciters(
        predict_fn=predict_fn,
        eval_records=eval_records,
        book=book,
        max_utterances=max_eval_utterances,
    )

    try:
        qdat_clips = ds.fetch_qdat_benchmark(cache_root=cache_root, max_clips=max_qdat_clips)
        qdat_metrics = evaluate_qdat_learners(predict_fn=predict_fn, qdat_clips=qdat_clips, book=book)
    except Exception as exc:
        qdat_metrics = {"error": str(exc), "clips_evaluated": 0}

    calibrated = derive_calibrated_thresholds(heldout_metrics)
    size_bytes = onnx_path.stat().st_size
    sha256_hex = exp_onnx.sha256_file(onnx_path)

    int8_parity: dict[str, Any] | None = None
    if onnx_export_report and "parity" in onnx_export_report:
        rows_p = onnx_export_report["parity"]
        int8_parity = {
            "phoneme_logit_mean_mae": round(float(np.mean([r["int8_phoneme_mae"] for r in rows_p])), 5),
            "harakat_logit_mean_mae": round(float(np.mean([r["int8_harakat_mae"] for r in rows_p])), 5),
            "tajweed_logit_mean_mae": round(float(np.mean([r["int8_tajweed_mae"] for r in rows_p])), 5),
            "phoneme_logit_max_diff": round(float(max(r["int8_phoneme_max_diff"] for r in rows_p)), 5),
            "harakat_logit_max_diff": round(float(max(r["int8_harakat_max_diff"] for r in rows_p)), 5),
            "tajweed_logit_max_diff": round(float(max(r["int8_tajweed_max_diff"] for r in rows_p)), 5),
            "batch_padding_invariance_max_diff": onnx_export_report.get("batch_padding_invariance_max_diff"),
            "excluded_fp32_head_matmuls": onnx_export_report.get("excluded_head_matmuls", []),
            "per_length_rows": rows_p,
        }

    report: dict[str, Any] = {
        "model": "manaar-tajweed-v1",
        "author": "Mohamed Hany Afifi",
        "project": "Manaar Tajweed AI",
        "onnx_artifact": {
            "filename": onnx_path.name,
            "bytes": size_bytes,
            "megabytes": round(size_bytes / (1024.0 * 1024.0), 3),
            "sha256": sha256_hex,
            "num_phonemes": inv.NUM_PHONEMES,
            "harakat_classes": inv.HARAKAT_CLASSES,
            "tajweed_channels": inv.TAJWEED_CHANNELS,
            "cpu_latency_1s_ms_2threads": round(latency_ms, 2),
            "realtime_factor": round(1000.0 / max(latency_ms, 1e-3), 1),
        },
        "int8_parity": int8_parity,
        "heldout_reciter_benchmark": heldout_metrics,
        "qdat_real_learner_benchmark": qdat_metrics,
        "calibrated_thresholds": calibrated,
    }
    if training_summary is not None:
        report["training_summary"] = training_summary

    report_out_path.parent.mkdir(parents=True, exist_ok=True)
    report_out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ManaarConformerV1 INT8 ONNX across Harakat and Tajweed suites.")
    parser.add_argument("--onnx", type=Path, default=Path("models/manaar-tajweed-v1-int8.onnx"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=Path("benchmarks/manaar-tajweed-v1-report.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--max-eval", type=int, default=200)
    parser.add_argument("--max-qdat", type=int, default=600)
    args = parser.parse_args()

    rep = run_full_benchmark(
        onnx_path=args.onnx,
        report_out_path=args.report,
        cache_root=args.cache_dir,
        max_eval_utterances=args.max_eval,
        max_qdat_clips=args.max_qdat,
        checkpoint_path=args.checkpoint,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
