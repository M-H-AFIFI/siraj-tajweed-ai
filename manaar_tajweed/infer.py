from __future__ import annotations

import argparse
import functools
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import signal
import soundfile as sf

from . import eval_benchmark as eb
from . import features as feat
from . import inventory as inv
from . import uthmani_phonemizer as up
from .losses import spans_from_ctc_spikes

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "manaar-tajweed-v1-int8.onnx"
WRONG_PASSAGE_COST_LIMIT = 2.2


def load_wav_16k_mono(wav_path: Path | str) -> np.ndarray:
    pcm, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = pcm.mean(axis=1, dtype=np.float32) if pcm.shape[1] > 1 else pcm[:, 0]
    if int(sr) != feat.SAMPLE_RATE:
        g = math.gcd(int(sr), feat.SAMPLE_RATE)
        mono = signal.resample_poly(mono, feat.SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32)


@functools.lru_cache(maxsize=4)
def _cached_predictor(model_path_str: str, intra_threads: int = 2):
    return eb.build_predictor_from_onnx(Path(model_path_str), intra_threads=intra_threads)


def _align_token_spans(
    views: eb.DecodedViews,
    phoneme_ids: Sequence[int],
    tajweed_targets: np.ndarray,
) -> tuple[list[int], list[int]]:
    if not phoneme_ids or views.frames <= 0:
        return [], []
    first_t, last_t = eb.heard_place_first_last(views, 0, views.frames, phoneme_ids)
    is_held: list[bool] = []
    for k, pid in enumerate(phoneme_ids):
        ch = inv.id_to_sound(int(pid))
        row = tajweed_targets[k]
        held = (
            ch in inv.LONG_VOWELS
            or bool(row[inv.MADD_HOLD] > 0.5)
            or bool(row[inv.SHADDAH] > 0.5)
            or bool(row[inv.GHUNNAH] > 0.5)
        )
        is_held.append(held)
    blank_mask = (np.exp(views.phoneme_log_probs[:, 0].astype(np.float64)) > 0.92).tolist()
    return spans_from_ctc_spikes(
        first_t=first_t,
        last_t=last_t,
        t_valid=views.frames,
        is_held_token=is_held,
        blank_or_noise_mask=blank_mask,
    )


def _window_peak(arr: np.ndarray, a: int, b: int) -> float:
    lo = max(0, a)
    hi = min(int(arr.shape[0]), max(lo + 1, b))
    vals = np.sort(arr[lo:hi])[::-1]
    return float(0.5 * (vals[0] + vals[1])) if vals.size >= 2 else float(vals[0])


def check_recitation(
    wav_path: Path | str,
    *,
    surah: int | None = None,
    ayah: int | None = None,
    text: str | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    intra_threads: int = 2,
) -> dict[str, Any]:
    pcm = load_wav_16k_mono(wav_path)
    rows_10ms = feat.extract_features(pcm)
    if rows_10ms.shape[0] < 4:
        raise ValueError(f"Audio too short for Conformer inference ({rows_10ms.shape[0]} frames).")

    resolved_model = str(Path(model_path).resolve())
    views = _cached_predictor(resolved_model, intra_threads)(rows_10ms)
    greedy_ids = eb.ctc_greedy_decode(views)
    decoded_phonemes = inv.decode_ids(greedy_ids)
    duration_sec = round(float(pcm.shape[0]) / float(feat.SAMPLE_RATE), 3)

    if surah is None and text is None:
        hk_preds = np.argmax(views.harakat_log_probs, axis=-1)
        hk_counts = {
            name: int(np.sum(hk_preds == idx))
            for idx, name in enumerate(inv.HARAKAT_NAMES)
        }
        tj_means = {
            name: round(float(np.mean(views.tajweed_probs[:, idx])), 4)
            for idx, name in enumerate(inv.TAJWEED_NAMES)
        }
        return {
            "mode": "free_decode",
            "passed": True,
            "duration_sec": duration_sec,
            "frames_20ms": views.frames,
            "decoded_phonemes": decoded_phonemes,
            "harakat_frame_counts": hk_counts,
            "tajweed_channels": tj_means,
            "issues": [],
        }

    if surah is not None:
        if ayah is None:
            raise ValueError("Both --surah and --ayah are required when checking by verse number.")
        waqf_ref = up.phonemize_ayah(int(surah), int(ayah), join_next=False)
        wasl_ref = up.phonemize_ayah(int(surah), int(ayah), join_next=True)
    else:
        assert text is not None
        waqf_ref = up.phonemize_text(text, stop_at_end=True)
        wasl_ref = up.phonemize_text(text, stop_at_end=False)

    if not waqf_ref.phoneme_ids:
        raise ValueError("Reference text produced zero Hafs phonemes.")

    waqf_cost = eb.heard_cost(views, 0, views.frames, waqf_ref.phoneme_ids) / len(waqf_ref.phoneme_ids)
    wasl_cost = eb.heard_cost(views, 0, views.frames, wasl_ref.phoneme_ids) / max(1, len(wasl_ref.phoneme_ids))
    waqf_stopped = bool(waqf_cost <= wasl_cost + 0.15)
    ref = waqf_ref if waqf_stopped else wasl_ref
    cost_per_token = float(waqf_cost if waqf_stopped else wasl_cost)

    issues: list[dict[str, Any]] = []
    if cost_per_token > WRONG_PASSAGE_COST_LIMIT:
        issues.append({
            "category": "passage",
            "kind": "wrong_passage",
            "cost_per_token": round(cost_per_token, 4),
            "expected_phonemes": ref.sounds,
            "decoded_phonemes": decoded_phonemes,
        })
        return {
            "mode": "reference_check",
            "passed": False,
            "wrong_passage": True,
            "waqf_stop_exempt": waqf_stopped,
            "surah": ref.surah,
            "ayah": ref.ayah,
            "text_uthmani": ref.text_uthmani,
            "duration_sec": duration_sec,
            "cost_per_token": round(cost_per_token, 4),
            "expected_phonemes": ref.sounds,
            "decoded_phonemes": decoded_phonemes,
            "harakat_tokens": [],
            "tajweed_channels": {
                name: round(float(np.mean(views.tajweed_probs[:, idx])), 4)
                for idx, name in enumerate(inv.TAJWEED_NAMES)
            },
            "issues": issues,
        }

    tj_targets = np.asarray(ref.tajweed_mask, dtype=np.float32)
    span_starts, span_ends = _align_token_spans(views, ref.phoneme_ids, tj_targets)
    n_tok = len(ref.phoneme_ids)

    tok_to_word: list[up.WordPhonetics] = [ref.words[0]] * n_tok
    word_end_indices: set[int] = set()
    for w in ref.words:
        for k in range(w.start_phoneme, min(n_tok, w.end_phoneme)):
            tok_to_word[k] = w
        if w.end_phoneme > w.start_phoneme:
            word_end_indices.add(w.end_phoneme - 1)

    waqf_exempt_tokens: set[int] = set()
    waqf_stop_madd_tokens: set[int] = set()
    if waqf_stopped and ref.words:
        last_w = ref.words[-1]
        if last_w.end_phoneme > last_w.start_phoneme:
            waqf_exempt_tokens.add(last_w.end_phoneme - 1)
        for k in range(last_w.start_phoneme, min(n_tok, last_w.end_phoneme)):
            if k < len(ref.marks) and ref.marks[k] == inv.MARK_MADD_STOP:
                waqf_stop_madd_tokens.add(k)

    harakat_tokens: list[dict[str, Any]] = []
    tj_channel_Buckets: dict[str, list[float]] = {name: [] for name in inv.TAJWEED_NAMES}

    for k, pid in enumerate(ref.phoneme_ids):
        ch = inv.id_to_sound(int(pid))
        true_h = int(ref.harakat_target[k])
        t_row = tj_targets[k]
        w_obj = tok_to_word[k]
        a, b = span_starts[k], span_ends[k]
        b_core = max(a + 1, min(views.frames, min(b, a + eb.CORE_FRAMES)))
        start_ms = a * 20
        end_ms = b * 20

        eval_hk = (true_h == inv.SUKUN and not inv.is_vowel(ch)) or (true_h > inv.SUKUN and inv.is_vowel(ch))
        if eval_hk:
            mean_hk = np.mean(views.harakat_log_probs[a:b_core, 1:], axis=0)
            pred_h = int(np.argmax(mean_hk)) + 1
            is_exempt = k in waqf_exempt_tokens
            is_joined_word_end = (k in word_end_indices) and (w_obj.word_index < len(ref.words) - 1 or not waqf_stopped)
            harakat_tokens.append({
                "token_index": k,
                "word_index": w_obj.word_index,
                "word": w_obj.text_uthmani,
                "phoneme": ch,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "expected": inv.HARAKAT_NAMES[true_h],
                "predicted": inv.HARAKAT_NAMES[pred_h],
                "waqf_exempt": is_exempt,
            })

            if not is_exempt:
                if true_h in (inv.FATHA, inv.KASRA, inv.DAMMA):
                    swap_kind = "word_final_irab_swap" if is_joined_word_end else "internal_harakat_swap"
                    long_alt = inv.SHORT_TO_LONG[ch]
                    elong_llr = eb.score_fused_llr(views, ref.phoneme_ids, k, "short_vowel_elongation", ch, long_alt)
                    if pred_h in (inv.MADD_ALIF, inv.MADD_YA, inv.MADD_WAW) or elong_llr < -1.8:
                        issues.append({
                            "category": "harakat",
                            "kind": "short_vowel_elongation",
                            "token_index": k,
                            "word_index": w_obj.word_index,
                            "word": w_obj.text_uthmani,
                            "expected": inv.HARAKAT_NAMES[true_h],
                            "predicted": inv.HARAKAT_NAMES[pred_h],
                            "start_ms": start_ms,
                        })
                    elif pred_h == inv.SUKUN:
                        issues.append({
                            "category": "harakat",
                            "kind": "harakat_deletion",
                            "token_index": k,
                            "word_index": w_obj.word_index,
                            "word": w_obj.text_uthmani,
                            "expected": inv.HARAKAT_NAMES[true_h],
                            "predicted": "SUKUN",
                            "start_ms": start_ms,
                        })
                    else:
                        other_vowels = [v for v in inv.SHORT_VOWELS if v != ch]
                        worst_v = min(other_vowels, key=lambda v: eb.score_fused_llr(views, ref.phoneme_ids, k, swap_kind, ch, v))
                        worst_llr = eb.score_fused_llr(views, ref.phoneme_ids, k, swap_kind, ch, worst_v)
                        if pred_h != true_h or worst_llr < -1.6:
                            said_hk = pred_h if pred_h != true_h else inv.VOWEL_TO_HARAKAT[worst_v]
                            issues.append({
                                "category": "harakat",
                                "kind": swap_kind,
                                "token_index": k,
                                "word_index": w_obj.word_index,
                                "word": w_obj.text_uthmani,
                                "expected": inv.HARAKAT_NAMES[true_h],
                                "predicted": inv.HARAKAT_NAMES[said_hk],
                                "start_ms": start_ms,
                            })
                elif true_h == inv.SUKUN and pred_h != inv.SUKUN:
                    issues.append({
                        "category": "harakat",
                        "kind": "sukun_vowel_insertion",
                        "token_index": k,
                        "word_index": w_obj.word_index,
                        "word": w_obj.text_uthmani,
                        "expected": "SUKUN",
                        "predicted": inv.HARAKAT_NAMES[pred_h],
                        "start_ms": start_ms,
                    })
                elif true_h in (inv.MADD_ALIF, inv.MADD_YA, inv.MADD_WAW):
                    trunc_llr = eb.score_fused_llr(views, ref.phoneme_ids, k, "madd_truncation", ch, inv.LONG_TO_SHORT[ch])
                    if (pred_h in (inv.FATHA, inv.KASRA, inv.DAMMA) or trunc_llr < -1.7) and k not in waqf_stop_madd_tokens:
                        issues.append({
                            "category": "harakat",
                            "kind": "madd_truncation",
                            "token_index": k,
                            "word_index": w_obj.word_index,
                            "word": w_obj.text_uthmani,
                            "expected": inv.HARAKAT_NAMES[true_h],
                            "predicted": inv.HARAKAT_NAMES[pred_h],
                            "start_ms": start_ms,
                        })
                    elif pred_h != true_h and pred_h not in (inv.FATHA, inv.KASRA, inv.DAMMA):
                        issues.append({
                            "category": "harakat",
                            "kind": "harakat_swap",
                            "token_index": k,
                            "word_index": w_obj.word_index,
                            "word": w_obj.text_uthmani,
                            "expected": inv.HARAKAT_NAMES[true_h],
                            "predicted": inv.HARAKAT_NAMES[pred_h],
                            "start_ms": start_ms,
                        })

        if ch and ch != inv.NOISE_CHAR:
            q_score = float(np.mean(views.tajweed_probs[a:b_core, inv.QUALITY]))
            tj_channel_Buckets["QUALITY"].append(q_score)

            if not inv.is_vowel(ch):
                if t_row[inv.SHADDAH] > 0.5:
                    sh_score = _window_peak(views.tajweed_probs[:, inv.SHADDAH], a - 1, b + 1)
                    tj_channel_Buckets["SHADDAH"].append(sh_score)
                    if sh_score < 0.25:
                        issues.append({"category": "tajweed", "kind": "shaddah_shortening", "channel": "SHADDAH", "word": w_obj.text_uthmani, "phoneme": ch, "score": round(sh_score, 4), "start_ms": start_ms})
                if t_row[inv.GHUNNAH] > 0.5:
                    gh_score = max(
                        float(np.mean(views.tajweed_probs[a:b, inv.GHUNNAH])),
                        _window_peak(views.tajweed_probs[:, inv.GHUNNAH], a - 1, b + 1),
                    )
                    tj_channel_Buckets["GHUNNAH"].append(gh_score)
                    if gh_score < 0.25:
                        issues.append({"category": "tajweed", "kind": "weak_ghunnah", "channel": "GHUNNAH", "word": w_obj.text_uthmani, "phoneme": ch, "score": round(gh_score, 4), "start_ms": start_ms})
                if t_row[inv.TAFKHEEM] > 0.5:
                    tf_score = float(np.mean(views.tajweed_probs[a:b_core, inv.TAFKHEEM]))
                    tj_channel_Buckets["TAFKHEEM"].append(tf_score)
                    if tf_score < 0.25:
                        issues.append({"category": "tajweed", "kind": "tafkheem_to_tarqeeq", "channel": "TAFKHEEM", "word": w_obj.text_uthmani, "phoneme": ch, "score": round(tf_score, 4), "start_ms": start_ms})
                elif ch in ("س", "ت", "د", "ذ", "ك"):
                    tf_light = float(np.mean(views.tajweed_probs[a:b_core, inv.TAFKHEEM]))
                    if tf_light > 0.88:
                        issues.append({"category": "tajweed", "kind": "tarqeeq_to_tafkheem", "channel": "TAFKHEEM", "word": w_obj.text_uthmani, "phoneme": ch, "score": round(tf_light, 4), "start_ms": start_ms})
                if t_row[inv.QALQALAH] > 0.5:
                    qq_score = _window_peak(views.tajweed_probs[:, inv.QALQALAH], a - 1, b + 2)
                    tj_channel_Buckets["QALQALAH"].append(qq_score)
                    if qq_score < 0.18:
                        issues.append({"category": "tajweed", "kind": "qalqalah_attenuation", "channel": "QALQALAH", "word": w_obj.text_uthmani, "phoneme": ch, "score": round(qq_score, 4), "start_ms": start_ms})
            elif t_row[inv.MADD_HOLD] > 0.5:
                md_score = float(np.mean(views.tajweed_probs[a:b, inv.MADD_HOLD]))
                tj_channel_Buckets["MADD_HOLD"].append(md_score)
                if md_score < 0.25 and k not in waqf_stop_madd_tokens:
                    issues.append({"category": "tajweed", "kind": "weak_madd_hold", "channel": "MADD_HOLD", "word": w_obj.text_uthmani, "phoneme": ch, "score": round(md_score, 4), "start_ms": start_ms})

    mean_quality = float(np.mean(tj_channel_Buckets["QUALITY"])) if tj_channel_Buckets["QUALITY"] else float(np.mean(views.tajweed_probs[:, inv.QUALITY]))
    if mean_quality < 0.35:
        issues.append({"category": "tajweed", "kind": "low_audio_quality", "channel": "QUALITY", "score": round(mean_quality, 4)})

    tajweed_summary = {
        name: round(float(np.mean(vals)), 4) if vals else round(float(np.mean(views.tajweed_probs[:, idx])), 4)
        for idx, (name, vals) in enumerate((n, tj_channel_Buckets[n]) for n in inv.TAJWEED_NAMES)
    }

    return {
        "mode": "reference_check",
        "passed": len(issues) == 0,
        "wrong_passage": False,
        "waqf_stop_exempt": waqf_stopped,
        "surah": ref.surah,
        "ayah": ref.ayah,
        "text_uthmani": ref.text_uthmani,
        "duration_sec": duration_sec,
        "cost_per_token": round(cost_per_token, 4),
        "expected_phonemes": ref.sounds,
        "decoded_phonemes": decoded_phonemes,
        "harakat_tokens": harakat_tokens,
        "tajweed_channels": tajweed_summary,
        "issues": issues,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check Quranic Hafs recitation, harakats, and tajweed with ManaarConformerV1.")
    parser.add_argument("--wav", type=Path, required=True, help="Input WAV file (resampled to 16 kHz mono if needed).")
    parser.add_argument("--surah", type=int, default=None, help="Surah number (1..114).")
    parser.add_argument("--ayah", type=int, default=None, help="Ayah number within the surah.")
    parser.add_argument("--text", type=str, default=None, help="Custom Uthmani Arabic text to check against.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to manaar-tajweed-v1-int8.onnx.")
    parser.add_argument("--json", action="store_true", help="Print structured JSON output.")
    args = parser.parse_args(argv)

    result = check_recitation(
        args.wav,
        surah=args.surah,
        ayah=args.ayah,
        text=args.text,
        model_path=args.model,
    )
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif result["mode"] == "free_decode":
        print(f"Duration: {result['duration_sec']}s ({result['frames_20ms']} frames @ 20ms)")
        print(f"Greedy phonemes: {result['decoded_phonemes']}")
        print(f"Tajweed channels: {result['tajweed_channels']}")
    else:
        status = "PASS" if result["passed"] else f"FLAGGED ({len(result['issues'])} issues)"
        print(f"[{status}] {result['surah']}:{result['ayah']} | cost/token={result['cost_per_token']:.4f} | waqf_stop={result['waqf_stop_exempt']}")
        print(f"Text:     {result['text_uthmani']}")
        print(f"Expected: {result['expected_phonemes']}")
        print(f"Decoded:  {result['decoded_phonemes']}")
        for issue in result["issues"]:
            print(f"  - [{issue['category']}] {issue['kind']}: {issue}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
