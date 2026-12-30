from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import datasets as ds
from . import eval_benchmark as eval_bm
from . import export_onnx as exp_onnx
from . import features as feat
from . import inventory as inv
from .losses import ManaarMultiTaskLoss, align_tokens_to_frames
from .model import ManaarConformerConfig, ManaarConformerV1


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ModelEMA:
    def __init__(self, model: ManaarConformerV1, decay: float = 0.996) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: ManaarConformerV1) -> None:
        self.num_updates += 1
        eff_decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        one_minus = 1.0 - eff_decay
        for p_ema, p_src in zip(self.ema.parameters(), model.parameters()):
            p_ema.mul_(eff_decay).add_(p_src.detach(), alpha=one_minus)
        for b_ema, b_src in zip(self.ema.buffers(), model.buffers()):
            b_ema.copy_(b_src)


def apply_spec_augment(
    features: torch.Tensor,
    lengths_10ms: torch.Tensor,
    error_kinds: list[str],
    freq_mask_max: int = 8,
    time_mask_max: int = 10,
    num_time_masks: int = 2,
    prob: float = 0.30,
) -> torch.Tensor:
    # Skip SpecAugment on counterfactual items so a time mask cannot erase the 60-120ms synthetic edit.
    if prob <= 0.0:
        return features
    out = features.clone()
    bsz, _, _ = out.shape
    for b in range(bsz):
        if error_kinds[b] != "clean" or random.random() >= prob:
            continue
        t_len = int(lengths_10ms[b].item())
        if t_len < 32:
            continue
        f_w = random.randint(2, freq_mask_max)
        f_0 = random.randint(0, max(0, feat.BANDS - f_w))
        out[b, :t_len, f_0 : f_0 + f_w] = 0.0

        max_tw = min(time_mask_max, max(2, t_len // 10))
        for _ in range(num_time_masks):
            t_w = random.randint(2, max_tw)
            t_0 = random.randint(0, max(0, t_len - t_w))
            out[b, t_0 : t_0 + t_w, : feat.BANDS] = 0.0
    return out


def summarize_corpus_coverage(
    records: list[ds.UtteranceRecord],
    book: ds.QuranPhoneticsBook,
) -> dict[str, Any]:
    phoneme_counts = {ch: 0 for ch in inv.SOUNDS_ALL}
    harakat_counts = {name: 0 for name in inv.HARAKAT_NAMES}
    tajweed_counts = {name: 0 for name in inv.TAJWEED_NAMES}
    surahs_covered: set[int] = set()
    unique_ayahs: set[tuple[int, int]] = set()

    for rec in records:
        if rec.split != "train":
            continue
        if rec.surah > 0 and rec.ayah > 0:
            surahs_covered.add(rec.surah)
            unique_ayahs.add((rec.surah, rec.ayah))
        phon = rec.override_phonetics
        if phon is None and rec.surah > 0 and rec.ayah > 0:
            try:
                words = book.words_of(rec.surah, rec.ayah)
                if words:
                    phon = book.slice_phonetics(rec.surah, rec.ayah, 0, len(words), True, True)
            except Exception:
                phon = None
        if phon is None:
            continue
        for pid in phon.phoneme_ids:
            ch = inv.id_to_sound(pid)
            if ch in phoneme_counts:
                phoneme_counts[ch] += 1
        for h_id in phon.harakat_targets:
            if 0 <= h_id < len(inv.HARAKAT_NAMES):
                harakat_counts[inv.HARAKAT_NAMES[h_id]] += 1
        for ch_idx, name in enumerate(inv.TAJWEED_NAMES):
            tajweed_counts[name] += int(np.sum(phon.tajweed_targets[:, ch_idx] > 0.5))

    speech_chars = [ch for ch in inv.SOUNDS_ALL if ch != inv.NOISE_CHAR]
    covered_speech = sum(1 for ch in speech_chars if phoneme_counts[ch] > 0)

    return {
        "train_utterances": sum(1 for r in records if r.split == "train"),
        "val_utterances": sum(1 for r in records if r.split == "val"),
        "eval_utterances": sum(1 for r in records if r.split == "eval"),
        "unique_train_surahs": len(surahs_covered),
        "unique_train_ayahs": len(unique_ayahs),
        "speech_phonemes_covered": f"{covered_speech}/{len(speech_chars)}",
        "online_noise_token": inv.NOISE_CHAR,
        "phoneme_counts": phoneme_counts,
        "harakat_counts": harakat_counts,
        "tajweed_positive_token_counts": tajweed_counts,
    }


def assemble_training_corpus(
    book: ds.QuranPhoneticsBook,
    cache_dir: Path,
    repo_root: Path | None = None,
    train_ayahs_per_reciter: int = 620,
    eval_ayahs_per_reciter: int = 210,
    muaalem_rows_per_shard: int = 1300,
    muaalem_shards: int = 9,
    download_workers: int = 20,
) -> tuple[list[ds.UtteranceRecord], dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()
    print(
        f"[corpus] Fetching EveryAyah multi-reciter 16kHz corpus "
        f"(train={train_ayahs_per_reciter}/reciter, val/eval={eval_ayahs_per_reciter}/reciter)..."
    )
    records = ds.fetch_everyayah_corpus(
        book=book,
        cache_root=cache_dir,
        repo_root=repo_root,
        max_ayahs_train_reciter=train_ayahs_per_reciter,
        max_ayahs_eval_reciter=eval_ayahs_per_reciter,
        num_workers=download_workers,
    )
    print(f"[corpus] EveryAyah ready: {len(records)} cached clips in {time.perf_counter() - t0:.1f}s.")

    if muaalem_rows_per_shard > 0 and muaalem_shards > 0:
        t1 = time.perf_counter()
        print(f"[corpus] Fetching HuggingFace obadx/muaalem-annotated-v3 ({muaalem_shards} shards)...")
        muaalem_recs = ds.fetch_hf_muaalem_shards(
            book=book,
            cache_root=cache_dir,
            max_rows_per_shard=muaalem_rows_per_shard,
            max_shards=muaalem_shards,
        )
        records.extend(muaalem_recs)
        print(f"[corpus] Added {len(muaalem_recs)} muaalem_v3 breath clips in {time.perf_counter() - t1:.1f}s.")

    tlog_recs = ds.fetch_hf_tlog_shards(book=book, cache_root=cache_dir, max_rows=800)
    if tlog_recs:
        records.extend(tlog_recs)
        print(f"[corpus] Added {len(tlog_recs)} authorized tlog learner clips.")

    leak_report = ds.verify_zero_speaker_leakage(records)
    coverage = summarize_corpus_coverage(records, book)
    print(
        f"[corpus] Verified zero speaker leakage: counts={leak_report['counts']}, "
        f"surahs={coverage['unique_train_surahs']}, ayahs={coverage['unique_train_ayahs']}, "
        f"phonemes={coverage['speech_phonemes_covered']}"
    )
    return records, leak_report, coverage


def build_optimizer(model: nn.Module, lr: float, weight_decay: float, use_cuda: bool) -> torch.optim.AdamW:
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name or name.endswith(".bias") or "pos_bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    kwargs: dict[str, Any] = {
        "lr": lr,
        "betas": (0.9, 0.98),
        "eps": 1e-8,
    }
    if use_cuda:
        kwargs["fused"] = True

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        **kwargs,
    )


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(max(1, step + 1)) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_validation(
    model: ManaarConformerV1,
    val_records: list[ds.UtteranceRecord],
    book: ds.QuranPhoneticsBook,
    device: torch.device,
    max_val_clips: int = 120,
) -> dict[str, float]:
    model.eval()
    predict_fn = eval_bm.build_predictor_from_torch(model, device)
    rng = np.random.default_rng(2026)

    total_edit = 0
    total_tok = 0
    hk_correct = 0
    hk_total = 0
    short_correct = 0
    short_total = 0
    tj_hits = 0
    tj_count = 0
    tj_true_by_ch: list[list[int]] = [[] for _ in range(5)]
    tj_score_by_ch: list[list[float]] = [[] for _ in range(5)]
    evaluated = 0

    if len(val_records) > max_val_clips:
        val_subset = [val_records[int(i)] for i in rng.permutation(len(val_records))[:max_val_clips]]
    else:
        val_subset = list(val_records)

    for rec in val_subset:
        full_audio = rec.audio_array if rec.audio_array is not None else ds.load_cached_pcm(rec.audio_path)  # type: ignore[arg-type]
        crop = ds._select_breath_crop(rec, full_audio, book, rng, is_train=False)
        if crop is None:
            continue
        c0, c1, phon = crop
        if len(phon.phoneme_ids) < 3:
            continue
        prefix = full_audio[max(0, c0 - ds.CMVN_CONTEXT_SAMPLES) : c0]
        crop_wav = full_audio[c0:c1]
        combined = np.concatenate([prefix, crop_wav]) if prefix.size > 0 else crop_wav
        rows = feat.extract_features(combined)[prefix.size // feat.STEP :]
        if rows.shape[0] < 24:
            continue

        views = predict_fn(rows)
        hyp = eval_bm.ctc_greedy_decode(views)
        total_edit += eval_bm.levenshtein_distance(phon.phoneme_ids, hyp)
        total_tok += len(phon.phoneme_ids)
        evaluated += 1

        span_starts, span_ends = eval_bm.heard_token_spans(views, phon.phoneme_ids, phon.tajweed_targets)
        for k, true_h in enumerate(phon.harakat_targets):
            a = span_starts[k]
            b = span_ends[k]
            b_core = max(a + 1, min(views.frames, min(b, a + eval_bm.CORE_FRAMES)))
            ch = inv.id_to_sound(phon.phoneme_ids[k])

            is_true_sukun = (true_h == inv.SUKUN) and (not inv.is_vowel(ch)) and (ch != inv.NOISE_CHAR)
            is_true_vowel = (true_h > inv.SUKUN) and inv.is_vowel(ch)
            if is_true_sukun or is_true_vowel:
                pred_h = int(np.argmax(np.mean(views.harakat_log_probs[a:b_core, 1:], axis=0))) + 1
                hk_total += 1
                if pred_h == true_h:
                    hk_correct += 1
                if true_h in (inv.FATHA, inv.KASRA, inv.DAMMA):
                    short_total += 1
                    if pred_h == true_h:
                        short_correct += 1

            if k < phon.tajweed_targets.shape[0] and ch and ch != inv.NOISE_CHAR:
                t_row = phon.tajweed_targets[k]
                t_tgt = t_row[:5] > 0.5
                t_pred = np.mean(views.tajweed_probs[a:b_core, :5], axis=0) > 0.5
                tj_hits += int(np.sum(t_tgt == t_pred))
                tj_count += 5
                if not inv.is_vowel(ch):
                    tj_true_by_ch[inv.SHADDAH].append(1 if t_row[inv.SHADDAH] > 0.5 else 0)
                    tj_score_by_ch[inv.SHADDAH].append(eval_bm._peak_channel(views, a, b_core, inv.SHADDAH))
                    tj_true_by_ch[inv.GHUNNAH].append(1 if t_row[inv.GHUNNAH] > 0.5 else 0)
                    tj_score_by_ch[inv.GHUNNAH].append(eval_bm._mean_channel(views, a, b_core, inv.GHUNNAH))
                    tj_true_by_ch[inv.TAFKHEEM].append(1 if t_row[inv.TAFKHEEM] > 0.5 else 0)
                    tj_score_by_ch[inv.TAFKHEEM].append(eval_bm._mean_channel(views, a, b_core, inv.TAFKHEEM))
                    tj_true_by_ch[inv.QALQALAH].append(1 if t_row[inv.QALQALAH] > 0.5 else 0)
                    tj_score_by_ch[inv.QALQALAH].append(eval_bm._peak_channel(views, a, b_core, inv.QALQALAH))
                else:
                    tj_true_by_ch[inv.MADD_HOLD].append(1 if t_row[inv.MADD_HOLD] > 0.5 else 0)
                    tj_score_by_ch[inv.MADD_HOLD].append(eval_bm._mean_channel(views, a, b_core, inv.MADD_HOLD))

    per = float(total_edit) / float(max(1, total_tok))
    hk_acc = float(hk_correct) / float(max(1, hk_total))
    short_acc = float(short_correct) / float(max(1, short_total))
    tj_acc = float(tj_hits) / float(max(1, tj_count))
    ch_aucs: list[float] = []
    for ch_i in range(5):
        yb = np.asarray(tj_true_by_ch[ch_i], dtype=np.int32)
        sb = np.asarray(tj_score_by_ch[ch_i], dtype=np.float64)
        if yb.size >= 6 and 0 < int(yb.sum()) < yb.size:
            ch_aucs.append(float(roc_auc_score(yb, sb)))
    tj_auc = float(np.mean(ch_aucs)) if ch_aucs else 0.5
    composite = per - 0.35 * hk_acc - 0.20 * tj_auc

    return {
        "val_utterances": float(evaluated),
        "val_per": round(per, 4),
        "val_harakat_acc": round(hk_acc, 4),
        "val_short_aiu_acc": round(short_acc, 4),
        "val_tajweed_acc": round(tj_acc, 4),
        "val_tajweed_auc": round(tj_auc, 4),
        "val_composite": round(composite, 4),
    }


def parse_args() -> argparse.Namespace:
    repo_default = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train ManaarConformerV1 and export INT8 ONNX + benchmark report.")
    parser.add_argument("--repo-root", type=Path, default=repo_default)
    parser.add_argument("--cache-dir", type=Path, default=Path("./cache"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("./checkpoints"))
    parser.add_argument("--onnx-out", type=Path, default=Path("./models/manaar-tajweed-v1-int8.onnx"))
    parser.add_argument("--report-out", type=Path, default=Path("./benchmarks/manaar-tajweed-v1-report.json"))

    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--warmup-clean-epochs", type=int, default=6)
    parser.add_argument("--samples-per-epoch", type=int, default=5600)
    parser.add_argument("--batch-size", type=int, default=28)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--lr", type=float, default=5.0e-4)
    parser.add_argument("--min-lr", type=float, default=1.5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.015)
    parser.add_argument("--grad-clip", type=float, default=2.5)
    parser.add_argument("--ema-decay", type=float, default=0.996)
    parser.add_argument("--counterfactual-prob", type=float, default=0.20)
    parser.add_argument("--spec-aug-prob", type=float, default=0.30)

    parser.add_argument("--train-ayahs-per-reciter", type=int, default=620)
    parser.add_argument("--eval-ayahs-per-reciter", type=int, default=210)
    parser.add_argument("--muaalem-rows-per-shard", type=int, default=1300)
    parser.add_argument("--muaalem-shards", type=int, default=9)
    parser.add_argument("--download-workers", type=int, default=20)
    parser.add_argument("--max-eval-utterances", type=int, default=200)
    parser.add_argument("--max-qdat-clips", type=int, default=600)

    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint-dir/last.pt if available.")
    parser.add_argument("--export-only", action="store_true", help="Skip training and export/benchmark checkpoint-dir/best.pt.")
    parser.add_argument("--no-export", action="store_true", help="Skip post-training ONNX export and benchmark.")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        use_bf16 = torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
        print(f"[device] CUDA GPU: {gpu_name} ({vram_gb:.1f} GB VRAM), AMP dtype={amp_dtype}")
    else:
        amp_dtype = torch.float32
        use_bf16 = False
        gpu_name = "CPU"
        print("[device] WARNING: CUDA not detected; running on CPU.")

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    book = ds.QuranPhoneticsBook(args.repo_root)
    records, leak_report, coverage = assemble_training_corpus(
        book=book,
        cache_dir=args.cache_dir,
        repo_root=args.repo_root,
        train_ayahs_per_reciter=args.train_ayahs_per_reciter,
        eval_ayahs_per_reciter=args.eval_ayahs_per_reciter,
        muaalem_rows_per_shard=args.muaalem_rows_per_shard,
        muaalem_shards=args.muaalem_shards,
        download_workers=args.download_workers,
    )

    val_records = [r for r in records if r.split == "val"]
    eval_records = [r for r in records if r.split == "eval"]

    cfg = ManaarConformerConfig()
    model = ManaarConformerV1(cfg).to(device)
    ema = ModelEMA(model, decay=args.ema_decay)
    param_info = model.parameter_summary()
    print(f"[model] ManaarConformerV1 initialized: {param_info}")

    best_ckpt_path = args.checkpoint_dir / "best.pt"
    last_ckpt_path = args.checkpoint_dir / "last.pt"

    history: list[dict[str, Any]] = []
    start_epoch = 1
    global_step = 0
    best_composite = float("inf")
    best_val_metrics: dict[str, Any] = {}

    if not args.export_only:
        train_loader, _, _, _ = ds.create_dataloaders(
            records=records,
            book=book,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            samples_per_epoch=args.samples_per_epoch,
            seed=args.seed,
        )
        train_ds: ds.ManaarRecitationDataset = train_loader.dataset  # type: ignore[assignment]

        steps_per_epoch = max(1, len(train_loader) // max(1, args.grad_accum))
        total_steps = steps_per_epoch * args.epochs
        warmup_steps = min(450, max(100, int(0.08 * total_steps)))

        optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay, use_cuda=use_cuda)
        scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and not use_bf16))
        criterion = ManaarMultiTaskLoss().to(device)

        if args.resume and last_ckpt_path.exists():
            ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            ema.ema.load_state_dict(ckpt["ema_state_dict"])
            ema.num_updates = int(ckpt.get("ema_updates", 0))
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_epoch = int(ckpt["epoch"]) + 1
            global_step = int(ckpt["global_step"])
            best_composite = float(ckpt.get("best_composite", float("inf")))
            best_val_metrics = dict(ckpt.get("best_val_metrics", {}))
            history = list(ckpt.get("history", []))
            print(f"[resume] Resumed from epoch {start_epoch - 1} (global_step={global_step}, best_composite={best_composite:.4f})")

        train_t0 = time.perf_counter()
        for epoch in range(start_epoch, args.epochs + 1):
            ep_t0 = time.perf_counter()
            model.train()
            train_ds.set_epoch(epoch)

            prev_ctc = history[-1]["train_ctc"] if history else 5.0
            if epoch <= max(3, args.warmup_clean_epochs - 2):
                cf_prob = 0.0
                noise_prob = 0.03
                mob_prob = 0.35
                cur_spec_prob = 0.15 if epoch > 2 else 0.0
            elif epoch <= args.warmup_clean_epochs:
                cf_prob = min(0.10, args.counterfactual_prob * 0.5)
                noise_prob = 0.05
                mob_prob = 0.50
                cur_spec_prob = args.spec_aug_prob * 0.75
            else:
                cf_prob = args.counterfactual_prob
                noise_prob = 0.07
                mob_prob = 0.60
                cur_spec_prob = args.spec_aug_prob

            if prev_ctc > 2.4 and epoch <= args.warmup_clean_epochs:
                frame_loss_scale = 0.25
            elif prev_ctc > 1.5 and epoch <= args.warmup_clean_epochs + 2:
                frame_loss_scale = 0.60
            else:
                frame_loss_scale = 1.0

            train_ds.set_augmentation_schedule(
                counterfactual_prob=cf_prob,
                noise_crop_prob=noise_prob,
                mobile_aug_prob=mob_prob,
            )

            optimizer.zero_grad(set_to_none=True)
            running = {
                "loss": 0.0,
                "ctc": 0.0,
                "hk_ce": 0.0,
                "hk_m": 0.0,
                "tj": 0.0,
                "cf": 0.0,
            }
            n_batches = 0

            for step_idx, batch in enumerate(train_loader, start=1):
                feats = batch["features"].to(device, non_blocking=True)
                lens_10 = batch["lengths_10ms"].to(device, non_blocking=True)
                ph_tgt_cpu = batch["phoneme_targets"]
                tgt_lens_cpu = batch["target_lengths"]
                tok_hk_cpu = batch["token_harakat"]
                tok_tj_cpu = batch["token_tajweed"]
                clean_hk_cpu = batch["clean_token_harakat"]
                clean_tj_cpu = batch["clean_token_tajweed"]
                vm20_cpu = batch["voice_mask_20ms"]
                vm20_gpu = vm20_cpu.to(device, non_blocking=True)
                ph_tgt = ph_tgt_cpu.to(device, non_blocking=True)
                tgt_lens = tgt_lens_cpu.to(device, non_blocking=True)
                ctc_mask = batch["ctc_mask"].to(device, non_blocking=True)

                feats = apply_spec_augment(feats, lens_10, batch["error_kinds"], prob=cur_spec_prob)

                cur_lr = cosine_warmup_lr(global_step, total_steps, warmup_steps, args.lr, args.min_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                with torch.amp.autocast(device_type="cuda" if use_cuda else "cpu", dtype=amp_dtype, enabled=use_cuda):
                    outputs = model.forward_train(feats, lens_10)

                # Copy logits to CPU in one hop before Viterbi backtrack to avoid per-token GPU sync stalls.
                with torch.no_grad():
                    ph_logits_cpu = outputs["phonemes"].detach().float().cpu()
                    l20_cpu = outputs["lengths_20ms"].detach().cpu()
                    fh_cpu, ftj_cpu, tok_of_frame = align_tokens_to_frames(
                        ph_logits_cpu,
                        l20_cpu,
                        ph_tgt_cpu,
                        tgt_lens_cpu,
                        tok_hk_cpu,
                        tok_tj_cpu,
                        voice_mask_20ms=vm20_cpu,
                    )
                    safe_tok = tok_of_frame.clamp(min=0)
                    valid_tok = tok_of_frame >= 0
                    cfh_cpu = torch.where(valid_tok, clean_hk_cpu.gather(1, safe_tok), fh_cpu)
                    safe_tok_tj = safe_tok.unsqueeze(-1).expand(-1, -1, inv.TAJWEED_CHANNELS)
                    cftj_cpu = torch.where(
                        valid_tok.unsqueeze(-1),
                        clean_tj_cpu.gather(1, safe_tok_tj),
                        ftj_cpu,
                    )
                    frame_hk = fh_cpu.to(device, non_blocking=True)
                    frame_tj = ftj_cpu.to(device, non_blocking=True)
                    clean_frame_hk = cfh_cpu.to(device, non_blocking=True)
                    clean_frame_tj = cftj_cpu.to(device, non_blocking=True)

                with torch.amp.autocast(device_type="cuda" if use_cuda else "cpu", dtype=amp_dtype, enabled=use_cuda):
                    loss_out = criterion(
                        outputs=outputs,
                        phoneme_targets=ph_tgt,
                        target_lengths=tgt_lens,
                        frame_harakat=frame_hk,
                        frame_tajweed=frame_tj,
                        clean_frame_harakat=clean_frame_hk,
                        clean_frame_tajweed=clean_frame_tj,
                        ctc_mask=ctc_mask,
                    )
                    # Supervise true pre-noise silent edge frames toward CTC blank/noise so spikes stay inside speech.
                    ph_lp = F.log_softmax(outputs["phonemes"].float(), dim=-1)
                    t20_idx = torch.arange(ph_lp.size(1), device=device).unsqueeze(0)
                    sil_edge = (t20_idx < outputs["lengths_20ms"].unsqueeze(1)) & (vm20_gpu < 0.5) & ctc_mask.unsqueeze(1)
                    if bool(sil_edge.any().item()):
                        bn_lp = torch.logaddexp(ph_lp[:, :, 0], ph_lp[:, :, inv.NOISE_ID])
                        sil_blank_loss = (-bn_lp[sil_edge]).mean()
                    else:
                        sil_blank_loss = ph_lp.sum() * 0.0

                    if frame_loss_scale < 1.0:
                        ctc_part = loss_out.ctc_loss + criterion.aux_ctc_weight * loss_out.aux_ctc_loss + 0.25 * sil_blank_loss
                        frame_part = loss_out.loss - (loss_out.ctc_loss + criterion.aux_ctc_weight * loss_out.aux_ctc_loss)
                        eff_loss = ctc_part + frame_loss_scale * frame_part
                    else:
                        eff_loss = loss_out.loss + 0.25 * sil_blank_loss
                    scaled_loss = eff_loss / float(max(1, args.grad_accum))

                if not torch.isfinite(scaled_loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue

                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                    if scaler.is_enabled():
                        scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    if scaler.is_enabled():
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    ema.update(model)
                    global_step += 1

                running["loss"] += float(loss_out.loss.detach().item())
                running["ctc"] += float(loss_out.ctc_loss.detach().item())
                running["hk_ce"] += float(loss_out.harakat_ce_loss.detach().item())
                running["hk_m"] += float(loss_out.harakat_margin_loss.detach().item())
                running["tj"] += float(loss_out.tajweed_loss.detach().item())
                running["cf"] += float(loss_out.counterfactual_loss.detach().item())
                n_batches += 1

            denom = float(max(1, n_batches))
            eval_target = ema.ema if ema.num_updates >= 40 else model
            val_metrics = evaluate_validation(eval_target, val_records, book, device)
            ep_sec = time.perf_counter() - ep_t0

            ep_row = {
                "epoch": epoch,
                "global_step": global_step,
                "lr": round(cur_lr, 6),
                "cf_prob": cf_prob,
                "train_loss": round(running["loss"] / denom, 4),
                "train_ctc": round(running["ctc"] / denom, 4),
                "train_harakat_ce": round(running["hk_ce"] / denom, 4),
                "train_harakat_margin": round(running["hk_m"] / denom, 4),
                "train_tajweed": round(running["tj"] / denom, 4),
                "train_counterfactual": round(running["cf"] / denom, 4),
                **val_metrics,
                "epoch_seconds": round(ep_sec, 1),
            }
            history.append(ep_row)

            is_best = val_metrics["val_composite"] < best_composite
            if is_best:
                best_composite = val_metrics["val_composite"]
                best_val_metrics = dict(ep_row)

            ckpt_payload = {
                "author": "Mohamed Hany Afifi",
                "config": asdict(cfg),
                "epoch": epoch,
                "global_step": global_step,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema.ema.state_dict(),
                "ema_updates": ema.num_updates,
                "optimizer_state_dict": optimizer.state_dict(),
                "best_composite": best_composite,
                "best_val_metrics": best_val_metrics,
                "history": history,
            }
            torch.save(ckpt_payload, last_ckpt_path)
            if is_best:
                torch.save(ckpt_payload, best_ckpt_path)

            mark = " *BEST*" if is_best else ""
            print(
                f"[epoch {epoch:02d}/{args.epochs:02d}] "
                f"loss={ep_row['train_loss']:.3f} (ctc={ep_row['train_ctc']:.3f} hk={ep_row['train_harakat_ce']:.3f} "
                f"tj={ep_row['train_tajweed']:.3f} cf={ep_row['train_counterfactual']:.3f}) | "
                f"val_per={val_metrics['val_per']:.4f} hk_acc={val_metrics['val_harakat_acc']:.4f} "
                f"aiu_acc={val_metrics['val_short_aiu_acc']:.4f} tj_auc={val_metrics['val_tajweed_auc']:.4f} "
                f"({ep_sec:.1f}s){mark}",
                flush=True,
            )

        total_train_min = (time.perf_counter() - train_t0) / 60.0
        print(f"[train] Finished {args.epochs} epochs in {total_train_min:.2f} min. Best validation: {best_val_metrics}")

    if args.no_export:
        return

    if not best_ckpt_path.exists():
        raise FileNotFoundError(f"Best checkpoint not found at {best_ckpt_path}")

    print(f"[export] Loading best EMA checkpoint from {best_ckpt_path}...")
    best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    export_model = ManaarConformerV1(cfg)
    export_state = best_ckpt.get("ema_state_dict") or best_ckpt["model_state_dict"]
    export_model.load_state_dict(export_state, strict=True)

    best_info = best_ckpt.get("best_val_metrics", {})
    extra_meta = {
        "variant": "trained",
        "best_epoch": str(best_info.get("epoch", best_ckpt.get("epoch", ""))),
        "val_per": str(best_info.get("val_per", "")),
        "val_harakat_acc": str(best_info.get("val_harakat_acc", "")),
        "gpu": gpu_name,
    }

    export_report = exp_onnx.export_and_quantize(
        model=export_model,
        int8_out_path=args.onnx_out,
        extra_metadata=extra_meta,
        verify=True,
    )
    print(
        f"[export] Exported INT8 ONNX: {args.onnx_out} "
        f"({export_report['bytes']} bytes / {export_report['megabytes']} MB, "
        f"sha256={export_report['sha256']}, 2-thread 1s latency={export_report['latency_1s_ms_2threads']} ms)"
    )

    training_summary = {
        "gpu": gpu_name,
        "amp_dtype": str(amp_dtype).replace("torch.", ""),
        "epochs_completed": int(best_ckpt.get("epoch", len(history))),
        "best_epoch": best_info.get("epoch"),
        "best_validation": best_info,
        "parameters": param_info,
        "speaker_splits": leak_report,
        "corpus_coverage": {
            k: v for k, v in coverage.items() if k != "phoneme_counts"
        },
        "phoneme_counts": coverage["phoneme_counts"],
        "epoch_history": best_ckpt.get("history", history),
    }

    print("[benchmark] Running held-out reciter + 11-suite Harakat/Tajweed + real learner QDAT benchmark...")
    full_report = eval_bm.run_full_benchmark(
        onnx_path=args.onnx_out,
        report_out_path=args.report_out,
        cache_root=args.cache_dir,
        repo_root=args.repo_root,
        eval_records=eval_records,
        max_eval_utterances=args.max_eval_utterances,
        max_qdat_clips=args.max_qdat_clips,
        training_summary=training_summary,
        onnx_export_report=export_report,
    )
    print(f"[benchmark] Saved full report to {args.report_out}")
    print(json.dumps({
        "onnx_artifact": full_report["onnx_artifact"],
        "int8_parity_summary": {
            k: v for k, v in (full_report.get("int8_parity") or {}).items() if k != "per_length_rows"
        },
        "heldout_per": full_report["heldout_reciter_benchmark"]["per"],
        "harakat_7class_accuracy": full_report["heldout_reciter_benchmark"]["harakat_7class_accuracy"],
        "short_harakat_aiu_accuracy": full_report["heldout_reciter_benchmark"]["short_harakat_aiu_accuracy"],
        "word_final_irab_accuracy": full_report["heldout_reciter_benchmark"]["word_final_irab_accuracy"],
        "sukun_accuracy": full_report["heldout_reciter_benchmark"]["sukun_accuracy"],
        "madd_long_vowel_accuracy": full_report["heldout_reciter_benchmark"]["madd_long_vowel_accuracy"],
        "harakat_per_class_roc_auc": full_report["heldout_reciter_benchmark"]["harakat_per_class_roc_auc"],
        "tajweed_per_channel_roc_auc": full_report["heldout_reciter_benchmark"]["tajweed_per_channel_roc_auc"],
        "wrong_word_detection": full_report["heldout_reciter_benchmark"]["wrong_word_detection"],
        "qdat_real_learner_benchmark": full_report["qdat_real_learner_benchmark"],
        "calibrated_thresholds": full_report["calibrated_thresholds"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
