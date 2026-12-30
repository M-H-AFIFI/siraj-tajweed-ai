from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import HARAKAT_CLASSES, NUM_PHONEMES, SOUNDS_ALL, TAJWEED_CHANNELS

VOWEL_IDS = frozenset(SOUNDS_ALL.index(c) + 1 for c in ("a", "i", "u", "ā", "ī", "ū") if c in SOUNDS_ALL)
LONG_VOWEL_IDS = frozenset(SOUNDS_ALL.index(c) + 1 for c in ("ā", "ī", "ū") if c in SOUNDS_ALL)
NOISE_ID = SOUNDS_ALL.index("§") + 1 if "§" in SOUNDS_ALL else -1
HARAKAT_IGNORE_INDEX = -100


@dataclass
class LossOutput:
    loss: torch.Tensor
    ctc_loss: torch.Tensor
    aux_ctc_loss: torch.Tensor
    harakat_ce_loss: torch.Tensor
    harakat_margin_loss: torch.Tensor
    tajweed_loss: torch.Tensor
    counterfactual_loss: torch.Tensor
    frame_harakat: torch.Tensor
    frame_tajweed: torch.Tensor

    def as_dict(self) -> Dict[str, torch.Tensor]:
        return {
            "loss": self.loss,
            "ctc_loss": self.ctc_loss,
            "aux_ctc_loss": self.aux_ctc_loss,
            "harakat_ce_loss": self.harakat_ce_loss,
            "harakat_margin_loss": self.harakat_margin_loss,
            "tajweed_loss": self.tajweed_loss,
            "counterfactual_loss": self.counterfactual_loss,
        }


def _token_duration_weights(
    phoneme_seq: torch.Tensor,
    token_tajweed: Optional[torch.Tensor],
    n_tok: int,
) -> torch.Tensor:
    weights = torch.ones((n_tok,), dtype=torch.float32, device=phoneme_seq.device)
    pids = phoneme_seq[:n_tok].tolist()
    tj_list = token_tajweed[:n_tok].tolist() if token_tajweed is not None else None
    for k, pid in enumerate(pids):
        if pid in LONG_VOWEL_IDS:
            w = 2.35
        elif pid in VOWEL_IDS:
            w = 1.10
        else:
            w = 1.00
        if tj_list is not None:
            row = tj_list[k]
            if row[4] > 0.5:  # MADD_HOLD
                w = max(w, 2.40)
            if row[0] > 0.5 or row[1] > 0.5:  # SHADDAH or GHUNNAH
                w = max(w, 1.65)
        weights[k] = w
    return weights


def _proportional_token_spans(
    phoneme_seq: torch.Tensor,
    token_tajweed: Optional[torch.Tensor],
    t_valid: int,
    n_tok: int,
    speech_start: Optional[int] = None,
    speech_end: Optional[int] = None,
) -> Tuple[list[int], list[int]]:
    if n_tok <= 0 or t_valid <= 0:
        return [], []
    if speech_start is not None and speech_end is not None and speech_end > speech_start + 2:
        lead = max(0, min(t_valid - 1, int(speech_start)))
        end_bound = max(lead + 1, min(t_valid, int(speech_end)))
        active_len = max(1, end_bound - lead)
    elif t_valid >= n_tok + 16:
        lead = min(4, t_valid // 20)
        tail = min(5, t_valid // 16)
        active_len = max(1, t_valid - lead - tail)
    else:
        lead = 0
        active_len = max(1, t_valid)

    weights = _token_duration_weights(phoneme_seq, token_tajweed, n_tok)
    cum = torch.cumsum(weights, dim=0)
    total = float(cum[-1].item())

    bounds = [lead] * (n_tok + 1)
    bounds[0] = lead
    bounds[n_tok] = lead + active_len
    for k in range(1, n_tok):
        frac = float(cum[k - 1].item()) / max(total, 1e-6)
        bounds[k] = lead + int(round(frac * active_len))

    starts = [0] * n_tok
    ends = [0] * n_tok
    for k in range(n_tok):
        st = max(0, min(t_valid - 1, bounds[k]))
        en = max(st + 1, min(t_valid, bounds[k + 1]))
        starts[k] = st
        ends[k] = en
    return starts, ends


def spans_from_ctc_spikes(
    first_t: list[int],
    last_t: list[int],
    t_valid: int,
    is_held_token: list[bool],
    blank_or_noise_mask: Optional[list[bool]] = None,
) -> Tuple[list[int], list[int]]:
    # In CTC, token k spikes near its onset while sustained vowels (madd) and geminates (shaddah/ghunnah)
    # emit blank frames during their hold up until token k+1's closure (~1-3 frames before first_t[k+1]).
    # Placing boundary(k, k+1) just before first_t[k+1] preserves interior hold frames without smearing short tokens.
    n_tok = len(first_t)
    if n_tok == 0 or t_valid <= 0:
        return [], []

    boundaries = [0] * (n_tok + 1)
    boundaries[0] = max(0, first_t[0] - 2)

    for k in range(1, n_tok):
        gap = first_t[k] - last_t[k - 1]
        if gap <= 1:
            b_k = first_t[k]
        elif is_held_token[k - 1]:
            pre_onset = min(3, max(1, gap // 4))
            b_k = first_t[k] - pre_onset
        else:
            pre_onset = min(4, max(1, (gap + 1) // 2))
            b_k = first_t[k] - pre_onset
        boundaries[k] = max(boundaries[k - 1], min(t_valid - 1, b_k))

    max_post = 16 if is_held_token[-1] else 6
    tail_end = min(t_valid, last_t[-1] + max_post)
    if blank_or_noise_mask is not None and (tail_end - last_t[-1]) > 3:
        min_keep = min(t_valid, last_t[-1] + 3)
        while tail_end > min_keep and blank_or_noise_mask[tail_end - 1]:
            tail_end -= 1
    boundaries[n_tok] = max(boundaries[n_tok - 1] + 1, min(t_valid, tail_end))

    starts = [0] * n_tok
    ends = [0] * n_tok
    for k in range(n_tok):
        st = max(0, min(t_valid - 1, boundaries[k]))
        en = max(st + 1, min(t_valid, boundaries[k + 1]))
        starts[k] = st
        ends[k] = en
    return starts, ends


@torch.no_grad()
def align_tokens_to_frames(
    phoneme_logits: torch.Tensor,
    lengths_20ms: torch.Tensor,
    phoneme_targets: torch.Tensor,
    target_lengths: torch.Tensor,
    token_harakat: torch.Tensor,
    token_tajweed: torch.Tensor,
    silence_prob_threshold: float = 0.92,
    min_viterbi_avg_logprob: float = -3.2,
    locality_prior_weight: float = 1.25,
    voice_mask_20ms: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, t_max, _ = phoneme_logits.shape
    device = phoneme_logits.device
    log_probs = F.log_softmax(phoneme_logits.detach().float(), dim=-1)
    probs = log_probs.exp()
    blank_or_noise = probs[:, :, 0] + (probs[:, :, NOISE_ID] if NOISE_ID > 0 else 0.0)

    frame_harakat = torch.zeros((bsz, t_max), dtype=torch.long, device=device)
    frame_tajweed = torch.zeros((bsz, t_max, TAJWEED_CHANNELS), dtype=torch.float32, device=device)
    token_of_frame = torch.full((bsz, t_max), -1, dtype=torch.long, device=device)

    l_max = int(target_lengths.max().item()) if target_lengths.numel() > 0 else 0
    if l_max <= 0 or t_max <= 0:
        return frame_harakat, frame_tajweed, token_of_frame

    s_max = 2 * l_max + 1
    state_idx = torch.arange(s_max, device=device)
    is_odd = (state_idx % 2) == 1
    tok_pos = torch.clamp(state_idx // 2, max=l_max - 1)

    safe_targets = phoneme_targets[:, :l_max].clamp(min=0, max=NUM_PHONEMES - 1)
    state_tokens = torch.where(
        is_odd.unsqueeze(0),
        safe_targets[:, tok_pos],
        torch.zeros((bsz, s_max), dtype=torch.long, device=device),
    )

    prev_tok_pos = torch.clamp(tok_pos - 1, min=0)
    diff_prev = safe_targets[:, tok_pos] != safe_targets[:, prev_tok_pos]
    can_skip2 = is_odd.unsqueeze(0) & (state_idx >= 3).unsqueeze(0) & diff_prev

    row_s_denom = (2 * target_lengths.clamp(min=1) + 1).to(torch.float32).unsqueeze(1)
    u_state = ((state_idx.to(torch.float32) + 0.5).unsqueeze(0) / row_s_denom).clamp(0.0, 1.0)
    row_t_denom = lengths_20ms.clamp(min=1).to(torch.float32).unsqueeze(1)

    neg_inf = -1.0e9
    alpha = torch.full((bsz, s_max), neg_inf, dtype=torch.float32, device=device)
    u_t0 = 0.5 / row_t_denom
    prior_t0 = -locality_prior_weight * ((u_t0 - u_state) ** 2)
    alpha[:, 0] = log_probs[:, 0, 0] + prior_t0[:, 0]
    if s_max > 1:
        first_tok = safe_targets[:, 0]
        alpha[:, 1] = log_probs[torch.arange(bsz, device=device), 0, first_tok] + prior_t0[:, 1]

    backptr = torch.zeros((bsz, t_max, s_max), dtype=torch.uint8, device=device)
    batch_rows = torch.arange(bsz, device=device).unsqueeze(1)

    for t in range(1, t_max):
        stay = alpha
        step1 = F.pad(alpha[:, :-1], (1, 0), value=neg_inf)
        step2_raw = F.pad(alpha[:, :-2], (2, 0), value=neg_inf)
        step2 = torch.where(can_skip2, step2_raw, torch.full_like(step2_raw, neg_inf))

        stacked = torch.stack([stay, step1, step2], dim=-1)
        best_prev, step_choice = stacked.max(dim=-1)
        backptr[:, t, :] = step_choice.to(torch.uint8)

        u_t = ((float(t) + 0.5) / row_t_denom).clamp(0.0, 1.0)
        loc_prior = -locality_prior_weight * ((u_t - u_state) ** 2)
        emit = log_probs[batch_rows, t, state_tokens] + loc_prior
        alpha = torch.where(t < lengths_20ms.unsqueeze(1), best_prev + emit, alpha)

    backptr_cpu = backptr.cpu().numpy()
    alpha_cpu = alpha.cpu().numpy()
    t_lens_cpu = lengths_20ms.cpu().tolist()
    l_lens_cpu = target_lengths.cpu().tolist()
    sil_cpu = (blank_or_noise > silence_prob_threshold).cpu().tolist()
    targets_cpu = safe_targets.cpu().tolist()
    hk_cpu = token_harakat.cpu().tolist()
    tj_cpu = token_tajweed.cpu()
    vm_cpu = (voice_mask_20ms > 0.5).cpu().tolist() if voice_mask_20ms is not None else None

    for b in range(bsz):
        t_valid = min(int(t_lens_cpu[b]), t_max)
        n_tok = min(int(l_lens_cpu[b]), l_max)
        if t_valid <= 0 or n_tok <= 0:
            continue

        pids_b = targets_cpu[b][:n_tok]
        if all(p == NOISE_ID or p == 0 for p in pids_b):
            continue

        sp_start: Optional[int] = None
        sp_end: Optional[int] = None
        if vm_cpu is not None:
            voiced_idx = [t for t, v in enumerate(vm_cpu[b][:t_valid]) if v]
            if len(voiced_idx) >= 4:
                sp_start = max(0, voiced_idx[0] - 1)
                sp_end = min(t_valid, voiced_idx[-1] + 2)

        repeats = sum(1 for k in range(1, n_tok) if pids_b[k] == pids_b[k - 1])
        min_ctc_frames = n_tok + repeats

        s_end_blank = 2 * n_tok
        s_end_tok = 2 * n_tok - 1
        end_s = s_end_blank if alpha_cpu[b, s_end_blank] >= alpha_cpu[b, s_end_tok] else s_end_tok
        best_score = float(alpha_cpu[b, end_s])
        avg_lp = best_score / float(max(t_valid, 1))

        use_proportional = (t_valid < min_ctc_frames) or (avg_lp < min_viterbi_avg_logprob)
        first_t = [0] * n_tok
        last_t = [-1] * n_tok

        if not use_proportional:
            s = end_s
            bp_b = backptr_cpu[b]
            for t in range(t_valid - 1, -1, -1):
                if (s % 2) == 1:
                    k = s // 2
                    if k < n_tok:
                        first_t[k] = t
                        if last_t[k] < 0:
                            last_t[k] = t
                s = max(0, s - int(bp_b[t, s]))
            for k in range(n_tok):
                if last_t[k] < first_t[k]:
                    last_t[k] = first_t[k]

            # Fall back to proportional spans if CTC packed all spikes onto one utterance edge.
            if n_tok >= 5 and t_valid >= 30:
                max_gap = max(first_t[k + 1] - last_t[k] for k in range(n_tok - 1))
                active_span = last_t[-1] - first_t[0] + 1
                if max_gap > max(32, int(0.42 * t_valid)) or active_span < int(0.38 * t_valid):
                    use_proportional = True
                if sp_start is not None and sp_start >= 8 and first_t[0] < max(0, sp_start - 5):
                    use_proportional = True

        if use_proportional:
            span_starts, span_ends = _proportional_token_spans(
                safe_targets[b, :n_tok],
                token_tajweed[b, :n_tok],
                t_valid,
                n_tok,
                speech_start=sp_start,
                speech_end=sp_end,
            )
        else:
            tj_b_np = tj_cpu[b, :n_tok].numpy()
            is_held = [
                (pids_b[k] in LONG_VOWEL_IDS)
                or (tj_b_np[k, 4] > 0.5)
                or (tj_b_np[k, 0] > 0.5)
                or (tj_b_np[k, 1] > 0.5)
                for k in range(n_tok)
            ]
            span_starts, span_ends = spans_from_ctc_spikes(
                first_t=first_t,
                last_t=last_t,
                t_valid=t_valid,
                is_held_token=is_held,
                blank_or_noise_mask=sil_cpu[b][:t_valid],
            )

        hk_row = hk_cpu[b]
        for k in range(n_tok):
            st = span_starts[k]
            en = span_ends[k]
            pid = pids_b[k]
            hk_val = int(hk_row[k])

            is_consonant = (pid > 0) and (pid != NOISE_ID) and (pid not in VOWEL_IDS)
            has_following_vowel_tok = (k + 1 < n_tok) and (pids_b[k + 1] in VOWEL_IDS)

            if is_consonant and hk_val > 1 and has_following_vowel_tok:
                # Mask prevocalic consonant closures so vowel classes 2..7 train only on vocalic nuclei
                # and SUKUN (1) never collides with stop/fricative closures.
                frame_harakat[b, st:en] = HARAKAT_IGNORE_INDEX
            else:
                frame_harakat[b, st:en] = hk_val

            frame_tajweed[b, st:en] = token_tajweed[b, k]
            token_of_frame[b, st:en] = k

        if float(tj_cpu[b, :n_tok, 5].mean().item()) > 0.5:
            silent_valid = token_of_frame[b, :t_valid] < 0
            frame_tajweed[b, :t_valid, 5] = torch.where(
                silent_valid,
                torch.ones_like(frame_tajweed[b, :t_valid, 5]),
                frame_tajweed[b, :t_valid, 5],
            )

    return frame_harakat, frame_tajweed, token_of_frame


class ManaarMultiTaskLoss(nn.Module):
    def __init__(
        self,
        aux_ctc_weight: float = 0.30,
        ctc_locality_weight: float = 0.25,
        harakat_ce_weight: float = 1.00,
        harakat_margin_weight: float = 0.55,
        tajweed_weight: float = 1.10,
        counterfactual_weight: float = 0.85,
        focal_gamma: float = 2.0,
        harakat_margin: float = 1.5,
        counterfactual_margin: float = 1.75,
        label_smoothing: float = 0.02,
    ) -> None:
        super().__init__()
        self.aux_ctc_weight = aux_ctc_weight
        self.ctc_locality_weight = ctc_locality_weight
        self.harakat_ce_weight = harakat_ce_weight
        self.harakat_margin_weight = harakat_margin_weight
        self.tajweed_weight = tajweed_weight
        self.counterfactual_weight = counterfactual_weight
        self.focal_gamma = focal_gamma
        self.harakat_margin = harakat_margin
        self.counterfactual_margin = counterfactual_margin
        self.label_smoothing = label_smoothing

        h_weights = torch.tensor([0.35, 1.45, 1.45, 1.45, 1.45, 1.30, 1.30, 1.30], dtype=torch.float32)
        self.register_buffer("harakat_class_weights", h_weights, persistent=False)

        tj_pos_weights = torch.tensor([2.4, 2.4, 2.0, 3.0, 2.0, 1.0], dtype=torch.float32)
        self.register_buffer("tajweed_pos_weights", tj_pos_weights, persistent=False)

    def _ctc_locality_hinge(
        self,
        log_probs_b_t_c: torch.Tensor,
        lengths_20ms: torch.Tensor,
        phoneme_targets: torch.Tensor,
        target_lengths: torch.Tensor,
        window_fraction: float = 0.20,
        min_peak_logprob: float = -1.25,
    ) -> torch.Tensor:
        # Zero-cost hinge once each phoneme peaks within +/-20% of its monotonic position,
        # preventing global attention from dumping early CTC tokens onto leading silence.
        if phoneme_targets.dim() != 2 or self.ctc_locality_weight <= 0.0:
            return log_probs_b_t_c.sum() * 0.0

        bsz, t_max, _ = log_probs_b_t_c.shape
        t_lens = lengths_20ms.detach().cpu().tolist()
        l_lens = target_lengths.detach().cpu().tolist()
        pids_cpu = phoneme_targets.detach().cpu().tolist()

        penalties: list[torch.Tensor] = []
        for b in range(bsz):
            t_valid = min(int(t_lens[b]), t_max)
            n_tok = int(l_lens[b])
            if n_tok < 4 or t_valid < 20:
                continue
            seq = pids_cpu[b][:n_tok]
            if all(p == 0 or p == NOISE_ID for p in seq):
                continue

            radius = max(6, int(round(window_fraction * t_valid)))
            stride = max(1, n_tok // 16)
            tok_indices = range(0, n_tok, stride)
            utt_terms: list[torch.Tensor] = []
            for k in tok_indices:
                pid = int(seq[k])
                if pid <= 0 or pid == NOISE_ID or pid >= NUM_PHONEMES:
                    continue
                center = int(((k + 0.5) / float(n_tok)) * t_valid)
                w0 = max(0, center - radius)
                w1 = min(t_valid, center + radius + 1)
                if w1 <= w0:
                    continue
                seg_lp = log_probs_b_t_c[b, w0:w1, pid]
                smooth_peak = 0.5 * torch.logsumexp(2.0 * seg_lp, dim=0)
                utt_terms.append(F.relu(min_peak_logprob - smooth_peak))
            if utt_terms:
                penalties.append(torch.stack(utt_terms).mean())

        if not penalties:
            return log_probs_b_t_c.sum() * 0.0
        return torch.stack(penalties).mean()

    def _ctc_term(
        self,
        logits: torch.Tensor,
        lengths_20ms: torch.Tensor,
        phoneme_targets: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        log_probs_b_t_c = F.log_softmax(logits.float(), dim=-1)
        ctc = F.ctc_loss(
            log_probs_b_t_c.transpose(0, 1),
            phoneme_targets,
            lengths_20ms.to(torch.long),
            target_lengths.to(torch.long),
            blank=0,
            reduction="mean",
            zero_infinity=True,
        )
        loc = self._ctc_locality_hinge(log_probs_b_t_c, lengths_20ms, phoneme_targets, target_lengths)
        return ctc + self.ctc_locality_weight * loc

    def _harakat_focal_ce(
        self,
        harakat_logits: torch.Tensor,
        frame_harakat: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        logits_f = harakat_logits.float()
        flat_logits = logits_f.reshape(-1, HARAKAT_CLASSES)
        flat_targets = frame_harakat.reshape(-1)
        flat_valid = valid_mask.reshape(-1)

        supervised = (flat_valid > 0.5) & (flat_targets >= 0) & (flat_targets < HARAKAT_CLASSES)
        if not bool(supervised.any().item()):
            return logits_f.sum() * 0.0

        sup_logits = flat_logits[supervised]
        sup_targets = flat_targets[supervised]

        ce_raw = F.cross_entropy(sup_logits, sup_targets, reduction="none")
        pt = torch.exp(-ce_raw)
        ce_smooth = F.cross_entropy(
            sup_logits,
            sup_targets,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        cls_w = self.harakat_class_weights[sup_targets]
        focal = cls_w * ((1.0 - pt) ** self.focal_gamma) * ce_smooth
        return focal.sum() / cls_w.sum().clamp(min=1.0)

    def _harakat_contrastive_margin(
        self,
        harakat_logits: torch.Tensor,
        frame_harakat: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        logits_f = harakat_logits.float()
        active_mask = (valid_mask > 0.5) & (frame_harakat > 0) & (frame_harakat < HARAKAT_CLASSES)
        if not bool(active_mask.any().item()):
            return logits_f.sum() * 0.0

        active_logits = logits_f[active_mask]
        active_y = frame_harakat[active_mask]
        pos_logit = active_logits.gather(1, active_y.unsqueeze(1)).squeeze(1)

        rival_logits = active_logits.clone()
        rival_logits[:, 0] = -1.0e4
        rival_logits.scatter_(1, active_y.unsqueeze(1), -1.0e4)
        hardest_rival = rival_logits.max(dim=1).values

        margin_violation = F.relu(self.harakat_margin - (pos_logit - hardest_rival))
        return margin_violation.mean()

    def _tajweed_focal_bce(
        self,
        tajweed_logits: torch.Tensor,
        frame_tajweed: torch.Tensor,
        valid_mask: torch.Tensor,
        channel_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits_f = tajweed_logits.float()
        targets_f = frame_tajweed.float()
        bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
        probs = torch.sigmoid(logits_f)
        p_t = targets_f * probs + (1.0 - targets_f) * (1.0 - probs)
        pos_w = self.tajweed_pos_weights.view(1, 1, TAJWEED_CHANNELS)
        alpha = targets_f * pos_w + (1.0 - targets_f)
        focal = alpha * ((1.0 - p_t) ** self.focal_gamma) * bce

        mask = valid_mask.unsqueeze(-1).expand_as(focal)
        if channel_mask is not None:
            mask = mask * channel_mask.float()
        return (focal * mask).sum() / mask.sum().clamp(min=1.0)

    def _counterfactual_margin_term(
        self,
        harakat_logits: torch.Tensor,
        tajweed_logits: torch.Tensor,
        frame_harakat: torch.Tensor,
        frame_tajweed: torch.Tensor,
        valid_mask: torch.Tensor,
        clean_frame_harakat: Optional[torch.Tensor] = None,
        clean_frame_tajweed: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        total_cf = harakat_logits.float().sum() * 0.0
        n_valid_frames = float(valid_mask.sum().detach().item())
        terms = 0

        if clean_frame_harakat is not None:
            swapped = (
                (valid_mask > 0.5)
                & (frame_harakat >= 0)
                & (frame_harakat < HARAKAT_CLASSES)
                & (clean_frame_harakat >= 0)
                & (clean_frame_harakat < HARAKAT_CLASSES)
                & (frame_harakat != clean_frame_harakat)
            )
            n_swap = int(swapped.sum().detach().item())
            if n_swap > 0:
                h_log = harakat_logits.float()[swapped]
                y_said = frame_harakat[swapped]
                y_clean = clean_frame_harakat[swapped]
                z_said = h_log.gather(1, y_said.unsqueeze(1)).squeeze(1)
                z_clean = h_log.gather(1, y_clean.unsqueeze(1)).squeeze(1)
                # Floor denominator at 12% of valid batch frames so ~10 edited frames never get 1000x gradient weight.
                denom_h = max(float(n_swap), 0.12 * n_valid_frames, 16.0)
                total_cf = total_cf + F.relu(self.counterfactual_margin - (z_said - z_clean)).sum() / denom_h
                terms += 1

        if clean_frame_tajweed is not None:
            diff_tj = (valid_mask.unsqueeze(-1) > 0.5) & ((frame_tajweed - clean_frame_tajweed).abs() > 0.45)
            n_diff = int(diff_tj.sum().detach().item())
            if n_diff > 0:
                z_tj = tajweed_logits.float()[diff_tj]
                direction = torch.where(frame_tajweed[diff_tj] > 0.5, 1.0, -1.0)
                denom_tj = max(float(n_diff), 0.06 * n_valid_frames * float(TAJWEED_CHANNELS), 24.0)
                total_cf = total_cf + F.relu(self.counterfactual_margin - direction * z_tj).sum() / denom_tj
                terms += 1

        return total_cf / float(max(terms, 1))

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        phoneme_targets: torch.Tensor,
        target_lengths: torch.Tensor,
        token_harakat: Optional[torch.Tensor] = None,
        token_tajweed: Optional[torch.Tensor] = None,
        frame_harakat: Optional[torch.Tensor] = None,
        frame_tajweed: Optional[torch.Tensor] = None,
        ema_phoneme_logits: Optional[torch.Tensor] = None,
        clean_token_harakat: Optional[torch.Tensor] = None,
        clean_token_tajweed: Optional[torch.Tensor] = None,
        clean_frame_harakat: Optional[torch.Tensor] = None,
        clean_frame_tajweed: Optional[torch.Tensor] = None,
        ctc_mask: Optional[torch.Tensor] = None,
        tajweed_channel_mask: Optional[torch.Tensor] = None,
    ) -> LossOutput:
        phonemes = outputs["phonemes"]
        harakat_logits = outputs["harakat_logits"]
        tajweed_logits = outputs["tajweed_logits"]
        lengths_20ms = outputs["lengths_20ms"]
        aux_phonemes = outputs.get("aux_phonemes")

        bsz, t_max, _ = phonemes.shape
        device = phonemes.device
        t_idx = torch.arange(t_max, device=device, dtype=torch.long).unsqueeze(0)
        valid_mask = (t_idx < lengths_20ms.unsqueeze(1)).to(torch.float32)

        if ctc_mask is not None:
            keep = ctc_mask.to(torch.bool)
            if bool(keep.any().item()):
                ctc_targets = phoneme_targets[keep] if phoneme_targets.dim() == 2 else phoneme_targets
                ctc_loss = self._ctc_term(phonemes[keep], lengths_20ms[keep], ctc_targets, target_lengths[keep])
                aux_ctc_loss = (
                    self._ctc_term(aux_phonemes[keep], lengths_20ms[keep], ctc_targets, target_lengths[keep])
                    if aux_phonemes is not None
                    else phonemes.float().sum() * 0.0
                )
            else:
                ctc_loss = phonemes.float().sum() * 0.0
                aux_ctc_loss = phonemes.float().sum() * 0.0
        else:
            ctc_loss = self._ctc_term(phonemes, lengths_20ms, phoneme_targets, target_lengths)
            aux_ctc_loss = (
                self._ctc_term(aux_phonemes, lengths_20ms, phoneme_targets, target_lengths)
                if aux_phonemes is not None
                else phonemes.float().sum() * 0.0
            )

        token_of_frame: Optional[torch.Tensor] = None
        if frame_harakat is None or frame_tajweed is None:
            if phoneme_targets.dim() != 2 or token_harakat is None or token_tajweed is None:
                raise ValueError(
                    "Provide either pre-aligned (frame_harakat, frame_tajweed) or padded 2D "
                    "(phoneme_targets, token_harakat, token_tajweed)."
                )
            align_logits = ema_phoneme_logits if ema_phoneme_logits is not None else phonemes
            aligned_h, aligned_tj, token_of_frame = align_tokens_to_frames(
                align_logits,
                lengths_20ms,
                phoneme_targets,
                target_lengths,
                token_harakat,
                token_tajweed,
            )
            if frame_harakat is None:
                frame_harakat = aligned_h
            if frame_tajweed is None:
                frame_tajweed = aligned_tj

        if clean_frame_harakat is None and clean_token_harakat is not None and token_of_frame is not None:
            safe_tok = token_of_frame.clamp(min=0)
            mapped_clean_h = clean_token_harakat.gather(1, safe_tok)
            clean_frame_harakat = torch.where(token_of_frame >= 0, mapped_clean_h, frame_harakat)

        if clean_frame_tajweed is None and clean_token_tajweed is not None and token_of_frame is not None:
            safe_tok = token_of_frame.clamp(min=0).unsqueeze(-1).expand(-1, -1, TAJWEED_CHANNELS)
            mapped_clean_tj = clean_token_tajweed.gather(1, safe_tok)
            clean_frame_tajweed = torch.where(
                (token_of_frame >= 0).unsqueeze(-1),
                mapped_clean_tj,
                frame_tajweed,
            )

        harakat_ce = self._harakat_focal_ce(harakat_logits, frame_harakat, valid_mask)
        harakat_margin = self._harakat_contrastive_margin(harakat_logits, frame_harakat, valid_mask)
        tajweed_loss = self._tajweed_focal_bce(
            tajweed_logits,
            frame_tajweed,
            valid_mask,
            channel_mask=tajweed_channel_mask,
        )
        cf_loss = self._counterfactual_margin_term(
            harakat_logits,
            tajweed_logits,
            frame_harakat,
            frame_tajweed,
            valid_mask,
            clean_frame_harakat=clean_frame_harakat,
            clean_frame_tajweed=clean_frame_tajweed,
        )

        total = (
            ctc_loss
            + self.aux_ctc_weight * aux_ctc_loss
            + self.harakat_ce_weight * harakat_ce
            + self.harakat_margin_weight * harakat_margin
            + self.tajweed_weight * tajweed_loss
            + self.counterfactual_weight * cf_loss
        )

        return LossOutput(
            loss=total,
            ctc_loss=ctc_loss,
            aux_ctc_loss=aux_ctc_loss,
            harakat_ce_loss=harakat_ce,
            harakat_margin_loss=harakat_margin,
            tajweed_loss=tajweed_loss,
            counterfactual_loss=cf_loss,
            frame_harakat=frame_harakat,
            frame_tajweed=frame_tajweed,
        )
