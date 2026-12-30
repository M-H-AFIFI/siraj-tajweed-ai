from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .inventory import HARAKAT_CLASSES, NUM_PHONEMES, SOUNDS_ALL, TAJWEED_CHANNELS


@dataclass
class ManaarConformerConfig:
    in_features: int = 82
    d_model: int = 256
    n_layers: int = 12
    n_heads: int = 4
    ffn_dim: int = 288
    conv_kernel: int = 15
    stem_channels: Tuple[int, int] = (64, 128)
    head_kernel: int = 5
    dropout: float = 0.1
    aux_ctc_layer: int = 6
    num_phonemes: int = NUM_PHONEMES
    harakat_classes: int = HARAKAT_CLASSES
    tajweed_channels: int = TAJWEED_CHANNELS


def subsampled_lengths(lengths_10ms: torch.Tensor) -> torch.Tensor:
    return torch.div(lengths_10ms + 1, 2, rounding_mode="floor")


class FreqBandSE(nn.Module):
    # Pooling across valid time only keeps frequency F unpooled so F1/F2 vowel formants and F2 tafkheem shifts stay distinct.

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(16, channels // reduction)
        self.reduce = nn.Conv1d(channels, mid, kernel_size=3, padding=1)
        self.expand = nn.Conv1d(mid, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, valid_mask_t: torch.Tensor) -> torch.Tensor:
        m = valid_mask_t.to(x.dtype)
        x = x * m
        denom = m.sum(dim=2).clamp(min=1.0)
        freq_profile = x.sum(dim=2) / denom
        gates = torch.sigmoid(self.expand(F.silu(self.reduce(freq_profile))))
        return x * gates.unsqueeze(2)


class ConvSubsamplingStem(nn.Module):
    def __init__(self, cfg: ManaarConformerConfig) -> None:
        super().__init__()
        c1, c2 = cfg.stem_channels
        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, stride=(2, 2), padding=1)
        self.se1 = FreqBandSE(c1, reduction=4)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, stride=(1, 2), padding=1)
        self.se2 = FreqBandSE(c2, reduction=4)

        f1 = (cfg.in_features + 1) // 2  # 82 -> 41
        f2 = (f1 + 1) // 2  # 41 -> 21
        self.out_freq = f2
        self.out_channels = c2
        self.proj = nn.Linear(c2 * f2, cfg.d_model)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        features: torch.Tensor,
        mask_10ms: torch.Tensor,
        mask_20ms: torch.Tensor,
    ) -> torch.Tensor:
        # Zero padded 10ms frames before stride-2 conv so padding never bleeds into the final valid frame.
        x = (features * mask_10ms.unsqueeze(-1)).unsqueeze(1)
        m20_4d = mask_20ms.unsqueeze(1).unsqueeze(-1)

        x = F.silu(self.conv1(x))
        x = self.se1(x, m20_4d)
        x = F.silu(self.conv2(x))
        x = self.se2(x, m20_4d)

        bsz, ch, t_20, freq = x.shape
        x = x.permute(0, 2, 1, 3).reshape(bsz, t_20, ch * freq)
        x = self.drop(self.norm(self.proj(x)))
        return x * mask_20ms.unsqueeze(-1)


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, ffn_dim * 2)
        self.out_proj = nn.Linear(ffn_dim, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, val = self.in_proj(self.norm(x)).chunk(2, dim=-1)
        hidden = F.silu(gate) * val
        return self.drop(self.out_proj(self.drop(hidden)))


class DynamicSinusoidalRelPosEncoding(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d_model, 2, dtype=torch.float32) / float(d_model)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t_len = x.size(1)
        positions = torch.arange(t_len - 1, -t_len, -1, device=x.device, dtype=x.dtype)
        angles = positions.unsqueeze(1) * self.inv_freq.to(dtype=x.dtype).unsqueeze(0)
        pos_emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return pos_emb.unsqueeze(0)


class RelPosMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.pos_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)

        self.pos_bias_u = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        self.pos_bias_v = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        nn.init.xavier_uniform_(self.pos_bias_u.unsqueeze(0))
        nn.init.xavier_uniform_(self.pos_bias_v.unsqueeze(0))
        self.drop = nn.Dropout(dropout)

    @staticmethod
    def _rel_shift(bd: torch.Tensor) -> torch.Tensor:
        # Uses pad/reshape/slice ops only so ONNX opset 17 exports cleanly for dynamic T.
        bsz, heads, t_len, rel_len = bd.shape
        zero_pad = torch.zeros((bsz, heads, t_len, 1), device=bd.device, dtype=bd.dtype)
        padded = torch.cat([zero_pad, bd], dim=-1)
        padded = padded.reshape(bsz, heads, rel_len + 1, t_len)
        shifted = padded[:, :, 1:, :].reshape(bsz, heads, t_len, rel_len)
        return shifted[:, :, :, :t_len]

    def forward(
        self,
        x: torch.Tensor,
        pos_emb: torch.Tensor,
        key_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, t_len, _ = x.shape
        h = self.norm(x)
        qkv = self.qkv_proj(h).reshape(bsz, t_len, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)

        p = self.pos_proj(pos_emb).reshape(1, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

        q_u = q + self.pos_bias_u.view(1, self.n_heads, 1, self.head_dim)
        q_v = q + self.pos_bias_v.view(1, self.n_heads, 1, self.head_dim)

        matrix_ac = torch.matmul(q_u, k.transpose(-2, -1))
        matrix_bd = self._rel_shift(torch.matmul(q_v, p.transpose(-2, -1)))
        scores = (matrix_ac + matrix_bd) * self.scale

        # -1e4 avoids float16 overflow under mixed precision.
        k_mask = key_valid_mask.to(scores.dtype)
        inv_key_mask = (1.0 - k_mask).unsqueeze(1).unsqueeze(2)
        scores = scores + inv_key_mask * (-1.0e4)

        attn = self.drop(torch.softmax(scores, dim=-1))
        context = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(bsz, t_len, self.d_model)
        out = self.drop(self.out_proj(context))
        return out * key_valid_mask.to(out.dtype).unsqueeze(-1)


class ConformerConvModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        self.norm_in = nn.LayerNorm(d_model)
        self.pw_in = nn.Linear(d_model, 2 * d_model)
        self.dw_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        # Channel LayerNorm avoids BatchNorm train/eval drift on single-utterance windows.
        self.norm_mid = nn.LayerNorm(d_model)
        self.pw_out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        a, b = self.pw_in(self.norm_in(x)).chunk(2, dim=-1)
        gated = a * torch.sigmoid(b)
        gated = gated * valid_mask.to(gated.dtype).unsqueeze(-1)
        dw = self.dw_conv(gated.transpose(1, 2)).transpose(1, 2)
        out = self.drop(self.pw_out(F.silu(self.norm_mid(dw))))
        return out * valid_mask.to(out.dtype).unsqueeze(-1)


class MacaronConformerBlock(nn.Module):
    def __init__(self, cfg: ManaarConformerConfig) -> None:
        super().__init__()
        self.ffn1 = SwiGLUFFN(cfg.d_model, cfg.ffn_dim, cfg.dropout)
        self.mhsa = RelPosMultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.conv = ConformerConvModule(cfg.d_model, cfg.conv_kernel, cfg.dropout)
        self.ffn2 = SwiGLUFFN(cfg.d_model, cfg.ffn_dim, cfg.dropout)
        self.final_norm = nn.LayerNorm(cfg.d_model)

    def forward(
        self,
        x: torch.Tensor,
        pos_emb: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        f1 = self.ffn1(x)
        x = x + 0.5 * f1 * valid_mask.to(f1.dtype).unsqueeze(-1)
        x = x + self.mhsa(x, pos_emb, valid_mask)
        x = x + self.conv(x, valid_mask)
        f2 = self.ffn2(x)
        x = x + 0.5 * f2 * valid_mask.to(f2.dtype).unsqueeze(-1)
        out = self.final_norm(x)
        return out * valid_mask.to(out.dtype).unsqueeze(-1)


class ArticulatorySpanHead(nn.Module):
    # Smooths spiky CTC representations over local 20ms neighbors before frame-level classification.

    def __init__(self, d_model: int, out_dim: int, kernel_size: int = 5, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dw_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.bottleneck = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(d_model, out_dim)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = h * valid_mask.to(h.dtype).unsqueeze(-1)
        h = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop(F.silu(self.bottleneck(F.silu(h))))
        h = h * valid_mask.to(h.dtype).unsqueeze(-1)
        return self.proj(h)


class ManaarConformerV1(nn.Module):
    def __init__(self, cfg: Optional[ManaarConformerConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or ManaarConformerConfig()
        c = self.cfg

        self.stem = ConvSubsamplingStem(c)
        self.rel_pos = DynamicSinusoidalRelPosEncoding(c.d_model)
        self.blocks = nn.ModuleList([MacaronConformerBlock(c) for _ in range(c.n_layers)])

        self.aux_ctc_norm = nn.LayerNorm(c.d_model)
        self.aux_ctc_proj = nn.Linear(c.d_model, c.num_phonemes)

        self.phoneme_norm = nn.LayerNorm(c.d_model)
        self.phoneme_proj = nn.Linear(c.d_model, c.num_phonemes)
        self.harakat_head = ArticulatorySpanHead(c.d_model, c.harakat_classes, c.head_kernel, c.dropout)
        self.tajweed_head = ArticulatorySpanHead(c.d_model, c.tajweed_channels, c.head_kernel, c.dropout)

    def _encode(
        self,
        features: torch.Tensor,
        lengths_10ms: torch.Tensor,
        need_aux: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        lengths_20ms = subsampled_lengths(lengths_10ms.to(torch.long))
        t10_idx = torch.arange(features.size(1), device=features.device, dtype=torch.long).unsqueeze(0)
        mask_10ms = (t10_idx < lengths_10ms.unsqueeze(1)).to(features.dtype)

        t20_max = (features.size(1) + 1) // 2
        t20_idx = torch.arange(t20_max, device=features.device, dtype=torch.long).unsqueeze(0)
        mask_20ms = (t20_idx < lengths_20ms.unsqueeze(1)).to(features.dtype)

        x = self.stem(features, mask_10ms, mask_20ms)
        pos_emb = self.rel_pos(x)

        aux_logits: Optional[torch.Tensor] = None
        aux_idx = self.cfg.aux_ctc_layer - 1
        for idx, block in enumerate(self.blocks):
            x = block(x, pos_emb, mask_20ms)
            if need_aux and idx == aux_idx:
                aux_logits = self.aux_ctc_proj(self.aux_ctc_norm(x))

        return x, lengths_20ms, mask_20ms, aux_logits

    def forward(
        self,
        features: torch.Tensor,
        lengths_10ms: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x, lengths_20ms, mask_20ms, _ = self._encode(features, lengths_10ms, need_aux=False)
        phonemes = self.phoneme_proj(self.phoneme_norm(x))
        harakat_logits = self.harakat_head(x, mask_20ms)
        tajweed_logits = self.tajweed_head(x, mask_20ms)
        return phonemes, harakat_logits, tajweed_logits, lengths_20ms

    def forward_train(
        self,
        features: torch.Tensor,
        lengths_10ms: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        x, lengths_20ms, mask_20ms, aux_phonemes = self._encode(features, lengths_10ms, need_aux=True)
        phonemes = self.phoneme_proj(self.phoneme_norm(x))
        harakat_logits = self.harakat_head(x, mask_20ms)
        tajweed_logits = self.tajweed_head(x, mask_20ms)
        out = {
            "phonemes": phonemes,
            "harakat_logits": harakat_logits,
            "tajweed_logits": tajweed_logits,
            "lengths_20ms": lengths_20ms,
        }
        if aux_phonemes is not None:
            out["aux_phonemes"] = aux_phonemes
        return out

    def parameter_summary(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        aux_only = sum(p.numel() for p in self.aux_ctc_norm.parameters()) + sum(
            p.numel() for p in self.aux_ctc_proj.parameters()
        )
        return {
            "total_params": total,
            "trainable_params": trainable,
            "inference_params": total - aux_only,
        }
