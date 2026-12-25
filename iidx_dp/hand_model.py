"""Shared H1/H2/H3 encoder for padded canonical single-hand events."""

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from iidx_dp.corpus import HAND_LANES
from iidx_dp.hand_masking import HOLD_CHANNELS, HandInputs

HOLD_DIM = HAND_LANES * HOLD_CHANNELS  # 40
TIMING_IN_DIM = 6  # gaps(2) + gap_valid(2) + span_dur(2)
MASK_FLAG_DIM = 2  # tap_hidden(1) + time_hidden(1)
INPUT_DIM = HAND_LANES + HOLD_DIM + TIMING_IN_DIM + MASK_FLAG_DIM  # 56

_HOLD_START = HAND_LANES
_HOLD_END = _HOLD_START + HOLD_DIM
_TIMING_END = _HOLD_END + TIMING_IN_DIM


@dataclass(frozen=True)
class HandBatch:
    features: Tensor  # (B, L, 56) float32: scratch, keys(7), holds(40), timing(6), flags(2)
    valid: Tensor  # (B, L) bool
    visible_times_ms: Tensor  # (B, L) float32, 0 where hidden or padded
    time_visible: Tensor  # (B, L) bool, valid & ~time_hidden


def collate_inputs(rows: list[HandInputs], device: str = "cpu") -> HandBatch:
    """Right-pad to at least one slot so empty crops support convolution."""
    length = max(1, max(len(row.taps) for row in rows))
    features = np.zeros((len(rows), length, INPUT_DIM), dtype=np.float32)
    valid = np.zeros((len(rows), length), dtype=bool)
    visible_times = np.zeros((len(rows), length), dtype=np.float32)
    time_visible = np.zeros((len(rows), length), dtype=bool)
    for i, row in enumerate(rows):
        n = len(row.taps)
        valid[i, :n] = True
        visible_times[i, :n] = row.visible_times_ms
        time_visible[i, :n] = ~row.time_hidden
        features[i, :n] = np.concatenate((
            row.taps, row.holds.reshape(n, HOLD_DIM),
            row.gaps, row.gap_valid, row.span_dur,
            row.tap_hidden[:, None], row.time_hidden[:, None],
        ), axis=1)
    return HandBatch(
        torch.as_tensor(features, device=device),
        torch.as_tensor(valid, device=device),
        torch.as_tensor(visible_times, device=device),
        torch.as_tensor(time_visible, device=device),
    )


@dataclass(frozen=True)
class HandOutput:
    local: Tensor  # (B, L, C) after the first residual conv block
    context: Tensor  # (B, L, C) after all conv and optional Transformer blocks
    tap_logits: Tensor  # (B, L, 8)
    gap_logits: Tensor | None  # (B, L-1), absent for H1
    mid: Tensor | None = None  # (B, L, C) after Transformer block 0 when layers >= 2


class _OrderAndVisibleTimeBias(nn.Module):
    """Relative order bias plus continuous-time bias strictly on visible timestamp pairs."""

    def __init__(self, heads: int) -> None:
        super().__init__()
        self.order_proj = nn.Linear(3, heads, bias=False)
        self.time_proj = nn.Sequential(
            nn.Linear(4, heads * 2), nn.GELU(), nn.Linear(heads * 2, heads)
        )

    def forward(self, visible_times_ms: Tensor, time_visible: Tensor) -> Tensor:
        length = visible_times_ms.shape[1]
        idx = torch.arange(length, device=visible_times_ms.device, dtype=visible_times_ms.dtype)
        diff = idx.unsqueeze(0) - idx.unsqueeze(1)  # (L, L) key - query
        order_feats = torch.stack(
            (torch.log1p(diff.abs()), (diff > 0).to(diff.dtype), (diff < 0).to(diff.dtype)),
            dim=-1,
        )
        order_bias = self.order_proj(order_feats).permute(2, 0, 1).unsqueeze(0)  # (1, H, L, L)

        pair_vis = time_visible.unsqueeze(2) & time_visible.unsqueeze(1)  # (B, L, L)
        dt = visible_times_ms.unsqueeze(1) - visible_times_ms.unsqueeze(2)
        dt = dt.masked_fill(~pair_vis, 0.0)
        abs_dt = dt.abs()
        time_feats = torch.stack(
            (
                torch.log1p(abs_dt / 50.0),
                torch.log1p(abs_dt / 250.0),
                dt.sign(),
                pair_vis.to(dt.dtype),
            ),
            dim=-1,
        )
        time_bias = self.time_proj(time_feats).permute(0, 3, 1, 2)  # (B, H, L, L)
        return order_bias + time_bias


class _HandTransformerBlock(nn.Module):
    def __init__(self, channels: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = channels // heads
        self.norm1 = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, channels * 3)
        self.proj = nn.Linear(channels, channels)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, channels),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor, valid: Tensor, attn_bias: Tensor) -> Tensor:
        bsz, length, channels = x.shape
        pad = ~valid.unsqueeze(-1)
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, length, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each (B, H, L, D)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        scores = scores + attn_bias

        key_mask = valid[:, None, None, :]
        has_key = valid.any(dim=1, keepdim=True)[:, None, None, :]
        # Keep slot 0 finite on empty crops; padded outputs are zeroed immediately below.
        safe_mask = key_mask.clone()
        safe_mask[:, :, :, 0] = safe_mask[:, :, :, 0] | ~has_key[:, :, :, 0]
        scores = scores.masked_fill(~safe_mask, float("-inf"))
        weights = self.attn_drop(F.softmax(scores, dim=-1))
        attn_out = torch.matmul(weights, v).transpose(1, 2).reshape(bsz, length, channels)
        x = (x + self.resid_drop(self.proj(attn_out))).masked_fill(pad, 0)
        x = (x + self.ffn(self.norm2(x))).masked_fill(pad, 0)
        return x


class HandModel(nn.Module):
    def __init__(
        self,
        *,
        timing: bool,
        channels: int = 128,
        transformer_layers: int = 0,
        heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if transformer_layers < 0 or heads < 1 or channels % heads != 0:
            raise ValueError("invalid transformer configuration")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        self.scratch = nn.Linear(1, channels, bias=False)
        self.keys = nn.Linear(HAND_LANES - 1, channels, bias=False)
        self.holds = nn.Linear(HOLD_DIM, channels, bias=False)
        self.timing_in = nn.Sequential(
            nn.Linear(TIMING_IN_DIM, channels), nn.GELU(), nn.Linear(channels, channels)
        )
        self.mask_flags = nn.Linear(MASK_FLAG_DIM, channels)
        self.in_norm = nn.LayerNorm(channels)
        # Match per-feature column norms across binary input groups (avoids Linear(1, C) scale spike).
        init_std = 1.0 / math.sqrt(channels)
        for layer in (self.scratch, self.keys, self.holds, self.mask_flags):
            nn.init.normal_(layer.weight, mean=0.0, std=init_std)
        nn.init.zeros_(self.mask_flags.bias)

        self.convs = nn.ModuleList(
            nn.Conv1d(channels, channels, k, padding=k // 2) for k in (3, 5, 5)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(channels) for _ in self.convs)
        self.attn_bias = _OrderAndVisibleTimeBias(heads) if transformer_layers > 0 else None
        self.blocks = nn.ModuleList(
            _HandTransformerBlock(channels, heads, dropout) for _ in range(transformer_layers)
        )
        self.out_norm = nn.LayerNorm(channels) if transformer_layers > 0 else None
        self.placement = nn.Linear(channels, HAND_LANES)
        self.timing = nn.Sequential(
            nn.Linear(channels * 2, channels), nn.GELU(), nn.Linear(channels, 1)
        ) if timing else None

    def forward(self, batch: HandBatch) -> HandOutput:
        features = batch.features
        pad = ~batch.valid.unsqueeze(-1)
        x = (
            self.scratch(features[..., :1])
            + self.keys(features[..., 1:_HOLD_START])
            + self.holds(features[..., _HOLD_START:_HOLD_END])
            + self.timing_in(features[..., _HOLD_END:_TIMING_END])
            + self.mask_flags(features[..., _TIMING_END:])
        )
        x = self.in_norm(x).masked_fill(pad, 0)
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            update = conv(x.transpose(1, 2)).transpose(1, 2)
            # Bias at padded positions would feed back through the next kernel.
            x = norm(x + F.gelu(update)).masked_fill(pad, 0)
            if i == 0:
                local = x
        mid = None
        if self.blocks:
            bias = self.attn_bias(batch.visible_times_ms, batch.time_visible)
            for j, block in enumerate(self.blocks):
                x = block(x, batch.valid, bias)
                if j == 0 and len(self.blocks) >= 2:
                    mid = x
            x = self.out_norm(x).masked_fill(pad, 0)
        gaps = None
        if self.timing is not None:
            pairs = torch.cat((x[:, :-1], x[:, 1:]), dim=-1)
            gaps = self.timing(pairs).squeeze(-1)
        return HandOutput(local, x, self.placement(x), gaps, mid)
