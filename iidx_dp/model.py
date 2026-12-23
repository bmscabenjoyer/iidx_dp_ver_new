"""Shared-stem 1D CNN + side-aware light Transformer for IIDX DP pretraining.

Tensor conventions:
  - Inputs live on a 10 ms canonical-hand grid (`hand_1p`, `hand_2p`: `(B, T, 72)`,
    `rhythm`: `(B, T, 6)`, `mask_1p`, `mask_2p`: `(B, T)` bool/float).
  - Pre-CNN masking zeroes all 72 lane channels on masked frames before any
    convolution so masked targets cannot leak through the CNN receptive field.
  - Shared-weight 1D CNN stem downsamples 8x (`10 ms -> 80 ms`, receptive field
    ~450 ms) to produce canonical per-hand streams `h_1p, h_2p: (B, L, d_hand)`.
  - Two-hand fusion adds explicit `1P`/`2P` side embeddings and runs a light
    Pre-LN RoPE Transformer to produce `H_dp: (B, L, d_model)`.
  - Multi-axis passage encoding exposes:
      * `one_hand`: `local_cnn` (strictly from canonical 1P stem, independent of 2P)
      * `two_hand`: `local_cnn` (swap-symmetrized stem readout) and `context_tr`
        (swap-symmetrized Transformer readout), while keeping side embeddings
        intact inside the Transformer for future side-aware difficulty heads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from iidx_dp.calibration import AxisCenterCalibrator
from iidx_dp.descriptors import DescriptorScaler, hand_and_two_hand_descriptors, l2_normalize
from iidx_dp.time_grid import (
    HAND_FLAT_CHANNELS,
    LANE_CHANNELS,
    RHYTHM_CHANNELS,
    TOKEN_STRIDE,
    TimeGridSample,
    pad_grid_batch,
)


@dataclass(frozen=True)
class ModelConfig:
    """Architecture and Stage 1 MAE loss configuration (~1.9M parameters default)."""

    d_hand: int = 96
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 6
    ffn_mult: int = 4
    dropout: float = 0.1
    onset_pos_weight: float = 12.0
    hold_active_pos_weight: float = 2.0


def apply_pre_cnn_mask_torch(
    hand_1p: torch.Tensor,
    hand_2p: torch.Tensor,
    mask_1p: torch.Tensor,
    mask_2p: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero all lane channels on masked frames before the CNN stem."""
    m1 = mask_1p.bool().unsqueeze(-1)
    m2 = mask_2p.bool().unsqueeze(-1)
    return hand_1p.masked_fill(m1, 0.0), hand_2p.masked_fill(m2, 0.0)


class _ChannelLayerNorm(nn.Module):
    """Per-timestep LayerNorm across channels only (strictly invariant to padding length)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class _ResConv1dBlock(nn.Module):
    """Strided 1D residual block with channel-only normalization and optional valid masking."""

    def __init__(self, in_ch: int, out_ch: int, *, stride: int = 2, kernel_size: int = 5, dropout: float = 0.1) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.stride = stride
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=pad)
        self.norm1 = _ChannelLayerNorm(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.norm2 = _ChannelLayerNorm(out_ch)
        self.drop = nn.Dropout(dropout)
        if stride != 1 or in_ch != out_ch:
            self.skip: nn.Module = nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        out_mask = valid_mask
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(1).to(x.dtype)
            if self.stride > 1:
                out_mask = F.max_pool1d(valid_mask.unsqueeze(1).to(x.dtype), kernel_size=self.stride, stride=self.stride).squeeze(1) > 0.5
        h = F.gelu(self.norm1(self.conv1(x)))
        if out_mask is not None:
            h = h * out_mask.unsqueeze(1).to(h.dtype)
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        out = F.gelu(h + self.skip(x))
        if out_mask is not None:
            out = out * out_mask.unsqueeze(1).to(out.dtype)
        return out, out_mask


class CanonicalHandStem(nn.Module):
    """Shared-weight canonical 1D CNN stem: `(B, T, 79) -> (B, T//8, d_hand)`."""

    def __init__(self, d_hand: int = 96, dropout: float = 0.1) -> None:
        super().__init__()
        in_ch = HAND_FLAT_CHANNELS + 1 + RHYTHM_CHANNELS  # 72 + 1 mask + 6 rhythm = 79
        c_mid = max(64, (d_hand // 8) * 8)
        self.in_conv = nn.Conv1d(in_ch, c_mid, kernel_size=5, stride=1, padding=2)
        self.in_norm = _ChannelLayerNorm(c_mid)
        # 3 strided stages (2 x 2 x 2 = 8x downsampling: 10 ms -> 80 ms, RF ~450 ms).
        self.stage1 = _ResConv1dBlock(c_mid, c_mid, stride=2, kernel_size=5, dropout=dropout)
        self.stage2 = _ResConv1dBlock(c_mid, d_hand, stride=2, kernel_size=5, dropout=dropout)
        self.stage3 = _ResConv1dBlock(d_hand, d_hand, stride=2, kernel_size=5, dropout=dropout)

    def forward(
        self,
        hand_masked: torch.Tensor,
        mask_flag: torch.Tensor,
        rhythm: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = torch.cat([hand_masked, mask_flag.unsqueeze(-1).to(hand_masked.dtype), rhythm], dim=-1)
        x = x.transpose(1, 2)  # (B, 79, T)
        if frame_mask is not None:
            x = x * frame_mask.unsqueeze(1).to(x.dtype)
        x = F.gelu(self.in_norm(self.in_conv(x)))
        if frame_mask is not None:
            x = x * frame_mask.unsqueeze(1).to(x.dtype)
        x, m = self.stage1(x, frame_mask)
        x, m = self.stage2(x, m)
        x, m = self.stage3(x, m)
        return x.transpose(1, 2), m  # (B, T//8, d_hand), (B, T//8) bool or None


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to `(B, H, L, D)` with even `D`."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    rot_even = x_even * cos - x_odd * sin
    rot_odd = x_even * sin + x_odd * cos
    return torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)


def _rope_cache(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (L, half)
    cos = freqs.cos().to(dtype).view(1, 1, seq_len, half)
    sin = freqs.sin().to(dtype).view(1, 1, seq_len, half)
    return cos, sin


class RotaryTransformerBlock(nn.Module):
    """Pre-LN Transformer encoder block with RoPE and key-padding mask support."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0 or (d_model // n_heads) % 2 != 0:
            raise ValueError(f"d_model={d_model} must divide evenly into even head_dim for n_heads={n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, l, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, l, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each (B, L, H, Dh)
        q = _apply_rope(q.transpose(1, 2), cos, sin)
        k = _apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(b, l, d)
        x = x + self.drop(self.out_proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class MaskedSpanDecoder(nn.Module):
    """Lightweight 8x upsampling head (`80 ms -> 10 ms`) predicting both hands' lane grids."""

    def __init__(self, d_model: int, d_dec: int = 96) -> None:
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose1d(d_model, d_dec, kernel_size=4, stride=2, padding=1),
            _ChannelLayerNorm(d_dec),
            nn.GELU(),
            nn.ConvTranspose1d(d_dec, d_dec, kernel_size=4, stride=2, padding=1),
            _ChannelLayerNorm(d_dec),
            nn.GELU(),
            nn.ConvTranspose1d(d_dec, d_dec, kernel_size=4, stride=2, padding=1),
            _ChannelLayerNorm(d_dec),
            nn.GELU(),
        )
        self.head = nn.Conv1d(d_dec + RHYTHM_CHANNELS, 2 * HAND_FLAT_CHANNELS, kernel_size=3, padding=1)

    def forward(self, h_dp: torch.Tensor, rhythm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # h_dp: (B, L, d_model), rhythm: (B, T, 6) with T = 8 * L
        u = self.up(h_dp.transpose(1, 2))  # (B, d_dec, T)
        u = torch.cat([u, rhythm.transpose(1, 2)], dim=1)
        logits = self.head(u).transpose(1, 2)  # (B, T, 144)
        pred_1p, pred_2p = logits.split(HAND_FLAT_CHANNELS, dim=-1)
        return pred_1p, pred_2p


class DPChartEncoder(nn.Module):
    """Shared-stem 1D CNN + side-aware RoPE light Transformer with Stage 1 MAE head."""

    def __init__(self, cfg: ModelConfig = ModelConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        self.stem = CanonicalHandStem(d_hand=cfg.d_hand, dropout=cfg.dropout)
        self.side_emb = nn.Parameter(torch.zeros(2, cfg.d_hand))
        nn.init.normal_(self.side_emb, mean=0.0, std=0.02)

        self.fusion = nn.Sequential(
            nn.Linear(4 * cfg.d_hand, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.blocks = nn.ModuleList(
            [
                RotaryTransformerBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    ffn_mult=cfg.ffn_mult,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.decoder = MaskedSpanDecoder(d_model=cfg.d_model, d_dec=cfg.d_hand)

    def encode_sequences(
        self,
        hand_1p: torch.Tensor,
        hand_2p: torch.Tensor,
        rhythm: torch.Tensor,
        *,
        mask_1p: torch.Tensor | None = None,
        mask_2p: torch.Tensor | None = None,
        frame_mask: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run shared CNN stem + two-hand Transformer and return dense sequence features."""
        b, t_len, _ = hand_1p.shape
        if t_len % TOKEN_STRIDE != 0:
            raise ValueError(f"Sequence length T={t_len} must be divisible by TOKEN_STRIDE={TOKEN_STRIDE}")

        if mask_1p is None:
            mask_1p = torch.zeros((b, t_len), device=hand_1p.device, dtype=torch.bool)
        if mask_2p is None:
            mask_2p = torch.zeros((b, t_len), device=hand_2p.device, dtype=torch.bool)

        # Strictly zero masked frames before any convolution to prevent target leakage.
        x1_masked, x2_masked = apply_pre_cnn_mask_torch(hand_1p, hand_2p, mask_1p, mask_2p)
        h_1p, stem_token_mask = self.stem(x1_masked, mask_1p, rhythm, frame_mask=frame_mask)  # (B, L, d_hand)
        h_2p, _ = self.stem(x2_masked, mask_2p, rhythm, frame_mask=frame_mask)  # (B, L, d_hand)
        if token_mask is None and frame_mask is not None:
            # Padded tokens must not enter Transformer attention (their side_emb would leak).
            token_mask = stem_token_mask

        h1_side = h_1p + self.side_emb[0].view(1, 1, -1)
        h2_side = h_2p + self.side_emb[1].view(1, 1, -1)
        fused = torch.cat([h1_side, h2_side, (h_1p - h_2p).abs(), h_1p * h_2p], dim=-1)
        x = self.fusion(fused)

        l = x.shape[1]
        cos, sin = _rope_cache(l, self.cfg.d_model // self.cfg.n_heads, x.device, x.dtype)

        attn_mask: torch.Tensor | None = None
        if token_mask is not None:
            # Boolean SDPA mask: True means attend, broadcast to (B, 1, 1, L) for key masking.
            key_valid = token_mask.bool().view(b, 1, 1, l)
            # All-False rows make SDPA produce NaN; allow keys so outputs stay finite.
            no_valid_keys = ~key_valid.any(dim=-1, keepdim=True)
            attn_mask = key_valid | no_valid_keys

        for blk in self.blocks:
            x = blk(x, cos, sin, attn_mask=attn_mask)
        h_dp = self.final_norm(x)
        return {"h_1p": h_1p, "h_2p": h_2p, "h_dp": h_dp}

    def forward(
        self,
        hand_1p: torch.Tensor,
        hand_2p: torch.Tensor,
        rhythm: torch.Tensor,
        mask_1p: torch.Tensor,
        mask_2p: torch.Tensor,
        *,
        frame_mask: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """DDP-facing forward delegating directly to `forward_mae` for hook-based gradient sync."""
        return self.forward_mae(
            hand_1p,
            hand_2p,
            rhythm,
            mask_1p,
            mask_2p,
            frame_mask=frame_mask,
            token_mask=token_mask,
        )

    def forward_mae(
        self,
        hand_1p: torch.Tensor,
        hand_2p: torch.Tensor,
        rhythm: torch.Tensor,
        mask_1p: torch.Tensor,
        mask_2p: torch.Tensor,
        *,
        frame_mask: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass for Stage 1 Masked Span Reconstruction + separated loss terms."""
        seq = self.encode_sequences(
            hand_1p,
            hand_2p,
            rhythm,
            mask_1p=mask_1p,
            mask_2p=mask_2p,
            frame_mask=frame_mask,
            token_mask=token_mask,
        )
        pred_1p, pred_2p = self.decoder(seq["h_dp"], rhythm)
        losses = compute_mae_loss(
            pred_1p,
            pred_2p,
            hand_1p,
            hand_2p,
            mask_1p,
            mask_2p,
            frame_mask=frame_mask,
            onset_pos_weight=self.cfg.onset_pos_weight,
            hold_active_pos_weight=self.cfg.hold_active_pos_weight,
        )
        return {**seq, "pred_1p": pred_1p, "pred_2p": pred_2p, **losses}


def compute_mae_loss(
    pred_1p: torch.Tensor,
    pred_2p: torch.Tensor,
    target_1p: torch.Tensor,
    target_2p: torch.Tensor,
    mask_1p: torch.Tensor,
    mask_2p: torch.Tensor,
    *,
    frame_mask: torch.Tensor | None = None,
    onset_pos_weight: float = 12.0,
    hold_active_pos_weight: float = 2.0,
) -> dict[str, torch.Tensor]:
    """Compute Stage 1 multi-label reconstruction loss strictly on masked valid frames."""
    b, t_len, _ = pred_1p.shape
    pred = torch.stack([pred_1p, pred_2p], dim=2).view(b, t_len, 2, 8, LANE_CHANNELS)
    tgt = torch.stack([target_1p, target_2p], dim=2).view(b, t_len, 2, 8, LANE_CHANNELS)
    m = torch.stack([mask_1p.bool(), mask_2p.bool()], dim=2)  # (B, T, 2)
    if frame_mask is not None:
        m = m & frame_mask.bool().unsqueeze(-1)
    m_lane = m.unsqueeze(-1).expand(b, t_len, 2, 8)  # (B, T, 2, 8)

    zero = pred.sum() * 0.0
    if not m_lane.any():
        return {
            "loss": zero,
            "loss_onset": zero,
            "loss_hold_active": zero,
            "loss_hold_kind": zero,
            "loss_offset": zero,
        }

    # Sparse onset/endpoint channels: TAP (0), HOLD_START (1), HOLD_END (3).
    onset_idx = [0, 1, 3]
    p_onset = pred[..., onset_idx][m_lane]
    t_onset = tgt[..., onset_idx][m_lane]
    pw_onset = torch.tensor(onset_pos_weight, device=pred.device, dtype=pred.dtype)
    loss_onset = F.binary_cross_entropy_with_logits(p_onset, t_onset, pos_weight=pw_onset)

    # Continuous hold body channel: HOLD_ACTIVE (2).
    p_hact = pred[..., 2][m_lane]
    t_hact = tgt[..., 2][m_lane]
    pw_hact = torch.tensor(hold_active_pos_weight, device=pred.device, dtype=pred.dtype)
    loss_hold_active = F.binary_cross_entropy_with_logits(p_hact, t_hact, pos_weight=pw_hact)

    # Hold kind (4..7: CN, HCN, BSS, MSS) conditioned on ground-truth hold-active/endpoint cells.
    hold_any = (tgt[..., 1] > 0.5) | (tgt[..., 2] > 0.5) | (tgt[..., 3] > 0.5)
    kind_mask = m_lane & hold_any
    if kind_mask.any():
        p_kind = pred[..., 4:8][kind_mask]
        t_kind_probs = tgt[..., 4:8][kind_mask]
        # Multi-label BCE preserves coincident release+start frames that carry two kinds.
        loss_hold_kind = F.binary_cross_entropy_with_logits(p_kind, t_kind_probs)
    else:
        loss_hold_kind = zero

    # Sub-frame onset offset (8) conditioned on onset/endpoint cells.
    onset_any = (tgt[..., 0] > 0.5) | (tgt[..., 1] > 0.5) | (tgt[..., 3] > 0.5)
    off_mask = m_lane & onset_any
    if off_mask.any():
        p_off = torch.sigmoid(pred[..., 8][off_mask])
        t_off = tgt[..., 8][off_mask]
        loss_offset = F.smooth_l1_loss(p_off, t_off)
    else:
        loss_offset = zero

    loss = loss_onset + 0.5 * loss_hold_active + 0.3 * loss_hold_kind + 0.1 * loss_offset
    return {
        "loss": loss,
        "loss_onset": loss_onset,
        "loss_hold_active": loss_hold_active,
        "loss_hold_kind": loss_hold_kind,
        "loss_offset": loss_offset,
    }


def _masked_mean_max_pool(seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Pool `(B, L, D)` over valid tokens (`mask: (B, L)` bool) -> `(B, 2*D)`."""
    m = mask.bool().unsqueeze(-1)  # (B, L, 1)
    denom = m.sum(dim=1).clamp(min=1).to(seq.dtype)
    mean_p = (seq * m.to(seq.dtype)).sum(dim=1) / denom
    max_p = seq.masked_fill(~m, torch.finfo(seq.dtype).min).max(dim=1).values
    has_valid = m.any(dim=1)  # (B, 1)
    max_p = torch.where(has_valid, max_p, torch.zeros_like(max_p))
    return torch.cat([mean_p, max_p], dim=-1)


@torch.no_grad()
def encode_passages_raw_axes(
    model: DPChartEncoder,
    samples: list[TimeGridSample],
    *,
    device: torch.device | str = "cpu",
    include_explicit: bool = True,
    stack_both_1h: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    """Extract pre-L2-normalized multi-axis embeddings (`local_cnn`, `context_tr`, `explicit`).

    Two-hand `local_cnn` and `context_tr` are strictly 1P<->2P swap-symmetric,
    while the internal Transformer preserves side embeddings for future difficulty heads.
    When `stack_both_1h=True`, both canonical 1P and 2P hand vectors are stacked into
    `one_hand` (shape `(2*B, D)`) for `train`-set calibration fitting.
    """
    was_training = model.training
    model.eval()
    try:
        batch = pad_grid_batch(samples, multiple_of=TOKEN_STRIDE)
        h1 = torch.from_numpy(batch["hand_1p"]).to(device)
        h2 = torch.from_numpy(batch["hand_2p"]).to(device)
        rhy = torch.from_numpy(batch["rhythm"]).to(device)
        fmask = torch.from_numpy(batch["frame_mask"]).to(device)
        tmask = torch.from_numpy(batch["token_mask"]).to(device)

        seq_ab = model.encode_sequences(h1, h2, rhy, frame_mask=fmask, token_mask=tmask)
        seq_ba = model.encode_sequences(h2, h1, rhy, frame_mask=fmask, token_mask=tmask)

        p_1p = _masked_mean_max_pool(seq_ab["h_1p"], tmask)  # (B, 2*d_hand)
        p_2p = _masked_mean_max_pool(seq_ab["h_2p"], tmask)

        if stack_both_1h:
            one_hand_local = torch.cat([p_1p, p_2p], dim=0).cpu().numpy().astype(np.float32)
        else:
            # One-hand canonical readout (strictly from side 0 stem, independent of 2P).
            one_hand_local = p_1p.cpu().numpy().astype(np.float32)

        # Two-hand swap-symmetrized local readout: [mean(p1,p2), |p1-p2|].
        two_hand_local = torch.cat(
            [0.5 * (p_1p + p_2p), (p_1p - p_2p).abs()], dim=-1
        ).cpu().numpy().astype(np.float32)

        # Two-hand swap-symmetrized contextual Transformer readout.
        c_ab = F.normalize(_masked_mean_max_pool(seq_ab["h_dp"], tmask), dim=-1)
        c_ba = F.normalize(_masked_mean_max_pool(seq_ba["h_dp"], tmask), dim=-1)
        two_hand_ctx = (0.5 * (c_ab + c_ba)).cpu().numpy().astype(np.float32)

        out: dict[str, dict[str, np.ndarray]] = {
            "one_hand": {"local_cnn": one_hand_local},
            "two_hand": {
                "local_cnn": two_hand_local,
                "context_tr": two_hand_ctx,
            },
        }
        if include_explicit:
            h1_list: list[np.ndarray] = []
            h2_list: list[np.ndarray] = []
            for s in samples:
                d1, d2, d2h = hand_and_two_hand_descriptors(s)
                h1_list.append(d1)
                if stack_both_1h:
                    h1_list.append(d2)
                h2_list.append(d2h)
            out["one_hand"]["explicit"] = np.stack(h1_list, axis=0).astype(np.float32)
            out["two_hand"]["explicit"] = np.stack(h2_list, axis=0).astype(np.float32)
        return out
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def encode_passages_multi_axis(
    model: DPChartEncoder,
    samples: list[TimeGridSample],
    *,
    device: torch.device | str = "cpu",
    scaler_1h: DescriptorScaler | None = None,
    scaler_2h: DescriptorScaler | None = None,
    calibrator: AxisCenterCalibrator | None = None,
    include_explicit: bool = True,
) -> dict[str, dict[str, np.ndarray]]:
    """Extract L2-normalized multi-axis embeddings (`local_cnn`, `context_tr`, `explicit`).

    When `calibrator` is provided, learned axes are mean-centered with `train`-fitted
    vectors before L2 normalization, preserving exact 1P<->2P swap symmetry.
    """
    raw = encode_passages_raw_axes(
        model,
        samples,
        device=device,
        include_explicit=include_explicit,
        stack_both_1h=False,
    )
    if calibrator is not None:
        h1_local = calibrator.one_hand_local.transform(raw["one_hand"]["local_cnn"])
        h2_local = calibrator.two_hand_local.transform(raw["two_hand"]["local_cnn"])
        h2_ctx = calibrator.two_hand_context.transform(raw["two_hand"]["context_tr"])
    else:
        h1_local = l2_normalize(raw["one_hand"]["local_cnn"])
        h2_local = l2_normalize(raw["two_hand"]["local_cnn"])
        h2_ctx = l2_normalize(raw["two_hand"]["context_tr"])

    out: dict[str, dict[str, np.ndarray]] = {
        "one_hand": {"local_cnn": h1_local},
        "two_hand": {
            "local_cnn": h2_local,
            "context_tr": h2_ctx,
        },
    }
    if include_explicit:
        raw_1h = raw["one_hand"]["explicit"]
        raw_2h = raw["two_hand"]["explicit"]
        out["one_hand"]["explicit"] = (
            scaler_1h.transform(raw_1h) if scaler_1h is not None else l2_normalize(raw_1h)
        )
        out["two_hand"]["explicit"] = (
            scaler_2h.transform(raw_2h) if scaler_2h is not None else l2_normalize(raw_2h)
        )
    return out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_config_to_dict(cfg: ModelConfig) -> dict[str, Any]:
    return {
        "d_hand": cfg.d_hand,
        "d_model": cfg.d_model,
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "ffn_mult": cfg.ffn_mult,
        "dropout": cfg.dropout,
        "onset_pos_weight": cfg.onset_pos_weight,
        "hold_active_pos_weight": cfg.hold_active_pos_weight,
    }
