"""Swap-equivariant fusion of two canonical hand event streams in physical time."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from iidx_dp.corpus import HAND_LANES
from iidx_dp.dp_masking import DPInputs
from iidx_dp.hand_model import (
    HandBatch,
    HandModel,
    _HandTransformerBlock,
    collate_inputs,
)


@dataclass(frozen=True)
class DPBatch:
    """Each stream is padded independently to at least one event."""

    hand_1p: HandBatch
    hand_2p: HandBatch
    opp_hold_1p: Tensor  # (B, L1, 8) float32
    opp_hold_2p: Tensor  # (B, L2, 8) float32
    opp_hold_valid_1p: Tensor  # (B, L1) bool
    opp_hold_valid_2p: Tensor  # (B, L2) bool


def collate_dp_inputs(rows: list[DPInputs], device: str = "cpu") -> DPBatch:
    """Align opposite-hand occupancy to the query hand's padded length."""
    hand_1p = collate_inputs([r.hand_1p for r in rows], device)
    hand_2p = collate_inputs([r.hand_2p for r in rows], device)

    def pad_holds(
        hand: HandBatch, holds: list[np.ndarray], masks: list[np.ndarray]
    ) -> tuple[Tensor, Tensor]:
        occupancy = np.zeros((*hand.valid.shape, HAND_LANES), dtype=np.float32)
        valid = np.zeros(hand.valid.shape, dtype=bool)
        for i, (values, mask) in enumerate(zip(holds, masks)):
            occupancy[i, :len(values)] = values
            valid[i, :len(mask)] = mask
        return torch.as_tensor(occupancy, device=device), torch.as_tensor(valid, device=device)

    holds_1p, valid_1p = pad_holds(
        hand_1p, [r.opp_hold_1p for r in rows], [r.opp_hold_valid_1p for r in rows]
    )
    holds_2p, valid_2p = pad_holds(
        hand_2p, [r.opp_hold_2p for r in rows], [r.opp_hold_valid_2p for r in rows]
    )
    return DPBatch(hand_1p, hand_2p, holds_1p, holds_2p, valid_1p, valid_2p)


@dataclass(frozen=True)
class DPOutput:
    """Intermediate and final fused events with within-hand predictions."""

    mid_1p: Tensor  # (B, L1, d_model)
    mid_2p: Tensor  # (B, L2, d_model)
    h_1p: Tensor  # (B, L1, d_model)
    h_2p: Tensor  # (B, L2, d_model)
    tap_logits_1p: Tensor  # (B, L1, 8)
    tap_logits_2p: Tensor  # (B, L2, 8)
    gap_logits_1p: Tensor  # (B, L1 - 1)
    gap_logits_2p: Tensor  # (B, L2 - 1)


class _DPRelationalTimeBias(nn.Module):
    """Only same-hand pairs have a meaningful event-index difference."""

    def __init__(self, heads: int) -> None:
        super().__init__()
        self.order_proj = nn.Linear(3, heads, bias=False)
        self.time_proj = nn.Sequential(
            nn.Linear(4, heads * 2), nn.GELU(), nn.Linear(heads * 2, heads)
        )
        self.cross_proj = nn.Sequential(
            nn.Linear(7, heads * 2), nn.GELU(), nn.Linear(heads * 2, heads, bias=False)
        )
        self.cross_offset = nn.Parameter(torch.zeros(heads))

    def forward(self, hand_1p: HandBatch, hand_2p: HandBatch) -> Tensor:
        """Return (B, H, L1 + L2, L1 + L2) key-minus-query biases."""
        times = torch.cat((hand_1p.visible_times_ms, hand_2p.visible_times_ms), dim=1)
        visible = torch.cat((hand_1p.time_visible, hand_2p.time_visible), dim=1)
        idx = torch.arange(times.shape[1], device=times.device)
        side = idx >= hand_1p.valid.shape[1]
        same_hand = side[:, None] == side[None, :]
        # The concatenation offset cancels within either stream.
        diff = (idx[None, :] - idx[:, None]).to(times.dtype)
        order_feats = torch.stack(
            (torch.log1p(diff.abs()), diff > 0, diff < 0), dim=-1
        )

        pair_vis = visible[:, :, None] & visible[:, None, :]
        dt = (times[:, None, :] - times[:, :, None]).masked_fill(~pair_vis, 0.0)
        abs_dt = dt.abs()
        short = torch.log1p(abs_dt / 50.0)
        long = torch.log1p(abs_dt / 250.0)
        sign = dt.sign()
        time_feats = torch.stack((short, long, sign, pair_vis), dim=-1)
        cross_feats = torch.stack(
            (
                torch.log1p(abs_dt / 18.0),
                short,
                long,
                pair_vis & (abs_dt <= 18.0),
                pair_vis & (abs_dt < 1.0),
                sign,
                pair_vis,
            ),
            dim=-1,
        )
        same_bias = self.order_proj(order_feats) + self.time_proj(time_feats)
        cross_bias = self.cross_proj(cross_feats) + self.cross_offset
        bias = torch.where(same_hand[..., None], same_bias, cross_bias)
        return bias.permute(0, 3, 1, 2)


class DPFusionModel(nn.Module):
    """Shared H3 features and prediction heads with joint two-hand attention."""

    def __init__(
        self,
        hand_encoder: HandModel,
        *,
        d_model: int = 192,
        n_layers: int = 3,
        heads: int = 6,
        dropout: float = 0.1,
        freeze_hand_encoder: bool = True,
    ) -> None:
        super().__init__()
        if len(hand_encoder.blocks) < 2:
            raise ValueError("hand_encoder requires transformer_layers >= 2 for mid")
        if heads < 1 or d_model < 1 or d_model % heads != 0:
            raise ValueError("d_model must be a positive multiple of heads")
        if n_layers < 2:
            raise ValueError("fusion requires n_layers >= 2")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.hand_encoder = hand_encoder
        self.freeze_hand_encoder = freeze_hand_encoder
        if freeze_hand_encoder:
            self.hand_encoder.requires_grad_(False).eval()

        channels = hand_encoder.placement.in_features
        self.in_hand = nn.Linear(2 * channels, d_model)
        self.opp_hold_proj = nn.Linear(HAND_LANES, d_model, bias=False)
        nn.init.normal_(self.opp_hold_proj.weight, std=1.0 / math.sqrt(d_model))
        self.opp_valid_proj = nn.Linear(1, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.attn_bias = _DPRelationalTimeBias(heads)
        self.blocks = nn.ModuleList(
            _HandTransformerBlock(d_model, heads, dropout) for _ in range(n_layers)
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.tap_head = nn.Linear(d_model, HAND_LANES)
        self.gap_head = nn.Sequential(
            nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, 1)
        )

    def train(self, mode: bool = True) -> DPFusionModel:
        super().train(mode)
        if self.freeze_hand_encoder:
            self.hand_encoder.eval()
        return self

    def _project(self, hand: HandBatch, holds: Tensor, valid: Tensor) -> Tensor:
        if self.freeze_hand_encoder:
            self.hand_encoder.eval()
            with torch.no_grad():
                out = self.hand_encoder(hand)
        else:
            out = self.hand_encoder(hand)
        assert out.mid is not None
        known = valid.unsqueeze(-1)
        x = (
            self.in_hand(torch.cat((out.mid, out.context), dim=-1))
            + self.opp_hold_proj(holds.masked_fill(~known, 0.0))
            + self.opp_valid_proj(known.to(holds.dtype))
        )
        return self.in_norm(x).masked_fill(~hand.valid.unsqueeze(-1), 0.0)

    def _gaps(self, h: Tensor) -> Tensor:
        # Slicing a single slot produces a valid empty sequence of pairs.
        pairs = torch.cat((h[:, :-1], h[:, 1:]), dim=-1)
        return self.gap_head(pairs).squeeze(-1)

    def forward(self, batch: DPBatch) -> DPOutput:
        x_1p = self._project(batch.hand_1p, batch.opp_hold_1p, batch.opp_hold_valid_1p)
        x_2p = self._project(batch.hand_2p, batch.opp_hold_2p, batch.opp_hold_valid_2p)
        lengths = (x_1p.shape[1], x_2p.shape[1])
        x = torch.cat((x_1p, x_2p), dim=1)
        valid = torch.cat((batch.hand_1p.valid, batch.hand_2p.valid), dim=1)
        bias = self.attn_bias(batch.hand_1p, batch.hand_2p)
        for i, block in enumerate(self.blocks):
            x = block(x, valid, bias)
            if i == (len(self.blocks) - 1) // 2:
                mid_1p, mid_2p = x.split(lengths, dim=1)
        x = self.final_norm(x).masked_fill(~valid.unsqueeze(-1), 0.0)
        h_1p, h_2p = x.split(lengths, dim=1)
        return DPOutput(
            mid_1p, mid_2p, h_1p, h_2p,
            self.tap_head(h_1p), self.tap_head(h_2p),
            self._gaps(h_1p), self._gaps(h_2p),
        )


def load_frozen_h3(
    checkpoint_path: str | Path, device: str = "cpu"
) -> tuple[HandModel, dict]:
    """Restore the Stage 1 Run 8 backbone without loading optimizer state into it."""
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = state["config"]
    layers = int(config["transformer_layers"])
    if config["variant"] != "H3" or layers < 2:
        raise ValueError("expected an H3 checkpoint with intermediate features")
    model = HandModel(
        timing=True,
        transformer_layers=layers,
        dropout=float(config.get("dropout", 0.0)),
    )
    model.load_state_dict(state["model"])
    return model.to(device).requires_grad_(False).eval(), config
