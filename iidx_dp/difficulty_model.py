"""Stage B segment-local common difficulty scorer, pooling baseline, and multi-gauge loss.

Strict locality invariant:
- `SegmentLocalDifficultyScorer` processes each `ChartSegment` independently:
  neighbor mixing is masked to same-segment active sub-units only, and no global
  chart position or length enters `d_t`. Mutating any other segment leaves a
  segment's `d_t` bit-identical.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from iidx_dp.difficulty_schema import (
    EXPLICIT_DIFF_NAMES,
    InputMode,
    explicit_mirror_indices,
    resolve_explicit_selection,
    resolve_log1p_indices,
)
from iidx_dp.gauge_sim import (
    GAUGE_NAMES,
    DifferentiableGaugeSimulator,
    GaugeMetaBatch,
    GaugeSimOutput,
    gauge_update_mask,
)

DEFAULT_GAUGE_WEIGHTS: dict[str, float] = {
    "ec": 1.0,
    "hc": 1.0,
    "exh": 1.0,
    "zasa": 0.5,
}


@dataclass(frozen=True)
class SubUnitFeatureBatch:
    """Padded batch `(B, T, ...)` of train-scaled sub-unit inputs and metadata."""

    h_1p: Tensor  # (B, T, C_h) float32 (centered)
    h_2p: Tensor  # (B, T, C_h) float32 (centered)
    d_1p: Tensor  # (B, T, C_d) float32 (centered)
    d_2p: Tensor  # (B, T, C_d) float32 (centered)
    has_ev_1p: Tensor  # (B, T) bool
    has_ev_2p: Tensor  # (B, T) bool
    x_exp: Tensor  # (B, T, D_exp) float32 (standardized)
    segment_idx: Tensor  # (B, T) int64
    meta: GaugeMetaBatch

    def select_rows(self, idx: Tensor) -> SubUnitFeatureBatch:
        """Index a minibatch along dim 0 and trim padding to the batch max valid length."""
        val = self.meta.valid.index_select(0, idx)
        any_valid = val.any(dim=0)
        max_t = int(torch.nonzero(any_valid, as_tuple=False)[-1].item()) + 1 if bool(any_valid.any()) else 1
        meta = GaugeMetaBatch(
            n_judged=self.meta.n_judged.index_select(0, idx)[:, :max_t],
            duration_s=self.meta.duration_s.index_select(0, idx)[:, :max_t],
            hcn_lane_s=self.meta.hcn_lane_s.index_select(0, idx)[:, :max_t],
            is_rest=self.meta.is_rest.index_select(0, idx)[:, :max_t],
            valid=val[:, :max_t],
            chart_total_judged=self.meta.chart_total_judged.index_select(0, idx),
            slow_read_log=(
                self.meta.slow_read_log.index_select(0, idx)[:, :max_t]
                if self.meta.slow_read_log is not None
                else None
            ),
            no_rest_bpm_jump=(
                self.meta.no_rest_bpm_jump.index_select(0, idx)[:, :max_t]
                if self.meta.no_rest_bpm_jump is not None
                else None
            ),
        )
        return SubUnitFeatureBatch(
            h_1p=self.h_1p.index_select(0, idx)[:, :max_t],
            h_2p=self.h_2p.index_select(0, idx)[:, :max_t],
            d_1p=self.d_1p.index_select(0, idx)[:, :max_t],
            d_2p=self.d_2p.index_select(0, idx)[:, :max_t],
            has_ev_1p=self.has_ev_1p.index_select(0, idx)[:, :max_t],
            has_ev_2p=self.has_ev_2p.index_select(0, idx)[:, :max_t],
            x_exp=self.x_exp.index_select(0, idx)[:, :max_t],
            segment_idx=self.segment_idx.index_select(0, idx)[:, :max_t],
            meta=meta,
        )


@dataclass(frozen=True)
class FoldScaler:
    """Train-fold-only centering and scaling parameters."""

    h_mean: np.ndarray  # (C_h,) float32 — shared across 1P & 2P
    d_mean: np.ndarray  # (C_d,) float32 — shared across 1P & 2P
    exp_mean: np.ndarray  # (D_exp,) float32
    exp_std: np.ndarray  # (D_exp,) float32
    target_std: dict[str, float]  # ec, hc, exh, zasa, hc_ec, exh_hc
    explicit_names: tuple[str, ...]
    source_indices: tuple[int, ...]
    clip_z: float = 6.0
    log1p_indices: tuple[int, ...] = ()
    exp_std_floor: float = 1e-3

    @staticmethod
    def _transform_exp(x: np.ndarray, log1p_indices: tuple[int, ...]) -> np.ndarray:
        if not log1p_indices:
            return x.astype(np.float64, copy=False)
        out = x.astype(np.float64, copy=True)
        idx = list(log1p_indices)
        out[..., idx] = np.log1p(np.maximum(out[..., idx], 0.0))
        return out

    @classmethod
    def fit(
        cls,
        charts: list,
        *,
        explicit_names: tuple[str, ...],
        source_names: tuple[str, ...],
        clip_z: float = 6.0,
        log1p_names: tuple[str, ...] = (),
        exp_std_floor: float = 1e-3,
    ) -> FoldScaler:
        """Fit shared canonical-hand backbone means, explicit scalers, and target stds.

        Explicit features are selected by name from the cache's `source_names`
        and paired 1P/2P features share pooled `(mean, std)` while signed balance
        features stay zero-centered, so `1P <-> 2P` swaps remain exact after scaling.
        """
        if not (math.isfinite(exp_std_floor) and exp_std_floor > 0.0):
            raise ValueError("Invalid exp_std_floor")
        explicit_names = tuple(explicit_names)
        source_names = tuple(source_names)
        log1p_names = tuple(log1p_names)
        source_indices = resolve_explicit_selection(explicit_names, source_names)
        log1p_indices = resolve_log1p_indices(explicit_names, log1p_names)
        pair_indices, signed_indices = explicit_mirror_indices(explicit_names)

        h_rows: list[np.ndarray] = []
        d_rows: list[np.ndarray] = []
        exp_rows: list[np.ndarray] = []

        for ch in charts:
            active = ~ch.is_rest
            if not active.any():
                continue
            m1 = active & ch.has_ev_1p
            m2 = active & ch.has_ev_2p
            if m1.any():
                h_rows.append(ch.h_1p[m1])
                d_rows.append(ch.d_1p[m1])
            if m2.any():
                h_rows.append(ch.h_2p[m2])
                d_rows.append(ch.d_2p[m2])
            selected = ch.x_exp[:, source_indices]
            selected = selected.astype(np.float64, copy=False)
            selected = cls._transform_exp(selected, log1p_indices)
            exp_rows.append(selected[active])

        c_h = charts[0].h_1p.shape[1]
        c_d = charts[0].d_1p.shape[1]
        d_exp = len(explicit_names)

        h_mean = (
            np.concatenate(h_rows, axis=0).mean(axis=0).astype(np.float32)
            if h_rows
            else np.zeros(c_h, dtype=np.float32)
        )
        d_mean = (
            np.concatenate(d_rows, axis=0).mean(axis=0).astype(np.float32)
            if d_rows
            else np.zeros(c_d, dtype=np.float32)
        )
        if exp_rows:
            all_exp = np.concatenate(exp_rows, axis=0).astype(np.float64, copy=False)
            exp_mean = all_exp.mean(axis=0)
            exp_std = all_exp.std(axis=0)
            for a, b in pair_indices:
                pooled = np.concatenate((all_exp[:, a], all_exp[:, b]), axis=0)
                pm = float(pooled.mean())
                ps = float(pooled.std())
                exp_mean[a] = pm
                exp_mean[b] = pm
                exp_std[a] = ps
                exp_std[b] = ps
            for idx in signed_indices:
                exp_mean[idx] = 0.0
                exp_std[idx] = float(np.sqrt(np.mean(all_exp[:, idx] ** 2)))
            exp_std = np.maximum(exp_std, exp_std_floor)
            exp_mean = exp_mean.astype(np.float32)
            exp_std = exp_std.astype(np.float32)
        else:
            exp_mean = np.zeros(d_exp, dtype=np.float32)
            exp_std = np.full(
                d_exp, max(1.0, float(exp_std_floor)), dtype=np.float32
            )

        def _safe_std(vals: list[float], floor: float = 0.1) -> float:
            arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
            if len(arr) < 2:
                return 1.0
            return float(max(arr.std(), floor))

        target_std = {
            g: _safe_std([ch.labels.get(g, float("nan")) for ch in charts])
            for g in GAUGE_NAMES
        }
        hc_ec = [
            ch.labels["hc"] - ch.labels["ec"]
            for ch in charts
            if np.isfinite(ch.labels.get("hc", float("nan")))
            and np.isfinite(ch.labels.get("ec", float("nan")))
        ]
        exh_hc = [
            ch.labels["exh"] - ch.labels["hc"]
            for ch in charts
            if np.isfinite(ch.labels.get("exh", float("nan")))
            and np.isfinite(ch.labels.get("hc", float("nan")))
        ]
        target_std["hc_ec"] = _safe_std(hc_ec)
        target_std["exh_hc"] = _safe_std(exh_hc)
        return cls(
            h_mean=h_mean,
            d_mean=d_mean,
            exp_mean=exp_mean,
            exp_std=exp_std,
            target_std=target_std,
            explicit_names=explicit_names,
            source_indices=source_indices,
            clip_z=clip_z,
            log1p_indices=log1p_indices,
            exp_std_floor=float(exp_std_floor),
        )

    def collate(
        self,
        charts: list,
        *,
        device: str | torch.device = "cpu",
        collapse_to_segments: bool = False,
    ) -> tuple[SubUnitFeatureBatch, dict[str, Tensor], dict[str, Tensor]]:
        """Pad and scale a batch of `ChartDifficultyCache` objects.

        If `collapse_to_segments=True` (Ablation A1), merges all sub-units of each
        `ChartSegment` into a single row before scoring and simulation.
        """
        prepared = [
            _collapse_chart_to_segments(ch) if collapse_to_segments else ch
            for ch in charts
        ]
        bsz = len(prepared)
        max_t = max(len(ch.n_judged) for ch in prepared)
        c_h = prepared[0].h_1p.shape[1]
        c_d = prepared[0].d_1p.shape[1]
        d_exp = len(self.explicit_names)

        def _has_complete_soflan(ch) -> bool:
            slow = getattr(ch, "slow_read_log", None)
            jump = getattr(ch, "no_rest_bpm_jump", None)
            has_meta = getattr(
                ch,
                "has_soflan_meta",
                slow is not None and jump is not None,
            )
            return bool(has_meta) and slow is not None and jump is not None

        soflan_complete = all(_has_complete_soflan(ch) for ch in prepared)

        h_1p = np.zeros((bsz, max_t, c_h), dtype=np.float32)
        h_2p = np.zeros((bsz, max_t, c_h), dtype=np.float32)
        d_1p = np.zeros((bsz, max_t, c_d), dtype=np.float32)
        d_2p = np.zeros((bsz, max_t, c_d), dtype=np.float32)
        has_1p = np.zeros((bsz, max_t), dtype=bool)
        has_2p = np.zeros((bsz, max_t), dtype=bool)
        x_exp = np.zeros((bsz, max_t, d_exp), dtype=np.float32)
        seg_idx = np.full((bsz, max_t), -1, dtype=np.int64)
        n_judged = np.zeros((bsz, max_t), dtype=np.float32)
        duration_s = np.ones((bsz, max_t), dtype=np.float32)
        hcn_lane_s = np.zeros((bsz, max_t), dtype=np.float32)
        is_rest = np.ones((bsz, max_t), dtype=bool)
        valid = np.zeros((bsz, max_t), dtype=bool)
        total_j = np.zeros((bsz,), dtype=np.float32)
        slow_read = (
            np.zeros((bsz, max_t), dtype=np.float32) if soflan_complete else None
        )
        no_rest_jump = (
            np.zeros((bsz, max_t), dtype=np.float32) if soflan_complete else None
        )

        for i, ch in enumerate(prepared):
            t = len(ch.n_judged)
            m1 = ch.has_ev_1p
            m2 = ch.has_ev_2p
            if m1.any():
                h_1p[i, :t][m1] = ch.h_1p[m1] - self.h_mean
                d_1p[i, :t][m1] = ch.d_1p[m1] - self.d_mean
            if m2.any():
                h_2p[i, :t][m2] = ch.h_2p[m2] - self.h_mean
                d_2p[i, :t][m2] = ch.d_2p[m2] - self.d_mean
            has_1p[i, :t] = m1
            has_2p[i, :t] = m2
            raw_e = self._transform_exp(
                ch.x_exp[:, self.source_indices], self.log1p_indices
            )
            z_e = np.clip((raw_e - self.exp_mean) / self.exp_std, -self.clip_z, self.clip_z).astype(np.float32)
            z_e[ch.is_rest] = 0.0
            x_exp[i, :t] = z_e
            seg_idx[i, :t] = ch.subunit_segment_idx
            n_judged[i, :t] = ch.n_judged
            duration_s[i, :t] = np.maximum(ch.duration_s, 1e-3)
            hcn_lane_s[i, :t] = ch.hcn_lane_s
            is_rest[i, :t] = ch.is_rest
            valid[i, :t] = True
            total_j[i] = max(float(ch.chart_total_judged), 1.0)
            if soflan_complete:
                assert slow_read is not None and no_rest_jump is not None
                sr = np.asarray(ch.slow_read_log, dtype=np.float32).copy()
                nrj = np.asarray(ch.no_rest_bpm_jump, dtype=np.float32).copy()
                sr[ch.is_rest] = 0.0
                nrj[ch.is_rest] = 0.0
                slow_read[i, :t] = sr
                no_rest_jump[i, :t] = nrj

        meta = GaugeMetaBatch(
            n_judged=torch.as_tensor(n_judged, device=device),
            duration_s=torch.as_tensor(duration_s, device=device),
            hcn_lane_s=torch.as_tensor(hcn_lane_s, device=device),
            is_rest=torch.as_tensor(is_rest, device=device),
            valid=torch.as_tensor(valid, device=device),
            chart_total_judged=torch.as_tensor(total_j, device=device),
            slow_read_log=(
                torch.as_tensor(slow_read, device=device)
                if slow_read is not None
                else None
            ),
            no_rest_bpm_jump=(
                torch.as_tensor(no_rest_jump, device=device)
                if no_rest_jump is not None
                else None
            ),
        )
        batch = SubUnitFeatureBatch(
            h_1p=torch.as_tensor(h_1p, device=device),
            h_2p=torch.as_tensor(h_2p, device=device),
            d_1p=torch.as_tensor(d_1p, device=device),
            d_2p=torch.as_tensor(d_2p, device=device),
            has_ev_1p=torch.as_tensor(has_1p, device=device),
            has_ev_2p=torch.as_tensor(has_2p, device=device),
            x_exp=torch.as_tensor(x_exp, device=device),
            segment_idx=torch.as_tensor(seg_idx, device=device),
            meta=meta,
        )

        targets: dict[str, Tensor] = {}
        masks: dict[str, Tensor] = {}
        for g in GAUGE_NAMES:
            vals = np.array([ch.labels.get(g, np.nan) for ch in prepared], dtype=np.float32)
            ok = np.isfinite(vals)
            targets[g] = torch.as_tensor(np.where(ok, vals, 0.0), device=device)
            masks[g] = torch.as_tensor(ok, device=device)
        return batch, targets, masks


@dataclass(frozen=True)
class _CollapsedChart:
    """Lightweight view collapsing sub-units to 1 row per `ChartSegment` (Ablation A1)."""

    h_1p: np.ndarray
    h_2p: np.ndarray
    d_1p: np.ndarray
    d_2p: np.ndarray
    has_ev_1p: np.ndarray
    has_ev_2p: np.ndarray
    x_exp: np.ndarray
    subunit_segment_idx: np.ndarray
    n_judged: np.ndarray
    duration_s: np.ndarray
    hcn_lane_s: np.ndarray
    is_rest: np.ndarray
    chart_total_judged: float
    labels: dict[str, float]


def _collapse_chart_to_segments(ch) -> _CollapsedChart:
    """Average sub-unit features within each `ChartSegment` for peak-dilution ablation."""
    uniq_segs = np.unique(ch.subunit_segment_idx)
    n_seg = len(uniq_segs)
    c_h = ch.h_1p.shape[1]
    c_d = ch.d_1p.shape[1]
    d_exp = ch.x_exp.shape[1]

    h1 = np.zeros((n_seg, c_h), dtype=np.float32)
    h2 = np.zeros((n_seg, c_h), dtype=np.float32)
    d1 = np.zeros((n_seg, c_d), dtype=np.float32)
    d2 = np.zeros((n_seg, c_d), dtype=np.float32)
    has1 = np.zeros((n_seg,), dtype=bool)
    has2 = np.zeros((n_seg,), dtype=bool)
    x_exp = np.zeros((n_seg, d_exp), dtype=np.float32)
    n_j = np.zeros((n_seg,), dtype=np.float32)
    dur = np.zeros((n_seg,), dtype=np.float32)
    hcn = np.zeros((n_seg,), dtype=np.float32)
    rest = np.zeros((n_seg,), dtype=bool)

    for k, s_id in enumerate(uniq_segs):
        mask = ch.subunit_segment_idx == s_id
        w = np.maximum(ch.duration_s[mask], 1e-3)
        w = w / w.sum()
        n_j[k] = float(ch.n_judged[mask].sum())
        dur[k] = float(ch.duration_s[mask].sum())
        hcn[k] = float(ch.hcn_lane_s[mask].sum())
        rest[k] = bool(ch.is_rest[mask].all())
        x_exp[k] = (ch.x_exp[mask] * w[:, None]).sum(axis=0)
        m1 = mask & ch.has_ev_1p
        m2 = mask & ch.has_ev_2p
        if m1.any():
            has1[k] = True
            h1[k] = ch.h_1p[m1].mean(axis=0)
            d1[k] = ch.d_1p[m1].mean(axis=0)
        if m2.any():
            has2[k] = True
            h2[k] = ch.h_2p[m2].mean(axis=0)
            d2[k] = ch.d_2p[m2].mean(axis=0)

    return _CollapsedChart(
        h_1p=h1,
        h_2p=h2,
        d_1p=d1,
        d_2p=d2,
        has_ev_1p=has1,
        has_ev_2p=has2,
        x_exp=x_exp,
        subunit_segment_idx=uniq_segs.astype(np.int32),
        n_judged=n_j,
        duration_s=dur,
        hcn_lane_s=hcn,
        is_rest=rest,
        chart_total_judged=float(ch.chart_total_judged),
        labels=ch.labels,
    )


def _symmetrize_explicit(
    x_exp: Tensor, pair_indices: tuple[tuple[int, int], ...], signed_indices: tuple[int, ...]
) -> Tensor:
    """Symmetrize explicit 1P/2P feature pairs for the mirror-invariant ablation."""
    out = x_exp.clone()
    for a, b in pair_indices:
        avg = 0.5 * (x_exp[..., a] + x_exp[..., b])
        diff = torch.abs(x_exp[..., a] - x_exp[..., b])
        out[..., a] = avg
        out[..., b] = diff
    for idx in signed_indices:
        out[..., idx] = 0.0
    return out


class SegmentLocalDifficultyScorer(nn.Module):
    """Segment-local sub-unit scorer outputting intrinsic scalar difficulty `d_t`."""

    def __init__(
        self,
        *,
        c_hand: int = 128,
        c_dp: int = 384,
        d_exp: int,
        bottleneck_dim: int = 32,
        hidden_dim: int = 64,
        dropout: float = 0.20,
        init_bias: float = 8.0,
        input_mode: InputMode = "full",
        explicit_pair_indices: tuple[tuple[int, int], ...] = (),
        explicit_signed_indices: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        if input_mode not in ("full", "explicit_only", "mirror_invariant"):
            raise ValueError(f"Unknown input_mode {input_mode!r}")
        self.input_mode = input_mode
        self.explicit_pair_indices = explicit_pair_indices
        self.explicit_signed_indices = explicit_signed_indices

        if input_mode != "explicit_only":
            # Weight-shared per-hand bottleneck across 1P and 2P.
            self.hand_proj = nn.Linear(c_hand, bottleneck_dim)
            self.dp_proj = nn.Linear(c_dp, bottleneck_dim)
            self.side_norm = nn.LayerNorm(bottleneck_dim)
            self.sym_proj = nn.Linear(2 * bottleneck_dim, hidden_dim)
            if input_mode == "full":
                # Separate projection so optimizer can apply stronger weight decay to handedness.
                self.handedness_proj = nn.Linear(bottleneck_dim, hidden_dim, bias=False)
            else:
                self.handedness_proj = None
        else:
            self.hand_proj = None
            self.dp_proj = None
            self.side_norm = None
            self.sym_proj = None
            self.handedness_proj = None

        self.exp_proj = nn.Linear(d_exp, hidden_dim)
        self.in_norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

        # Strictly intra-segment 3-tap context mixing (prev, self, next within same segment).
        self.ctx_prev = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.ctx_self = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.ctx_next = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.ctx_norm = nn.LayerNorm(hidden_dim)

        # 2-layer residual MLP -> scalar d_t anchored near DP12 center.
        self.mlp_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.mlp_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.mlp_norm = nn.LayerNorm(hidden_dim)
        self.out_head = nn.Linear(hidden_dim, 1)
        nn.init.constant_(self.out_head.bias, float(init_bias))

    def _encode_side(self, h: Tensor, d: Tensor, has_ev: Tensor) -> Tensor:
        assert self.hand_proj is not None and self.dp_proj is not None and self.side_norm is not None
        u = self.side_norm(self.hand_proj(h) + self.dp_proj(d))
        return u * has_ev.to(dtype=u.dtype).unsqueeze(-1)

    def forward(self, batch: SubUnitFeatureBatch) -> Tensor:
        if batch.x_exp.shape[1] == 0:
            return batch.x_exp.new_zeros((batch.x_exp.shape[0], 0))
        x_exp = batch.x_exp
        if self.input_mode == "mirror_invariant":
            x_exp = _symmetrize_explicit(
                x_exp, self.explicit_pair_indices, self.explicit_signed_indices
            )

        z = self.exp_proj(x_exp)
        if self.input_mode != "explicit_only":
            assert self.sym_proj is not None
            u1 = self._encode_side(batch.h_1p, batch.d_1p, batch.has_ev_1p)
            u2 = self._encode_side(batch.h_2p, batch.d_2p, batch.has_ev_2p)
            z_sym = torch.cat((0.5 * (u1 + u2), torch.abs(u1 - u2)), dim=-1)
            z = z + self.sym_proj(z_sym)
            if self.handedness_proj is not None:
                z = z + self.handedness_proj(0.5 * (u1 - u2))

        z = self.drop(F.gelu(self.in_norm(z)))
        active = batch.meta.valid & (~batch.meta.is_rest)
        seg = batch.segment_idx

        # Zero-padded intra-segment neighbor shifts (never crosses segment boundaries).
        bsz, steps, hdim = z.shape
        zero_pad = torch.zeros((bsz, 1, hdim), dtype=z.dtype, device=z.device)
        z_prev = torch.cat((zero_pad, z[:, :-1, :]), dim=1)
        z_next = torch.cat((z[:, 1:, :], zero_pad), dim=1)

        same_prev = torch.zeros((bsz, steps), dtype=torch.bool, device=z.device)
        same_next = torch.zeros((bsz, steps), dtype=torch.bool, device=z.device)
        if steps > 1:
            same_prev[:, 1:] = (seg[:, 1:] == seg[:, :-1]) & active[:, :-1] & active[:, 1:]
            same_next[:, :-1] = (seg[:, :-1] == seg[:, 1:]) & active[:, 1:] & active[:, :-1]

        ctx = (
            self.ctx_self(z)
            + self.ctx_prev(z_prev) * same_prev.to(dtype=z.dtype).unsqueeze(-1)
            + self.ctx_next(z_next) * same_next.to(dtype=z.dtype).unsqueeze(-1)
        )
        h = z + self.drop(F.gelu(self.ctx_norm(ctx)))
        h = h + self.drop(self.mlp_fc2(self.drop(F.gelu(self.mlp_fc1(self.mlp_norm(h))))))
        d_t = self.out_head(h).squeeze(-1)
        return torch.where(active, d_t, torch.zeros_like(d_t))


class SegmentedDifficultySystem(nn.Module):
    """End-to-end Stage B scorer + Stage C differentiable gauge simulator."""

    def __init__(
        self,
        scorer: SegmentLocalDifficultyScorer,
        simulator: DifferentiableGaugeSimulator,
    ) -> None:
        super().__init__()
        self.scorer = scorer
        self.simulator = simulator

    def forward(
        self, batch: SubUnitFeatureBatch, *, return_trajectories: bool = False
    ) -> tuple[Tensor, GaugeSimOutput]:
        d_t = self.scorer(batch)
        sim_out = self.simulator(d_t, batch.meta, return_trajectories=return_trajectories)
        return d_t, sim_out

    def calibration_reg_loss(self) -> Tensor:
        return self.simulator.calibration_reg_loss()


class AnalyticalPoolingBaseline(nn.Module):
    """Baseline B2: same Stage B scorer, replacing Stage C simulator with non-stateful pooling."""

    def __init__(self, scorer: SegmentLocalDifficultyScorer) -> None:
        super().__init__()
        self.scorer = scorer
        # 10 chart summary statistics -> 4 gauge linear heads.
        self.heads = nn.ModuleDict({g: nn.Linear(10, 1) for g in GAUGE_NAMES})
        init_biases = {"ec": 5.2, "hc": 8.1, "exh": 11.1, "zasa": 12.25}
        for g, head in self.heads.items():
            nn.init.constant_(head.bias, init_biases[g])

    def forward(
        self, batch: SubUnitFeatureBatch, *, return_trajectories: bool = False
    ) -> tuple[Tensor, GaugeSimOutput]:
        d_t = self.scorer(batch)
        meta = batch.meta
        update_mask = gauge_update_mask(meta)
        has_gauge_updates = update_mask.any(dim=1)
        if batch.x_exp.shape[1] == 0:
            feats = d_t.new_zeros((d_t.shape[0], 10))
            pred = {g: self.heads[g](feats).squeeze(-1) for g in GAUGE_NAMES}
            s_star = {"ec": pred["ec"], "nc": pred["zasa"], "hc": pred["hc"], "exh": pred["exh"]}
            out = GaugeSimOutput(
                d_eff=d_t,
                fatigue=torch.zeros_like(d_t),
                s_star=s_star,
                pred=pred,
                has_gauge_updates=has_gauge_updates,
                trajectories=None,
            )
            return d_t, out

        nj = torch.where(update_mask, meta.n_judged, torch.zeros_like(d_t))
        total_nj = nj.sum(dim=1).clamp(min=1.0)
        w = nj / total_nj[:, None]

        # Global mean and multi-temperature LogSumExp peaks.
        mean_all = (w * d_t).sum(dim=1)
        d_mask = torch.where(update_mask, d_t, torch.full_like(d_t, -1e4))
        lse_05 = 0.5 * torch.logsumexp(d_mask / 0.5, dim=1)
        lse_15 = 1.5 * torch.logsumexp(d_mask / 1.5, dim=1)
        lse_40 = 4.0 * torch.logsumexp(d_mask / 4.0, dim=1)

        # Tail (last 25% of judged notes) mean vs. early/mid (first 75%) peak.
        cum_frac = torch.cumsum(nj, dim=1) / total_nj[:, None]
        tail_mask = update_mask & (cum_frac > 0.75)
        tail_nj = torch.where(tail_mask, nj, torch.zeros_like(nj))
        tail_has = tail_nj.sum(dim=1) > 0.5
        tail_mean = torch.where(
            tail_has,
            (tail_nj * d_t).sum(dim=1) / tail_nj.sum(dim=1).clamp(min=1.0),
            mean_all,
        )
        early_mask = update_mask & (cum_frac <= 0.75)
        early_has = early_mask.any(dim=1)
        d_early = torch.where(early_mask, d_t, torch.full_like(d_t, -1e4))
        early_peak = torch.where(early_has, 1.0 * torch.logsumexp(d_early, dim=1), lse_15)

        # HCN exposure summaries and total note count.
        hcn = torch.where(update_mask, meta.hcn_lane_s, torch.zeros_like(d_t))
        hcn_sum = hcn.sum(dim=1)
        hcn_log = torch.log1p(hcn_sum)
        hcn_weighted_d = (hcn * d_t).sum(dim=1) / hcn_sum.clamp(min=1.0)
        total_log = torch.log1p(meta.chart_total_judged)
        std_d = torch.sqrt(((w * (d_t - mean_all[:, None]) ** 2).sum(dim=1)).clamp(min=1e-6))

        feats = torch.stack(
            (mean_all, lse_05, lse_15, lse_40, tail_mean, early_peak, hcn_log, hcn_weighted_d, total_log, std_d),
            dim=1,
        )
        feats = torch.where(has_gauge_updates[:, None], feats, torch.zeros_like(feats))
        pred = {g: self.heads[g](feats).squeeze(-1) for g in GAUGE_NAMES}
        s_star = {"ec": pred["ec"], "nc": pred["zasa"], "hc": pred["hc"], "exh": pred["exh"]}
        out = GaugeSimOutput(
            d_eff=d_t,
            fatigue=torch.zeros_like(d_t),
            s_star=s_star,
            pred=pred,
            has_gauge_updates=has_gauge_updates,
            trajectories=None,
        )
        return d_t, out

    def calibration_reg_loss(self) -> Tensor:
        return torch.zeros((), device=next(self.parameters()).device)


def rollup_segment_difficulties(
    d_t: np.ndarray,
    n_judged: np.ndarray,
    segment_idx: np.ndarray,
    is_rest: np.ndarray,
    n_segments: int,
) -> list[dict[str, float | bool | int]]:
    """Roll up sub-unit difficulties `d_t` to human-readable per-segment summaries."""
    rows: list[dict[str, float | bool | int]] = []
    for k in range(n_segments):
        mask = segment_idx == k
        if not mask.any() or bool(is_rest[mask].all()):
            rows.append(
                {
                    "segment_index": k,
                    "is_rest": True,
                    "d_mean": float("nan"),
                    "d_peak": float("nan"),
                    "d_p90": float("nan"),
                }
            )
            continue
        act = mask & (~is_rest)
        vals = d_t[act].astype(np.float64)
        weights = np.maximum(n_judged[act].astype(np.float64), 1.0)
        d_mean = float(np.sum(weights * vals) / np.sum(weights))
        d_peak = float(np.max(vals))
        order = np.argsort(vals)
        cdf = np.cumsum(weights[order]) / np.sum(weights)
        p90_idx = int(np.searchsorted(cdf, 0.90, side="left"))
        d_p90 = float(vals[order[min(p90_idx, len(vals) - 1)]])
        rows.append(
            {
                "segment_index": k,
                "is_rest": False,
                "d_mean": d_mean,
                "d_peak": d_peak,
                "d_p90": d_p90,
            }
        )
    return rows


def multi_gauge_loss(
    pred: dict[str, Tensor],
    targets: dict[str, Tensor],
    masks: dict[str, Tensor],
    target_std: dict[str, float],
    *,
    cal_reg: Tensor | None = None,
    has_gauge_updates: Tensor | None = None,
    gauge_weights: dict[str, float] = DEFAULT_GAUGE_WEIGHTS,
    huber_delta: float = 0.5,
    lambda_gap: float = 0.25,
    lambda_cal: float = 0.005,
) -> tuple[Tensor, dict[str, float]]:
    """Scale-balanced masked Huber loss + cross-gauge gap loss + calibration anchor."""
    device = pred["hc"].device
    loss_reg = torch.zeros((), device=device)
    parts: dict[str, float] = {}

    effective_masks = masks
    if has_gauge_updates is not None:
        effective_masks = {g: masks[g] & has_gauge_updates for g in GAUGE_NAMES}

    for g in GAUGE_NAMES:
        m = effective_masks[g]
        if not bool(m.any()):
            parts[f"loss_{g}"] = 0.0
            continue
        std = max(float(target_std[g]), 1e-3)
        diff = (pred[g][m] - targets[g][m]) / std
        lg = F.huber_loss(diff, torch.zeros_like(diff), reduction="mean", delta=huber_delta)
        loss_reg = loss_reg + float(gauge_weights[g]) * lg
        parts[f"loss_{g}"] = float(lg.detach().item())

    loss_gap = torch.zeros((), device=device)
    for g_hi, g_lo, key in (("hc", "ec", "hc_ec"), ("exh", "hc", "exh_hc")):
        m = effective_masks[g_hi] & effective_masks[g_lo]
        if bool(m.any()):
            std = max(float(target_std[key]), 1e-3)
            gap_err = ((pred[g_hi][m] - pred[g_lo][m]) - (targets[g_hi][m] - targets[g_lo][m])) / std
            loss_gap = loss_gap + F.huber_loss(
                gap_err, torch.zeros_like(gap_err), reduction="mean", delta=huber_delta
            )

    loss_cal = cal_reg if cal_reg is not None else torch.zeros((), device=device)
    total = loss_reg + float(lambda_gap) * loss_gap + float(lambda_cal) * loss_cal
    parts["loss_reg"] = float(loss_reg.detach().item())
    parts["loss_gap"] = float(loss_gap.detach().item())
    parts["loss_cal"] = float(loss_cal.detach().item())
    parts["loss_total"] = float(total.detach().item())
    return total, parts
