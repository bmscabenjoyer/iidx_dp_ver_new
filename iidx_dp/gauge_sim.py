"""Differentiable critical-skill IIDX DP gauge simulator and scale calibration.

Aggregates an ordered sub-unit common difficulty sequence `d_t` alongside
unstandardized physical metadata (`n_judged`, `duration_s`, `hcn_lane_s`,
`is_rest`, `chart_total_judged`) into per-gauge critical skill thresholds `s*_g`
and calibrated ratings (`ec`, `hc`, `exh`, `zasa`).

Key mathematical invariants:
- Stamina/fatigue state `F_t >= 0` is independent of candidate player skill `s`,
  preserving strict monotonicity of every gauge margin `m_g(s)` in `s`.
- HARD 30% low-life relief uses a smooth piecewise-exact integral whose
  derivatives w.r.t. both gauge state `G` and raw step delta lie in `[rho_low, 1]`.
- Critical skills `s*_g` are solved by vectorized bisection under `no_grad` and
  differentiated in O(1) memory via a 1-step Implicit Function Theorem update.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import torch
from torch import Tensor, nn
import torch.nn.functional as F

GAUGE_NAMES: tuple[str, ...] = ("ec", "hc", "exh", "zasa")
SIM_GAUGE_NAMES: tuple[str, ...] = ("ec", "nc", "hc", "exh")


@dataclass(frozen=True)
class GaugeMetaBatch:
    """Padded batch of unstandardized physical metadata per sub-unit `(B, T)`."""

    n_judged: Tensor  # (B, T) float32/64 >= 0
    duration_s: Tensor  # (B, T) float32/64 > 0 on valid steps
    hcn_lane_s: Tensor  # (B, T) float32/64 >= 0
    is_rest: Tensor  # (B, T) bool
    valid: Tensor  # (B, T) bool
    chart_total_judged: Tensor  # (B,) float32/64 > 0
    slow_read_log: Tensor | None = None  # (B, T) float32 >= 0: log(bpm_max / eff_bpm)
    no_rest_bpm_jump: Tensor | None = None  # (B, T) float32 >= 0: no-rest |Δlog BPM| >= 0.25


@dataclass(frozen=True)
class GaugeSimOutput:
    """Outputs of `DifferentiableGaugeSimulator`."""

    d_eff: Tensor  # (B, T)
    fatigue: Tensor  # (B, T)
    s_star: dict[str, Tensor]  # keys: ec, nc, hc, exh -> (B,)
    pred: dict[str, Tensor]  # keys: ec, hc, exh, zasa -> (B,)
    has_gauge_updates: Tensor  # (B,) bool: rows with at least one gauge-updating unit
    trajectories: dict[str, Tensor] | None = None  # optional (B, T) at s*_g


def gauge_update_mask(meta: GaugeMetaBatch) -> Tensor:
    """Mark active units that actually simulate a gauge update."""
    active = meta.valid & (~meta.is_rest)
    return active & ((meta.n_judged > 0) | (meta.hcn_lane_s > 0))


def _inv_softplus(y: float) -> float:
    if y <= 0.0:
        raise ValueError(f"inv_softplus requires y > 0, got {y}")
    if y > 20.0:
        return y
    return math.log(math.expm1(y))


def _soft_min(x: Tensor, c: float, beta: float) -> Tensor:
    return c - F.softplus(c - x, beta=beta)


def _soft_max(x: Tensor, c: float, beta: float) -> Tensor:
    return c + F.softplus(x - c, beta=beta)


def _soft_clamp(x: Tensor, lo: float, hi: float, beta: float) -> Tensor:
    return _soft_min(_soft_max(x, lo, beta), hi, beta)


def _groove_scan(
    delta: Tensor, active: Tensor, clamp_beta: float, *, return_traj: bool = True
) -> tuple[Tensor, Tensor | None]:
    bsz, steps = delta.shape
    g = torch.full((bsz,), 22.0, dtype=delta.dtype, device=delta.device)
    if steps == 0:
        return g, (delta.new_empty((bsz, 0)) if return_traj else None)
    traj_list: list[Tensor] | None = [] if return_traj else None
    for t in range(steps):
        x = g + delta[:, t]
        x = 2.0 + F.softplus(x - 2.0, beta=clamp_beta)
        g_cand = 100.0 - F.softplus(100.0 - x, beta=clamp_beta)
        g = torch.where(active[:, t], g_cand, g)
        if traj_list is not None:
            traj_list.append(g)
    return g, (torch.stack(traj_list, dim=1) if traj_list is not None else None)


def _survival_scan(
    delta: Tensor, active: Tensor, rho_low: Tensor, clamp_beta: float
) -> Tensor:
    bsz, steps = delta.shape
    g = torch.full((bsz,), 100.0, dtype=delta.dtype, device=delta.device)
    if steps == 0:
        return delta.new_empty((bsz, 0))
    traj_list: list[Tensor] = []
    one_minus_rho = 1.0 - rho_low
    for t in range(steps):
        d = delta[:, t]
        neg_drain = F.relu(-d)
        d30 = F.softplus(g - 30.0, beta=4.0)
        below30 = F.softplus(neg_drain - d30, beta=4.0) - F.softplus(-d30, beta=4.0)
        g_step = g + d + one_minus_rho * below30
        g_cand = 100.0 - F.softplus(100.0 - g_step, beta=clamp_beta)
        g = torch.where(active[:, t], g_cand, g)
        traj_list.append(g)
    return torch.stack(traj_list, dim=1)


def _survival_margin_from_trajectory(
    trajectory: Tensor, update_mask: Tensor, tau: float
) -> Tensor:
    """Soft-min survival margin over gauge-updating trajectory positions."""
    if not math.isfinite(tau) or tau <= 0.0:
        raise ValueError("softmin_tau must be finite and positive")
    if trajectory.shape[1] == 0:
        return torch.full(
            (trajectory.shape[0],), 100.0, dtype=trajectory.dtype, device=trajectory.device
        )
    has_update = update_mask.any(dim=1)
    # Give update-free rows a safe dummy position at index 0 so logsumexp never
    # sees an all-masked row and cannot emit NaN gradients through -inf entries.
    col0_dummy = torch.zeros_like(update_mask)
    col0_dummy[:, 0] = ~has_update
    eff_mask = update_mask | col0_dummy
    eff_traj = torch.where(col0_dummy, torch.full_like(trajectory, 100.0), trajectory)
    neg_g_over_tau = torch.where(
        eff_mask, -eff_traj / tau, torch.full_like(eff_traj, float("-inf"))
    )
    m = -tau * torch.logsumexp(neg_g_over_tau, dim=1)
    return torch.where(has_update, m, torch.full_like(m, 100.0))


def hc_low_life_step(
    gauge: Tensor, delta: Tensor, rho_low: Tensor
) -> Tensor:
    """Apply smooth, strictly monotone HARD 30% low-life damage relief.

    Uses exact `relu(-delta)` so `delta >= 0` produces `below30_drain == 0`
    identically (zero artificial recovery on zero or positive steps). For
    `delta < 0`, damage spent below 30% is scaled by `rho_low` while keeping
    both `d(next_g)/d(gauge)` and `d(next_g)/d(delta)` strictly in `[rho_low, 1]`.
    """
    neg_drain = F.relu(-delta)
    d30 = F.softplus(gauge - 30.0, beta=4.0)
    below30_drain = F.softplus(neg_drain - d30, beta=4.0) - F.softplus(-d30, beta=4.0)
    return gauge + delta + (1.0 - rho_low) * below30_drain


class MonotonePiecewiseLinear(nn.Module):
    """Strictly monotone 4-knot piecewise-linear calibration for Zasa Normal ratings."""

    def __init__(
        self,
        knots: tuple[float, ...] = (0.0, 4.0, 8.0, 12.0),
        init_y0: float = 11.45,
        init_slope: float = 0.10,
        min_slope: float = 1e-4,
    ) -> None:
        super().__init__()
        if len(knots) < 2 or any(b <= a for a, b in zip(knots[:-1], knots[1:])):
            raise ValueError("knots must be strictly increasing with length >= 2")
        self.register_buffer("knots", torch.tensor(knots, dtype=torch.float32))
        self.min_slope = float(min_slope)
        self.y0 = nn.Parameter(torch.tensor(float(init_y0), dtype=torch.float32))
        raw_init = _inv_softplus(max(init_slope - self.min_slope, 1e-3))
        self.raw_slopes = nn.Parameter(
            torch.full((len(knots) + 1,), raw_init, dtype=torch.float32)
        )

    def forward(self, x: Tensor) -> Tensor:
        knots = self.knots.to(dtype=x.dtype, device=x.device)
        slopes = F.softplus(self.raw_slopes) + self.min_slope
        out = self.y0 + slopes[0] * torch.clamp(x - knots[0], max=0.0)
        for i in range(len(knots) - 1):
            width = knots[i + 1] - knots[i]
            seg = torch.clamp(x - knots[i], min=0.0)
            seg = torch.minimum(seg, width)
            out = out + slopes[i + 1] * seg
        out = out + slopes[-1] * torch.clamp(x - knots[-1], min=0.0)
        return out


def _pos(log_param: Tensor, lo: float = -6.0, hi: float = 8.0) -> Tensor:
    """Smooth bounded log-space positive transform for uniform relative AdamW steps."""
    return torch.exp(torch.clamp(log_param, min=lo, max=hi))


class DifferentiableGaugeSimulator(nn.Module):
    """Simulate IIDX DP EC/NC/HC/EXH gauges and solve critical skills via IFT."""

    S_REF: float = 8.0  # DP12 Ereter HC center for decoupled affine slope/shift calibration.

    def __init__(
        self,
        *,
        use_stamina: bool = True,
        use_soflan_penalty: bool = False,
        bisect_steps: int = 24,
        s_lo: float = -15.0,
        s_hi: float = 35.0,
        clamp_beta: float = 2.0,
        softmin_tau: float = 1.0,
    ) -> None:
        super().__init__()
        if bisect_steps < 8:
            raise ValueError("bisect_steps must be >= 8")
        if s_hi <= s_lo:
            raise ValueError("s_hi must be > s_lo")
        if not math.isfinite(softmin_tau) or softmin_tau <= 0.0:
            raise ValueError("softmin_tau must be finite and positive")
        self.use_stamina = bool(use_stamina)
        self.use_soflan_penalty = bool(use_soflan_penalty)
        self.bisect_steps = int(bisect_steps)
        self.s_lo = float(s_lo)
        self.s_hi = float(s_hi)
        self.clamp_beta = float(clamp_beta)
        self.softmin_tau = float(softmin_tau)

        # Skill-independent stamina/fatigue & soflan reading dynamics.
        self.d_fat = nn.Parameter(torch.tensor(7.0, dtype=torch.float32))
        self.log_tau_rec = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))
        self.raw_gamma_f = nn.Parameter(torch.tensor(_inv_softplus(0.01), dtype=torch.float32))
        self.raw_gamma_slow = nn.Parameter(torch.tensor(_inv_softplus(0.5), dtype=torch.float32))
        self.raw_gamma_jump = nn.Parameter(torch.tensor(_inv_softplus(0.5), dtype=torch.float32))

        # IRT skill-to-miss slope (log-space) and HCN difficulty offset.
        self.raw_alpha = nn.Parameter(torch.tensor(math.log(0.60), dtype=torch.float32))
        self.delta_hcn = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        # Groove gauge parameters (EC, NC) in log-space for scale-invariant optimization.
        self.log_c_gain_ec = nn.Parameter(torch.tensor(math.log(320.0), dtype=torch.float32))
        self.log_n0_ec = nn.Parameter(torch.tensor(math.log(100.0), dtype=torch.float32))
        self.log_c_gain_nc = nn.Parameter(torch.tensor(math.log(260.0), dtype=torch.float32))
        self.log_n0_nc = nn.Parameter(torch.tensor(math.log(100.0), dtype=torch.float32))
        self.log_l_ec = nn.Parameter(torch.tensor(math.log(3.2), dtype=torch.float32))
        self.log_dl_nc = nn.Parameter(torch.tensor(math.log(1.3), dtype=torch.float32))
        self.log_h_ec = nn.Parameter(torch.tensor(math.log(2.0), dtype=torch.float32))
        self.log_dh_nc = nn.Parameter(torch.tensor(math.log(1.5), dtype=torch.float32))

        # Survival gauge parameters (HC, EXH) in log-space.
        self.log_r_hc = nn.Parameter(torch.tensor(math.log(0.16), dtype=torch.float32))
        self.log_r_exh = nn.Parameter(torch.tensor(math.log(0.16), dtype=torch.float32))
        self.log_l_hc = nn.Parameter(torch.tensor(math.log(7.0), dtype=torch.float32))
        self.log_dl_exh = nn.Parameter(torch.tensor(math.log(7.0), dtype=torch.float32))
        self.log_h_hc = nn.Parameter(torch.tensor(math.log(12.0), dtype=torch.float32))
        self.log_dh_exh = nn.Parameter(torch.tensor(math.log(12.0), dtype=torch.float32))
        # rho_low in (0.2, 0.9), initialized at ~0.5.
        self.raw_rho_low = nn.Parameter(torch.tensor(math.log(3.0 / 4.0), dtype=torch.float32))

        # Anchored scale calibration: HC is exact identity; EC/EXH are centered around S_REF=8.0
        # so slope (dispersion) and shift (mean offset) decouple cleanly.
        self.log_a_ec = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.b_ec = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.log_a_exh = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.b_exh = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.zasa_cal = MonotonePiecewiseLinear()

    def _compute_fatigue(self, d_t: Tensor, meta: GaugeMetaBatch) -> tuple[Tensor, Tensor]:
        if self.use_soflan_penalty and (
            meta.slow_read_log is None or meta.no_rest_bpm_jump is None
        ):
            raise ValueError("S4 requires complete soflan metadata")
        if d_t.shape[1] == 0:
            return d_t, torch.zeros_like(d_t)
        if not self.use_stamina:
            fatigue = torch.zeros_like(d_t)
            d_eff = d_t
        else:
            bsz, steps = d_t.shape
            tau_rec = _pos(self.log_tau_rec, -2.0, 5.0) + 2.0
            gamma_f = F.softplus(self.raw_gamma_f)
            dt = meta.duration_s.to(dtype=d_t.dtype).clamp(min=1e-3)
            active = meta.valid & (~meta.is_rest)
            rate = meta.n_judged.to(dtype=d_t.dtype) / dt.clamp(min=0.25)
            raw_load = F.softplus(d_t - self.d_fat) * rate
            load = torch.where(active, raw_load, torch.zeros_like(raw_load))
            decay = torch.exp(-dt / tau_rec)

            f_prev = torch.zeros(bsz, dtype=d_t.dtype, device=d_t.device)
            f_list: list[Tensor] = []
            for t in range(steps):
                f_cand = decay[:, t] * f_prev + (1.0 - decay[:, t]) * load[:, t]
                f_curr = torch.where(meta.valid[:, t], f_cand, f_prev)
                f_list.append(f_curr)
                f_prev = f_curr
            fatigue = torch.stack(f_list, dim=1)
            d_eff = d_t + gamma_f * fatigue

        # Skill-independent soflan reading penalty (zero on constant-BPM charts; preserves monotonicity in s).
        if self.use_soflan_penalty:
            active = meta.valid & (~meta.is_rest)
            assert meta.slow_read_log is not None and meta.no_rest_bpm_jump is not None
            slow = torch.where(active, meta.slow_read_log.to(dtype=d_t.dtype), torch.zeros_like(d_t))
            d_eff = d_eff + F.softplus(self.raw_gamma_slow) * slow
            jump = torch.where(active, meta.no_rest_bpm_jump.to(dtype=d_t.dtype), torch.zeros_like(d_t))
            d_eff = d_eff + F.softplus(self.raw_gamma_jump) * jump
        return d_eff, fatigue

    def _irt_counts(
        self, s: Tensor, d_eff: Tensor, meta: GaugeMetaBatch
    ) -> tuple[Tensor, Tensor, Tensor]:
        alpha = _pos(self.raw_alpha, -3.0, 2.5)
        active = meta.valid & (~meta.is_rest)
        n_j = torch.where(
            active, meta.n_judged.to(dtype=d_eff.dtype), torch.zeros_like(d_eff)
        )
        hcn_s = torch.where(
            active, meta.hcn_lane_s.to(dtype=d_eff.dtype), torch.zeros_like(d_eff)
        )
        s_col = s[:, None]
        p_miss = torch.sigmoid(alpha * (d_eff - s_col))
        hits = n_j * (1.0 - p_miss)
        misses = n_j * p_miss
        hcn_fail = hcn_s * torch.sigmoid(alpha * (d_eff + self.delta_hcn - s_col))
        return hits, misses, hcn_fail

    def simulate_gauge(
        self,
        gauge: str,
        s: Tensor,
        d_eff: Tensor,
        meta: GaugeMetaBatch,
    ) -> tuple[Tensor, Tensor]:
        """Simulate `(margin, trajectory)` for one gauge at candidate skills `s (B,)`."""
        hits, misses, hcn_fail = self._irt_counts(s, d_eff, meta)
        bsz, steps = d_eff.shape
        total_n = meta.chart_total_judged.to(dtype=d_eff.dtype).clamp(min=1.0)
        update = gauge_update_mask(meta)

        if gauge in ("ec", "nc"):
            l_ec = _pos(self.log_l_ec, -2.0, 4.0)
            h_ec = _pos(self.log_h_ec, -4.0, 5.0)
            if gauge == "ec":
                r = _pos(self.log_c_gain_ec, 1.0, 8.0) / (total_n + _pos(self.log_n0_ec, 0.0, 7.0))
                l_val, h_val = l_ec, h_ec
            else:
                r = _pos(self.log_c_gain_nc, 1.0, 8.0) / (total_n + _pos(self.log_n0_nc, 0.0, 7.0))
                l_val = l_ec + _pos(self.log_dl_nc, -4.0, 4.0)
                h_val = h_ec + _pos(self.log_dh_nc, -4.0, 5.0)

            delta = r[:, None] * hits - l_val * misses - h_val * hcn_fail
            g_end, traj_t = _groove_scan(delta, update, self.clamp_beta, return_traj=True)
            assert traj_t is not None
            return g_end - 80.0, traj_t

        if gauge in ("hc", "exh"):
            l_hc = _pos(self.log_l_hc, -2.0, 4.0)
            h_hc = _pos(self.log_h_hc, -4.0, 5.0)
            if gauge == "hc":
                r_val = _pos(self.log_r_hc, -5.0, 2.0)
                l_val, h_val = l_hc, h_hc
                rho_low = (0.2 + 0.7 * torch.sigmoid(self.raw_rho_low)).expand(bsz)
            else:
                r_val = _pos(self.log_r_exh, -5.0, 2.0)
                l_val = l_hc + _pos(self.log_dl_exh, -4.0, 4.0)
                h_val = h_hc + _pos(self.log_dh_exh, -4.0, 5.0)
                rho_low = torch.ones((bsz,), dtype=d_eff.dtype, device=d_eff.device)

            delta = r_val * hits - l_val * misses - h_val * hcn_fail
            traj_t = _survival_scan(delta, update, rho_low, self.clamp_beta)
            margin = _survival_margin_from_trajectory(traj_t, update, self.softmin_tau)
            return margin, traj_t

        raise ValueError(f"Unknown simulation gauge {gauge!r}")

    def _solve_critical_skill(
        self,
        margin_fn: Callable[[Tensor], Tensor],
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        with torch.no_grad():
            lo = torch.full((batch_size,), self.s_lo, dtype=dtype, device=device)
            hi = torch.full((batch_size,), self.s_hi, dtype=dtype, device=device)
            # Auto-expand bracket if a synthetic or extreme chart sits outside [s_lo, s_hi].
            m_lo = margin_fn(lo)
            m_hi = margin_fn(hi)
            for _ in range(4):
                if (m_lo < 0.0).all() and (m_hi > 0.0).all():
                    break
                width = hi - lo
                lo = torch.where(m_lo >= 0.0, lo - width, lo)
                hi = torch.where(m_hi <= 0.0, hi + width, hi)
                m_lo = margin_fn(lo)
                m_hi = margin_fn(hi)
            bracketed = (m_lo < 0.0) & (m_hi > 0.0)
            for _ in range(self.bisect_steps):
                mid = 0.5 * (lo + hi)
                m_mid = margin_fn(mid)
                hi = torch.where(m_mid >= 0.0, mid, hi)
                lo = torch.where(m_mid < 0.0, mid, lo)
            # Bound unbracketed degenerate charts (e.g. 1-note charts) to [s_lo, s_hi]
            # instead of returning an arbitrary expanded endpoint.
            unbracketed_val = torch.where(
                m_lo >= 0.0,
                torch.full_like(lo, self.s_lo),
                torch.full_like(hi, self.s_hi),
            )
            s_det = torch.where(bracketed, 0.5 * (lo + hi), unbracketed_val)

        if not torch.is_grad_enabled() or not bool(bracketed.any()):
            return s_det

        # One-step Implicit Function Theorem differentiation at bracketed roots only.
        s_var = s_det.detach().requires_grad_(True)
        m = margin_fn(s_var)
        dm_ds = torch.autograd.grad(
            m.sum(), s_var, retain_graph=True, create_graph=False
        )[0].clamp(min=1e-4)
        s_ift = s_det - (m - m.detach()) / dm_ds.detach()
        return torch.where(bracketed, s_ift, s_det)

    def calibration_reg_loss(self) -> Tensor:
        """Mild slope-only anchor on EC/EXH (mean shift b_g stays unpenalized and decoupled)."""
        return self.log_a_ec ** 2 + self.log_a_exh ** 2

    def forward(
        self,
        d_t: Tensor,
        meta: GaugeMetaBatch,
        *,
        return_trajectories: bool = False,
    ) -> GaugeSimOutput:
        if d_t.ndim != 2:
            raise ValueError(f"Expected d_t shape (B, T), got {tuple(d_t.shape)}")
        if self.use_soflan_penalty and (
            meta.slow_read_log is None or meta.no_rest_bpm_jump is None
        ):
            raise ValueError("S4 requires complete soflan metadata")
        bsz = d_t.shape[0]
        d_eff, fatigue = self._compute_fatigue(d_t, meta)

        # Pair EC+NC into one (2*B, T) groove scan and HC+EXH into one (2*B, T) survival scan.
        active = meta.valid & (~meta.is_rest)
        update_mask = gauge_update_mask(meta)
        update_2 = torch.cat((update_mask, update_mask), dim=0)
        d_eff_2 = torch.cat((d_eff, d_eff), dim=0)
        n_j = torch.where(active, meta.n_judged.to(dtype=d_eff.dtype), torch.zeros_like(d_eff))
        hcn_s = torch.where(active, meta.hcn_lane_s.to(dtype=d_eff.dtype), torch.zeros_like(d_eff))
        n_j_2 = torch.cat((n_j, n_j), dim=0)
        hcn_s_2 = torch.cat((hcn_s, hcn_s), dim=0)
        alpha = _pos(self.raw_alpha, -3.0, 2.5)
        total_n = meta.chart_total_judged.to(dtype=d_eff.dtype).clamp(min=1.0)

        # Groove pair (EC, NC).
        r_ec = _pos(self.log_c_gain_ec, 1.0, 8.0) / (total_n + _pos(self.log_n0_ec, 0.0, 7.0))
        r_nc = _pos(self.log_c_gain_nc, 1.0, 8.0) / (total_n + _pos(self.log_n0_nc, 0.0, 7.0))
        l_ec = _pos(self.log_l_ec, -2.0, 4.0)
        l_nc = l_ec + _pos(self.log_dl_nc, -4.0, 4.0)
        h_ec = _pos(self.log_h_ec, -4.0, 5.0)
        h_nc = h_ec + _pos(self.log_dh_nc, -4.0, 5.0)
        r_grv = torch.cat((r_ec, r_nc), dim=0)[:, None]
        l_grv = torch.cat((l_ec.expand(bsz), l_nc.expand(bsz)), dim=0)[:, None]
        h_grv = torch.cat((h_ec.expand(bsz), h_nc.expand(bsz)), dim=0)[:, None]

        def _groove_margin(s_cand: Tensor) -> Tensor:
            s_col = s_cand[:, None]
            p_m = torch.sigmoid(alpha * (d_eff_2 - s_col))
            p_h = torch.sigmoid(alpha * (d_eff_2 + self.delta_hcn - s_col))
            delta = r_grv * (n_j_2 * (1.0 - p_m)) - l_grv * (n_j_2 * p_m) - h_grv * (hcn_s_2 * p_h)
            g_end, _ = _groove_scan(delta, update_2, self.clamp_beta, return_traj=False)
            return g_end - 80.0

        s_grv = self._solve_critical_skill(_groove_margin, 2 * bsz, d_eff.dtype, d_eff.device)

        # Survival pair (HC, EXH).
        r_hc = _pos(self.log_r_hc, -5.0, 2.0)
        r_exh = _pos(self.log_r_exh, -5.0, 2.0)
        l_hc = _pos(self.log_l_hc, -2.0, 4.0)
        l_exh = l_hc + _pos(self.log_dl_exh, -4.0, 4.0)
        h_hc = _pos(self.log_h_hc, -4.0, 5.0)
        h_exh = h_hc + _pos(self.log_dh_exh, -4.0, 5.0)
        rho_hc = 0.2 + 0.7 * torch.sigmoid(self.raw_rho_low)
        r_srv = torch.cat((r_hc.expand(bsz), r_exh.expand(bsz)), dim=0)[:, None]
        l_srv = torch.cat((l_hc.expand(bsz), l_exh.expand(bsz)), dim=0)[:, None]
        h_srv = torch.cat((h_hc.expand(bsz), h_exh.expand(bsz)), dim=0)[:, None]
        rho_srv = torch.cat(
            (rho_hc.expand(bsz), torch.ones((bsz,), dtype=d_eff.dtype, device=d_eff.device)), dim=0
        )
        def _survival_margin(s_cand: Tensor) -> Tensor:
            s_col = s_cand[:, None]
            p_m = torch.sigmoid(alpha * (d_eff_2 - s_col))
            p_h = torch.sigmoid(alpha * (d_eff_2 + self.delta_hcn - s_col))
            delta = r_srv * (n_j_2 * (1.0 - p_m)) - l_srv * (n_j_2 * p_m) - h_srv * (hcn_s_2 * p_h)
            traj_t = _survival_scan(delta, update_2, rho_srv, self.clamp_beta)
            return _survival_margin_from_trajectory(traj_t, update_2, self.softmin_tau)

        s_srv = self._solve_critical_skill(_survival_margin, 2 * bsz, d_eff.dtype, d_eff.device)

        s_star = {
            "ec": s_grv[:bsz],
            "nc": s_grv[bsz:],
            "hc": s_srv[:bsz],
            "exh": s_srv[bsz:],
        }
        trajs: dict[str, Tensor] | None = None
        if return_trajectories:
            trajs = {}
            with torch.no_grad():
                for gauge in SIM_GAUGE_NAMES:
                    _, tr = self.simulate_gauge(gauge, s_star[gauge].detach(), d_eff.detach(), meta)
                    trajs[gauge] = tr

        pred = {
            "hc": s_star["hc"],
            "ec": torch.exp(self.log_a_ec) * (s_star["ec"] - self.S_REF) + self.S_REF + self.b_ec,
            "exh": torch.exp(self.log_a_exh) * (s_star["exh"] - self.S_REF) + self.S_REF + self.b_exh,
            "zasa": self.zasa_cal(s_star["nc"]),
        }
        return GaugeSimOutput(
            d_eff=d_eff,
            fatigue=fatigue,
            s_star=s_star,
            pred=pred,
            has_gauge_updates=update_mask.any(dim=1),
            trajectories=trajs,
        )
