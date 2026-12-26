"""Chart-level cross-fitted residual correction for no-rest BPM jump charts (E6).

Keeps chart-level soflan metadata strictly out of the reusable segment scorer `d_t`:
- Cohort definition: charts with at least one BPM change `|log(bpm_new / bpm_old)| >= 0.25`
  whose preceding judged note gap is `< 800 ms` (matching `compute_chart_soflan_metadata`).
- Outside the cohort, the predicted additive correction is identically `0.0`.
- Inside each outer training fold, `cross_fit_soflan_corrector` generates strictly
  out-of-fold inner residuals `(y - pred)` via song-grouped inner CV before fitting
  the strictly positive-regularized Ridge correction.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

from iidx_dp.corpus import ChartEvents, HOLD_END, HOLD_START, TAP
from iidx_dp.difficulty_features import ChartDifficultyCache
from iidx_dp.gauge_sim import GAUGE_NAMES
from iidx_dp.train_difficulty import (
    _fit_model,
    make_song_group_folds,
    predict_charts,
)

NO_REST_JUMP_LOG_THRESH: float = 0.25
NO_REST_JUMP_GAP_MS: float = 800.0
LANDING_WINDOW_MS: float = 2000.0
JUMP_FEATURE_NAMES: tuple[str, ...] = (
    "max_no_rest_jump_log",
    "min_gap_tightness",
    "log_max_landing_2s_nps",
)


def extract_no_rest_jump_chart_features(ev: ChartEvents) -> tuple[bool, np.ndarray]:
    """Extract `(in_cohort, features (3,))` strictly from a chart's `ChartEvents`.

    Features (all `0.0` when `in_cohort` is `False`):
      0. `max_no_rest_jump_log`: max `|log(bpm_new / bpm_old)|` among qualifying jumps
      1. `min_gap_tightness`: `1.0 - min_gap_ms / 800.0` in `(0, 1]`
      2. `log_max_landing_2s_nps`: `log1p(max_landing_notes / 2.0)` over `[next_ms, next_ms + 2000 ms)`
    """
    feats = np.zeros(3, dtype=np.float64)
    if len(ev.bpm_values) <= 1 or len(ev) < 2:
        return False, feats

    judged_rows = np.flatnonzero(
        ((ev.lanes & (TAP | HOLD_START | HOLD_END)) != 0).any(axis=1)
    )
    if len(judged_rows) < 2:
        return False, feats

    judged_beats = ev.beats[judged_rows]
    judged_ms = ev.times_ms[judged_rows]
    n_j_row = (
        ((ev.lanes[judged_rows] & TAP) != 0).sum(axis=1)
        + ((ev.lanes[judged_rows] & HOLD_START) != 0).sum(axis=1)
        + ((ev.lanes[judged_rows] & HOLD_END) != 0).sum(axis=1)
    )

    bpms = ev.bpm_values
    best_jump = 0.0
    min_gap = NO_REST_JUMP_GAP_MS
    max_land_nps = 0.0
    found = False

    for j_idx in range(len(bpms) - 1):
        jump = abs(math.log(float(bpms[j_idx + 1]) / max(float(bpms[j_idx]), 1e-3)))
        if jump < NO_REST_JUMP_LOG_THRESH:
            continue
        b_chg = float(ev.bpm_beats[j_idx + 1])
        pos = int(np.searchsorted(judged_beats, b_chg, side="left"))
        if not (0 < pos < len(judged_rows)):
            continue
        gap_ms = float(judged_ms[pos] - judged_ms[pos - 1])
        if gap_ms < NO_REST_JUMP_GAP_MS:
            found = True
            best_jump = max(best_jump, jump)
            min_gap = min(min_gap, gap_ms)
            t0 = float(judged_ms[pos])
            hi = int(np.searchsorted(judged_ms, t0 + LANDING_WINDOW_MS, side="left"))
            land_notes = float(n_j_row[pos:hi].sum())
            max_land_nps = max(max_land_nps, land_notes / (LANDING_WINDOW_MS / 1000.0))

    if not found:
        return False, feats

    feats[0] = best_jump
    feats[1] = max(0.0, min(1.0, 1.0 - min_gap / NO_REST_JUMP_GAP_MS))
    feats[2] = math.log1p(max_land_nps)
    return True, feats


@dataclass(frozen=True)
class SoflanJumpCorrector:
    """Regularized per-gauge Ridge correction applied only inside the no-rest jump cohort."""

    mu: np.ndarray  # (3,) float64
    sd: np.ndarray  # (3,) float64
    weights: dict[str, np.ndarray]  # gauge -> (4,) float64 ([3 standardized slopes, intercept])
    alpha_slope: float
    alpha_intercept: float
    n_fit_cohort: int

    @classmethod
    def fit(
        cls,
        in_cohort: np.ndarray,
        features: np.ndarray,
        residuals: dict[str, np.ndarray],
        *,
        alpha_slope: float = 20.0,
        alpha_intercept: float = 1.0,
    ) -> SoflanJumpCorrector:
        """Fit per-gauge Ridge models strictly on finite cross-fitted cohort residuals `(y - pred)`.

        Requires strictly positive `alpha_slope` and `alpha_intercept` so the
        Ridge normal system stays strictly positive-definite even on tiny
        (`n = 1`) or constant-feature cohorts.
        """
        if not (math.isfinite(alpha_slope) and alpha_slope > 0.0):
            raise ValueError("alpha_slope must be finite and strictly positive")
        if not (math.isfinite(alpha_intercept) and alpha_intercept > 0.0):
            raise ValueError("alpha_intercept must be finite and strictly positive")

        mask = np.asarray(in_cohort, dtype=bool)
        x_all = np.asarray(features, dtype=np.float64)
        if mask.ndim != 1 or x_all.ndim != 2 or x_all.shape[0] != len(mask) or x_all.shape[1] != 3:
            raise ValueError("Invalid cohort mask or feature matrix shape")

        x_coh = x_all[mask]
        if len(x_coh) == 0:
            mu = np.zeros(3, dtype=np.float64)
            sd = np.ones(3, dtype=np.float64)
            weights = {g: np.zeros(4, dtype=np.float64) for g in GAUGE_NAMES}
            return cls(
                mu=mu,
                sd=sd,
                weights=weights,
                alpha_slope=float(alpha_slope),
                alpha_intercept=float(alpha_intercept),
                n_fit_cohort=0,
            )

        mu = x_coh.mean(axis=0)
        sd = np.maximum(x_coh.std(axis=0), 1e-4)
        reg = np.diag([float(alpha_slope)] * 3 + [float(alpha_intercept)])
        weights: dict[str, np.ndarray] = {}

        for g in GAUGE_NAMES:
            r_all = np.asarray(residuals.get(g, np.full(len(mask), np.nan)), dtype=np.float64)
            if r_all.shape != (len(mask),):
                raise ValueError(f"Residual shape mismatch for gauge {g!r}")
            ok = mask & np.isfinite(r_all)
            if not bool(ok.any()):
                weights[g] = np.zeros(4, dtype=np.float64)
                continue
            z_tr = (x_all[ok] - mu) / sd
            a_tr = np.hstack((z_tr, np.ones((len(z_tr), 1), dtype=np.float64)))
            w = np.linalg.solve(a_tr.T @ a_tr + reg, a_tr.T @ r_all[ok])
            weights[g] = w.astype(np.float64)

        return cls(
            mu=mu,
            sd=sd,
            weights=weights,
            alpha_slope=float(alpha_slope),
            alpha_intercept=float(alpha_intercept),
            n_fit_cohort=int(mask.sum()),
        )

    def predict_delta(
        self, in_cohort: np.ndarray, features: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Predict per-gauge 1D `(N,)` additive deltas (strictly `0.0` outside `in_cohort`)."""
        mask = np.asarray(in_cohort, dtype=bool)
        x_all = np.asarray(features, dtype=np.float64)
        if mask.ndim != 1 or x_all.ndim != 2 or x_all.shape[0] != len(mask) or x_all.shape[1] != 3:
            raise ValueError("Invalid cohort mask or feature matrix shape")

        out = {g: np.zeros(len(mask), dtype=np.float64) for g in GAUGE_NAMES}
        if not bool(mask.any()):
            return out

        z_va = (x_all[mask] - self.mu) / self.sd
        a_va = np.hstack((z_va, np.ones((len(z_va), 1), dtype=np.float64)))
        for g in GAUGE_NAMES:
            out[g][mask] = (a_va @ self.weights[g]).astype(np.float64)
        return out

    def apply(
        self,
        base_preds: dict[str, np.ndarray],
        in_cohort: np.ndarray,
        features: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Return corrected 1D `(N,)` predictions (`base + delta`, untouched outside cohort).

        Contract: every gauge entry in `base_preds` must have exact 1D shape
        `(len(in_cohort),)` so broadcasting can never mix corrections across charts.
        """
        mask = np.asarray(in_cohort, dtype=bool)
        expected_shape = (len(mask),)
        deltas = self.predict_delta(mask, features)
        corrected: dict[str, np.ndarray] = {}
        for g in GAUGE_NAMES:
            if g not in base_preds:
                raise ValueError(f"Missing base prediction for gauge {g!r}")
            base = np.asarray(base_preds[g], dtype=np.float64)
            if base.shape != expected_shape:
                raise ValueError(
                    f"Base prediction for gauge {g!r} must have shape {expected_shape}, got {base.shape}"
                )
            corrected[g] = base + deltas[g]
        return corrected


InnerFitPredictFn = Callable[
    [list[ChartDifficultyCache], list[ChartDifficultyCache], int],
    dict[str, np.ndarray],
]


def cross_fit_soflan_corrector(
    train_charts: list[ChartDifficultyCache],
    in_cohort: np.ndarray,
    features: np.ndarray,
    *,
    seed: int = 42,
    variant: str = "A2",
    inner_folds: int = 4,
    epochs: int = 35,
    schedule_epochs: int = 60,
    batch_size: int = 64,
    scorer_lr: float = 1e-3,
    sim_lr: float = 1.5e-2,
    patience: int = 15,
    bisect_steps: int = 16,
    device: str = "cpu",
    alpha_slope: float = 20.0,
    alpha_intercept: float = 1.0,
    inner_fit_predict_fn: InnerFitPredictFn | None = None,
) -> tuple[SoflanJumpCorrector, dict[str, np.ndarray]]:
    """Generate leak-free inner OOF residuals inside one outer training fold and fit E6.

    Consumes ONLY `train_charts` (never outer holdout charts or labels), splits
    `train_charts` into `inner_folds` song-grouped folds, produces strictly
    out-of-fold inner predictions, and fits `SoflanJumpCorrector` on `(y - inner_oof)`.
    Returns `(corrector, inner_oof_preds)`.
    """
    n = len(train_charts)
    mask = np.asarray(in_cohort, dtype=bool)
    x_all = np.asarray(features, dtype=np.float64)
    if mask.shape != (n,) or x_all.shape != (n, 3):
        raise ValueError("in_cohort and features must align with train_charts")

    splits = make_song_group_folds(train_charts, n_folds=inner_folds)
    inner_oof = {g: np.full(n, np.nan, dtype=np.float64) for g in GAUGE_NAMES}

    for k_idx, (itr_idx, iva_idx) in enumerate(splits):
        itr_charts = [train_charts[i] for i in itr_idx]
        iva_charts = [train_charts[i] for i in iva_idx]
        inner_seed = int(seed) * 10 + int(k_idx)
        if inner_fit_predict_fn is not None:
            preds = inner_fit_predict_fn(itr_charts, iva_charts, inner_seed)
        else:
            model, scaler, collapse, _, _ = _fit_model(
                variant,
                itr_charts,
                stop_charts=None,
                seed=inner_seed,
                epochs=epochs,
                schedule_epochs=schedule_epochs,
                batch_size=batch_size,
                scorer_lr=scorer_lr,
                sim_lr=sim_lr,
                patience=patience,
                bisect_steps=bisect_steps,
                device=device,
            )
            preds, _ = predict_charts(
                model, scaler, iva_charts, collapse_to_segments=collapse, device=device
            )
            del model, scaler
        for g in GAUGE_NAMES:
            p_arr = np.asarray(preds[g], dtype=np.float64)
            if p_arr.shape != (len(iva_idx),):
                raise ValueError(
                    f"Inner predictor shape mismatch for {g!r}: expected {(len(iva_idx),)}, got {p_arr.shape}"
                )
            inner_oof[g][iva_idx] = p_arr

    residuals = {
        g: np.array([ch.labels.get(g, np.nan) for ch in train_charts], dtype=np.float64)
        - inner_oof[g]
        for g in GAUGE_NAMES
    }
    corrector = SoflanJumpCorrector.fit(
        mask,
        x_all,
        residuals,
        alpha_slope=alpha_slope,
        alpha_intercept=alpha_intercept,
    )
    return corrector, inner_oof
