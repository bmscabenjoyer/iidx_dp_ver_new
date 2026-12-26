"""Song-grouped 5-fold CV trainer, baselines, ablations, and untouched val lock-in.

Evaluates the ablation ladder from `docs/DIFFICULTY_SYSTEM.md` strictly on
non-test DP12 cached features (`test` sealed):
  - B0: Chart-level Tempo/Density/HCN Ridge baseline
  - B1: Explicit-only (`x_exp`) + DifferentiableGaugeSimulator
  - B2: Full (Backbone + Explicit) + AnalyticalPoolingBaseline (no simulator)
  - M0: Full (Side-aware Frozen H3/DPFusion + Explicit) + Gauge Simulator (no stamina)
  - M1: Full + Gauge Simulator + Stamina state (`use_stamina=True`)
  - A1: Segment-1:1 collapsed ablation (`collapse_to_segments=True`)
  - A2: Mirror-invariant ablation (`input_mode="mirror_invariant"`)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from iidx_dp.difficulty_features import (
    ChartDifficultyCache,
    load_feature_cache,
)
from iidx_dp.difficulty_model import (
    AnalyticalPoolingBaseline,
    FoldScaler,
    SegmentLocalDifficultyScorer,
    SegmentedDifficultySystem,
    multi_gauge_loss,
    rollup_segment_difficulties,
)
from iidx_dp.difficulty_schema import (
    ALL_VARIANTS,
    EXPLICIT_DIFF_NAMES,
    VariantSpec,
    explicit_mirror_indices,
    get_variant_spec,
)
from iidx_dp.gauge_sim import (
    GAUGE_NAMES,
    SIM_GAUGE_NAMES,
    DifferentiableGaugeSimulator,
)


def make_song_group_folds(
    charts: list[ChartDifficultyCache], n_folds: int = 5
) -> list[tuple[list[int], list[int]]]:
    """Deterministic balanced `GroupKFold` over `song_group_id` with zero overlap."""
    if n_folds < 2 or n_folds > len(charts):
        raise ValueError(f"Invalid n_folds={n_folds} for {len(charts)} charts")
    groups: dict[str, list[int]] = {}
    for idx, ch in enumerate(charts):
        gid = ch.song_group_id or ch.chart_id
        groups.setdefault(gid, []).append(idx)
    if n_folds > len(groups):
        raise ValueError(
            f"n_folds={n_folds} exceeds distinct song_group_id count ({len(groups)})"
        )
    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    fold_bins: list[list[int]] = [[] for _ in range(n_folds)]
    for _, idxs in ordered:
        best_f = min(range(n_folds), key=lambda f: (len(fold_bins[f]), f))
        fold_bins[best_f].extend(idxs)

    folds: list[tuple[list[int], list[int]]] = []
    all_set = set(range(len(charts)))
    for f in range(n_folds):
        val_idx = sorted(fold_bins[f])
        tr_idx = sorted(all_set - set(val_idx))
        folds.append((tr_idx, val_idx))
    return folds


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    sx = x[order]
    i = 0
    n = len(x)
    while i < n:
        j = i + 1
        while j < n and sx[j] == sx[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def spearman_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Tie-aware Spearman rank correlation without scipy."""
    if len(y_true) < 2:
        return float("nan")
    rt = _average_ranks(y_true)
    rp = _average_ranks(y_pred)
    rt = rt - rt.mean()
    rp = rp - rp.mean()
    denom = float(np.linalg.norm(rt) * np.linalg.norm(rp))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(rt, rp) / denom)


def compute_metrics(
    charts: list[ChartDifficultyCache], preds: dict[str, np.ndarray]
) -> dict[str, float]:
    """Compute per-gauge MAE/RMSE/Spearman, cross-gauge gap MAE/Spearman, and order violation."""
    out: dict[str, float] = {}
    for g in GAUGE_NAMES:
        y = np.array([ch.labels.get(g, np.nan) for ch in charts], dtype=np.float64)
        p = np.asarray(preds[g], dtype=np.float64)
        ok = np.isfinite(y) & np.isfinite(p)
        n = int(ok.sum())
        out[f"{g}_n"] = float(n)
        if n == 0:
            out[f"{g}_mae"] = float("nan")
            out[f"{g}_rmse"] = float("nan")
            out[f"{g}_spearman"] = float("nan")
            continue
        err = p[ok] - y[ok]
        out[f"{g}_mae"] = float(np.mean(np.abs(err)))
        out[f"{g}_rmse"] = float(np.sqrt(np.mean(err ** 2)))
        out[f"{g}_spearman"] = spearman_corr(y[ok], p[ok])

    for hi, lo, key in (("hc", "ec", "hc_ec"), ("exh", "hc", "exh_hc")):
        y_hi = np.array([ch.labels.get(hi, np.nan) for ch in charts], dtype=np.float64)
        y_lo = np.array([ch.labels.get(lo, np.nan) for ch in charts], dtype=np.float64)
        p_hi = np.asarray(preds[hi], dtype=np.float64)
        p_lo = np.asarray(preds[lo], dtype=np.float64)
        ok = np.isfinite(y_hi) & np.isfinite(y_lo) & np.isfinite(p_hi) & np.isfinite(p_lo)
        if int(ok.sum()) == 0:
            out[f"gap_{key}_mae"] = float("nan")
            out[f"gap_{key}_spearman"] = float("nan")
        else:
            yg = y_hi[ok] - y_lo[ok]
            pg = p_hi[ok] - p_lo[ok]
            out[f"gap_{key}_mae"] = float(np.mean(np.abs(pg - yg)))
            out[f"gap_{key}_spearman"] = spearman_corr(yg, pg)

    p_ec = np.asarray(preds["ec"], dtype=np.float64)
    p_hc = np.asarray(preds["hc"], dtype=np.float64)
    p_exh = np.asarray(preds["exh"], dtype=np.float64)
    viol = (p_ec >= p_hc) | (p_hc >= p_exh)
    out["order_violation_rate"] = float(np.mean(viol)) if len(viol) else 0.0
    out["ereter_mean_mae"] = float(np.mean([out["ec_mae"], out["hc_mae"], out["exh_mae"]]))
    return out


def _b0_chart_vector(ch: ChartDifficultyCache) -> np.ndarray:
    """Extract simple chart-level tempo/density/HCN features for baseline B0."""
    act = ~ch.is_rest
    if not act.any():
        return np.zeros(14, dtype=np.float64)
    idx_rate = EXPLICIT_DIFF_NAMES.index("log_judged_rate_total")
    idx_p1s = EXPLICIT_DIFF_NAMES.index("log_peak_1s_total")
    idx_bpm = EXPLICIT_DIFF_NAMES.index("log_eff_bpm_rel")
    idx_jump = EXPLICIT_DIFF_NAMES.index("local_bpm_log_jump")
    idx_hcn1 = EXPLICIT_DIFF_NAMES.index("hcn_time_frac_1p")
    idx_hcn2 = EXPLICIT_DIFF_NAMES.index("hcn_time_frac_2p")
    idx_cn1 = EXPLICIT_DIFF_NAMES.index("cn_time_frac_1p")
    idx_cn2 = EXPLICIT_DIFF_NAMES.index("cn_time_frac_2p")

    x = ch.x_exp[act].astype(np.float64)
    nj = ch.n_judged[act].astype(np.float64)
    w = nj / max(nj.sum(), 1.0)
    rate = x[:, idx_rate]
    p1s = x[:, idx_p1s]
    bpm = x[:, idx_bpm]
    jump = x[:, idx_jump]
    hcn_f = 0.5 * (x[:, idx_hcn1] + x[:, idx_hcn2])
    cn_f = 0.5 * (x[:, idx_cn1] + x[:, idx_cn2])

    cum = np.cumsum(nj) / max(nj.sum(), 1.0)
    tail = cum > 0.75
    tail_rate = float(rate[tail].mean()) if tail.any() else float(rate.mean())
    tail_p1s = float(p1s[tail].mean()) if tail.any() else float(p1s.mean())

    return np.array(
        [
            float(np.sum(w * rate)),
            float(np.percentile(rate, 90)),
            float(rate.max()),
            float(np.sum(w * p1s)),
            float(np.percentile(p1s, 90)),
            float(p1s.max()),
            tail_rate,
            tail_p1s,
            float(np.sum(w * bpm)),
            float(jump.max()),
            float(hcn_f.mean()),
            float(math.log1p(float(ch.hcn_lane_s.sum()))),
            float(cn_f.mean()),
            float(math.log1p(ch.chart_total_judged)),
        ],
        dtype=np.float64,
    )


def _fit_predict_b0_fold(
    tr_charts: list[ChartDifficultyCache],
    va_charts: list[ChartDifficultyCache],
    *,
    alpha: float = 10.0,
) -> dict[str, np.ndarray]:
    x_tr = np.stack([_b0_chart_vector(ch) for ch in tr_charts])
    x_va = np.stack([_b0_chart_vector(ch) for ch in va_charts])
    mu = x_tr.mean(axis=0)
    sd = np.maximum(x_tr.std(axis=0), 1e-4)
    z_tr = (x_tr - mu) / sd
    z_va = (x_va - mu) / sd
    # Add intercept column (unpenalized).
    a_tr = np.hstack((z_tr, np.ones((len(z_tr), 1))))
    a_va = np.hstack((z_va, np.ones((len(z_va), 1))))
    reg = np.eye(a_tr.shape[1]) * alpha
    reg[-1, -1] = 0.0

    preds: dict[str, np.ndarray] = {}
    for g in GAUGE_NAMES:
        y = np.array([ch.labels.get(g, np.nan) for ch in tr_charts], dtype=np.float64)
        ok = np.isfinite(y)
        if not bool(ok.any()):
            preds[g] = np.full(len(va_charts), np.nan, dtype=np.float64)
            continue
        w = np.linalg.solve(a_tr[ok].T @ a_tr[ok] + reg, a_tr[ok].T @ y[ok])
        preds[g] = (a_va @ w).astype(np.float64)
    return preds


def validate_variant_inputs(
    spec: VariantSpec,
    charts: list[ChartDifficultyCache],
) -> None:
    """Reject charts lacking complete soflan metadata when the variant requires it."""
    if not spec.use_soflan_penalty:
        return
    for ch in charts:
        has_meta = getattr(ch, "has_soflan_meta", None)
        slow = getattr(ch, "slow_read_log", None)
        jump = getattr(ch, "no_rest_bpm_jump", None)
        if has_meta is not True or slow is None or jump is None:
            raise ValueError("S4 requires complete soflan metadata")


def _source_explicit_names(cache_meta: dict | None) -> tuple[str, ...]:
    if cache_meta is None or "explicit_names" not in cache_meta:
        return EXPLICIT_DIFF_NAMES
    names = cache_meta["explicit_names"]
    if not isinstance(names, (list, tuple)):
        raise ValueError("Invalid cache metadata explicit_names")
    return tuple(names)


def build_variant_model(
    variant: str,
    *,
    c_hand: int,
    c_dp: int,
    bisect_steps: int = 18,
) -> tuple[nn.Module, bool]:
    """Instantiate `(model, collapse_to_segments)` for a named experiment variant."""
    spec = get_variant_spec(variant)
    d_exp = len(spec.explicit_names)
    pair_idx, signed_idx = explicit_mirror_indices(spec.explicit_names)
    scorer = SegmentLocalDifficultyScorer(
        c_hand=c_hand,
        c_dp=c_dp,
        d_exp=d_exp,
        bottleneck_dim=32,
        hidden_dim=64,
        dropout=0.20,
        init_bias=8.0,
        input_mode=spec.input_mode,
        explicit_pair_indices=pair_idx,
        explicit_signed_indices=signed_idx,
    )
    if not spec.use_simulator:
        return AnalyticalPoolingBaseline(scorer), spec.collapse_to_segments
    sim = DifferentiableGaugeSimulator(
        use_stamina=spec.use_stamina,
        use_soflan_penalty=spec.use_soflan_penalty,
        bisect_steps=bisect_steps,
    )
    return SegmentedDifficultySystem(scorer, sim), spec.collapse_to_segments


def _make_optimizer(model: nn.Module, scorer_lr: float, sim_lr: float) -> torch.optim.Optimizer:
    scorer_decay, scorer_hand, scorer_nodecay, sim_params = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("scorer."):
            if "handedness_proj" in name:
                scorer_hand.append(param)
            elif param.ndim <= 1 or "norm" in name or name.endswith(".bias"):
                scorer_nodecay.append(param)
            else:
                scorer_decay.append(param)
        else:
            sim_params.append(param)
    groups = []
    if scorer_decay:
        groups.append({"params": scorer_decay, "lr": scorer_lr, "weight_decay": 2e-2})
    if scorer_hand:
        groups.append({"params": scorer_hand, "lr": scorer_lr, "weight_decay": 5e-2})
    if scorer_nodecay:
        groups.append({"params": scorer_nodecay, "lr": scorer_lr, "weight_decay": 0.0})
    if sim_params:
        groups.append({"params": sim_params, "lr": sim_lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups)


@torch.no_grad()
def predict_charts(
    model: nn.Module,
    scaler: FoldScaler,
    charts: list[ChartDifficultyCache],
    *,
    collapse_to_segments: bool = False,
    device: str = "cpu",
    return_details: bool = False,
) -> tuple[dict[str, np.ndarray], list[dict] | None]:
    """Run deterministic inference over charts, optionally returning per-unit curves & trajectories."""
    model.eval()
    preds = {g: np.zeros(len(charts), dtype=np.float64) for g in GAUGE_NAMES}
    details: list[dict] | None = [] if return_details else None

    batch_size = 64
    for start in range(0, len(charts), batch_size):
        sub = charts[start : start + batch_size]
        batch, _, _ = scaler.collate(sub, device=device, collapse_to_segments=collapse_to_segments)
        d_t, out = model(batch, return_trajectories=return_details)
        for g in GAUGE_NAMES:
            preds[g][start : start + len(sub)] = out.pred[g].cpu().numpy()

        if details is not None:
            d_np = d_t.cpu().numpy()
            deff_np = out.d_eff.cpu().numpy()
            fat_np = out.fatigue.cpu().numpy()
            for i, ch in enumerate(sub):
                if collapse_to_segments:
                    uniq_segs = np.unique(ch.subunit_segment_idx)
                    seg_pos = np.searchsorted(uniq_segs, ch.subunit_segment_idx)
                    n_s = len(uniq_segs)
                    d_row = d_np[i, :n_s][seg_pos]
                    deff_row = deff_np[i, :n_s][seg_pos]
                    fat_row = fat_np[i, :n_s][seg_pos]
                    trajs = (
                        {
                            g: out.trajectories[g][i, :n_s].cpu().numpy()[seg_pos].tolist()
                            for g in SIM_GAUGE_NAMES
                        }
                        if out.trajectories is not None
                        else None
                    )
                else:
                    t = len(ch.n_judged)
                    d_row = d_np[i, :t]
                    deff_row = deff_np[i, :t]
                    fat_row = fat_np[i, :t]
                    trajs = (
                        {g: out.trajectories[g][i, :t].cpu().numpy().tolist() for g in SIM_GAUGE_NAMES}
                        if out.trajectories is not None
                        else None
                    )
                s_stars = {g: float(out.s_star[g][i].item()) for g in SIM_GAUGE_NAMES}
                pred_i = {g: float(out.pred[g][i].item()) for g in GAUGE_NAMES}
                seg_rollup = rollup_segment_difficulties(
                    d_row, ch.n_judged, ch.subunit_segment_idx, ch.is_rest, len(ch.segments)
                )
                details.append(
                    {
                        "chart_idx": ch.chart_idx,
                        "chart_id": ch.chart_id,
                        "title": ch.title,
                        "diftype": ch.diftype,
                        "split": ch.split,
                        "labels": {
                            k: (None if not np.isfinite(v) else float(v))
                            for k, v in ch.labels.items()
                        },
                        "pred": pred_i,
                        "s_star": s_stars,
                        "d_t": d_row.tolist(),
                        "d_eff": deff_row.tolist(),
                        "fatigue": fat_row.tolist(),
                        "trajectories": trajs,
                        "segment_rollup": seg_rollup,
                    }
                )
    return preds, details


def train_one_fold(
    variant: str,
    tr_charts: list[ChartDifficultyCache],
    va_charts: list[ChartDifficultyCache],
    *,
    seed: int = 42,
    epochs: int = 100,
    batch_size: int = 32,
    scorer_lr: float = 1e-3,
    sim_lr: float = 1.5e-2,
    patience: int = 25,
    bisect_steps: int = 18,
    device: str = "cpu",
    cache_meta: dict | None = None,
) -> tuple[nn.Module, FoldScaler, bool, dict[str, np.ndarray], int]:
    """Train one CV fold with train-fold-only scaling and fold-val early stopping."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    spec = get_variant_spec(variant)
    validate_variant_inputs(spec, tr_charts)
    validate_variant_inputs(spec, va_charts)
    source_names = _source_explicit_names(cache_meta)
    scaler = FoldScaler.fit(
        tr_charts,
        explicit_names=spec.explicit_names,
        source_names=source_names,
        log1p_names=spec.log1p_names,
        exp_std_floor=spec.exp_std_floor,
    )
    c_hand = tr_charts[0].h_1p.shape[1]
    c_dp = tr_charts[0].d_1p.shape[1]
    model, collapse = build_variant_model(
        variant, c_hand=c_hand, c_dp=c_dp, bisect_steps=bisect_steps
    )
    model.to(device)

    opt = _make_optimizer(model, scorer_lr=scorer_lr, sim_lr=sim_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=scorer_lr * 0.05)

    # Pre-collate full training and validation folds once to avoid per-epoch NumPy copies.
    tr_batch_all, tr_targets_all, tr_masks_all = scaler.collate(
        tr_charts, device=device, collapse_to_segments=collapse
    )
    va_batch, va_targets, va_masks = scaler.collate(
        va_charts, device=device, collapse_to_segments=collapse
    )

    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    n_tr = len(tr_charts)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n_tr)
        for s in range(0, n_tr, batch_size):
            idx_t = torch.as_tensor(perm[s : s + batch_size], dtype=torch.long, device=device)
            batch = tr_batch_all.select_rows(idx_t)
            targets = {g: tr_targets_all[g].index_select(0, idx_t) for g in GAUGE_NAMES}
            masks = {g: tr_masks_all[g].index_select(0, idx_t) for g in GAUGE_NAMES}
            if not any(bool(m.any()) for m in masks.values()):
                continue
            opt.zero_grad(set_to_none=True)
            _, out = model(batch)
            loss, _ = multi_gauge_loss(
                out.pred,
                targets,
                masks,
                scaler.target_std,
                cal_reg=model.calibration_reg_loss(),
            )
            if not loss.requires_grad:
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            _, va_out = model(va_batch)
            va_loss, _ = multi_gauge_loss(
                va_out.pred,
                va_targets,
                va_masks,
                scaler.target_std,
                cal_reg=model.calibration_reg_loss(),
            )
            v_val = float(va_loss.item())
        if v_val < best_loss - 1e-5:
            best_loss = v_val
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    va_preds, _ = predict_charts(
        model, scaler, va_charts, collapse_to_segments=collapse, device=device
    )
    return model, scaler, collapse, va_preds, best_epoch


def run_cv_experiment(
    variant: str,
    train_charts: list[ChartDifficultyCache],
    *,
    val_charts: list[ChartDifficultyCache] | None = None,
    n_folds: int = 5,
    seeds: tuple[int, ...] = (42, 43, 44),
    epochs: int = 100,
    batch_size: int = 32,
    patience: int = 25,
    bisect_steps: int = 18,
    device: str = "cpu",
    save_dir: Path | None = None,
    cache_meta: dict | None = None,
) -> dict:
    """Run song-grouped 5-fold CV across seeds, plus optional untouched `val` ensemble eval."""
    if variant == "B0":
        folds = make_song_group_folds(train_charts, n_folds=n_folds)
        oof_preds = {g: np.zeros(len(train_charts), dtype=np.float64) for g in GAUGE_NAMES}
        for tr_idx, va_idx in folds:
            fp = _fit_predict_b0_fold(
                [train_charts[i] for i in tr_idx], [train_charts[i] for i in va_idx]
            )
            for g in GAUGE_NAMES:
                oof_preds[g][va_idx] = fp[g]
        cv_m = compute_metrics(train_charts, oof_preds)
        result: dict = {
            "variant": "B0",
            "seeds": [0],
            "cv_per_seed": [cv_m],
            "cv_mean": cv_m,
            "cv_std": {k: 0.0 for k in cv_m},
            "oof_ensemble_metrics": cv_m,
        }
        if val_charts:
            val_preds = _fit_predict_b0_fold(train_charts, val_charts)
            result["val_ensemble_metrics"] = compute_metrics(val_charts, val_preds)
        return result

    spec = get_variant_spec(variant)
    validate_variant_inputs(spec, train_charts)
    if val_charts:
        validate_variant_inputs(spec, val_charts)

    folds = make_song_group_folds(train_charts, n_folds=n_folds)
    per_seed_metrics: list[dict[str, float]] = []
    oof_seed_preds: list[dict[str, np.ndarray]] = []
    val_seed_metrics: list[dict[str, float]] = []
    val_seed_preds: list[dict[str, np.ndarray]] = []
    best_epochs: list[int] = []
    trained_bundles: list[tuple[int, int, nn.Module, FoldScaler, bool]] = []

    for seed in seeds:
        oof = {g: np.zeros(len(train_charts), dtype=np.float64) for g in GAUGE_NAMES}
        val_acc = (
            {g: np.zeros(len(val_charts), dtype=np.float64) for g in GAUGE_NAMES}
            if val_charts
            else None
        )
        for f_idx, (tr_idx, va_idx) in enumerate(folds):
            tr_sub = [train_charts[i] for i in tr_idx]
            va_sub = [train_charts[i] for i in va_idx]
            model, scaler, collapse, va_preds, ep = train_one_fold(
                variant,
                tr_sub,
                va_sub,
                seed=seed * 100 + f_idx,
                epochs=epochs,
                batch_size=batch_size,
                patience=patience,
                bisect_steps=bisect_steps,
                device=device,
                cache_meta=cache_meta,
            )
            best_epochs.append(ep)
            for g in GAUGE_NAMES:
                oof[g][va_idx] = va_preds[g]
            if val_charts and val_acc is not None:
                vp, _ = predict_charts(
                    model, scaler, val_charts, collapse_to_segments=collapse, device=device
                )
                for g in GAUGE_NAMES:
                    val_acc[g] += vp[g] / n_folds
            if save_dir is not None:
                trained_bundles.append((seed, f_idx, model, scaler, collapse))

        oof_seed_preds.append(oof)
        seed_m = compute_metrics(train_charts, oof)
        per_seed_metrics.append(seed_m)
        print(
            f"  [{variant} seed={seed}] EC {seed_m['ec_mae']:.3f} | HC {seed_m['hc_mae']:.3f} | "
            f"EXH {seed_m['exh_mae']:.3f} | Zasa {seed_m['zasa_mae']:.4f} | "
            f"HC-EC {seed_m['gap_hc_ec_mae']:.3f}",
            flush=True,
        )
        if val_charts and val_acc is not None:
            val_seed_preds.append(val_acc)
            val_seed_metrics.append(compute_metrics(val_charts, val_acc))

    def _agg(m_list: list[dict[str, float]]) -> tuple[dict[str, float], dict[str, float]]:
        keys = list(m_list[0].keys())
        mean = {k: float(np.mean([m[k] for m in m_list])) for k in keys}
        std = {k: float(np.std([m[k] for m in m_list])) for k in keys}
        return mean, std

    cv_mean, cv_std = _agg(per_seed_metrics)
    oof_ens = {
        g: np.mean([p[g] for p in oof_seed_preds], axis=0) for g in GAUGE_NAMES
    }
    res: dict = {
        "variant": variant,
        "seeds": list(seeds),
        "mean_best_epoch": float(np.mean(best_epochs)),
        "cv_per_seed": per_seed_metrics,
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "oof_ensemble_metrics": compute_metrics(train_charts, oof_ens),
    }

    if val_charts and val_seed_preds:
        val_mean, val_std = _agg(val_seed_metrics)
        val_ens = {g: np.mean([p[g] for p in val_seed_preds], axis=0) for g in GAUGE_NAMES}
        res["val_per_seed"] = val_seed_metrics
        res["val_mean"] = val_mean
        res["val_std"] = val_std
        res["val_ensemble_metrics"] = compute_metrics(val_charts, val_ens)

    if save_dir is not None and trained_bundles:
        save_dir.mkdir(parents=True, exist_ok=True)
        # Export detailed per-chart predictions (averaged over all fold/seed models) for HTML report.
        if val_charts:
            _export_ensemble_details(
                trained_bundles, val_charts, save_dir / f"{variant}_val_details.json", device=device
            )
        # Save seed-0 fold-0..4 checkpoints & scalers for reproducibility.
        s0 = seeds[0]
        ckpt_dir = save_dir / f"{variant}_seed{s0}_folds"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        for seed, f_idx, model, scaler, collapse in trained_bundles:
            if seed == s0:
                torch.save(
                    {
                        "variant": variant,
                        "seed": seed,
                        "fold": f_idx,
                        "collapse_to_segments": collapse,
                        "state_dict": model.state_dict(),
                        "scaler": asdict(scaler),
                    },
                    ckpt_dir / f"fold{f_idx}.pt",
                )

    return res


def _export_ensemble_details(
    bundles: list[tuple[int, int, nn.Module, FoldScaler, bool]],
    charts: list[ChartDifficultyCache],
    out_path: Path,
    *,
    device: str = "cpu",
) -> None:
    """Average sub-unit `d_t`, `d_eff`, `fatigue`, predictions, and trajectories across ensemble."""
    n = len(charts)
    n_models = len(bundles)
    acc: list[dict] | None = None

    for _, _, model, scaler, collapse in bundles:
        _, dets = predict_charts(
            model, scaler, charts, collapse_to_segments=collapse, device=device, return_details=True
        )
        assert dets is not None
        if acc is None:
            acc = []
            for d in dets:
                acc.append(
                    {
                        **d,
                        "pred": {k: v / n_models for k, v in d["pred"].items()},
                        "s_star": {k: v / n_models for k, v in d["s_star"].items()},
                        "d_t": np.asarray(d["d_t"], dtype=np.float64) / n_models,
                        "d_eff": np.asarray(d["d_eff"], dtype=np.float64) / n_models,
                        "fatigue": np.asarray(d["fatigue"], dtype=np.float64) / n_models,
                        "trajectories": (
                            {k: np.asarray(v, dtype=np.float64) / n_models for k, v in d["trajectories"].items()}
                            if d["trajectories"] is not None
                            else None
                        ),
                    }
                )
        else:
            for i, d in enumerate(dets):
                for k, v in d["pred"].items():
                    acc[i]["pred"][k] += v / n_models
                for k, v in d["s_star"].items():
                    acc[i]["s_star"][k] += v / n_models
                acc[i]["d_t"] += np.asarray(d["d_t"], dtype=np.float64) / n_models
                acc[i]["d_eff"] += np.asarray(d["d_eff"], dtype=np.float64) / n_models
                acc[i]["fatigue"] += np.asarray(d["fatigue"], dtype=np.float64) / n_models
                if acc[i]["trajectories"] is not None and d["trajectories"] is not None:
                    for k, v in d["trajectories"].items():
                        acc[i]["trajectories"][k] += np.asarray(v, dtype=np.float64) / n_models

    assert acc is not None
    serialized = []
    for i, item in enumerate(acc):
        ch = charts[i]
        d_arr = item["d_t"].astype(np.float32)
        seg_roll = (
            rollup_segment_difficulties(
                d_arr, ch.n_judged, ch.subunit_segment_idx, ch.is_rest, len(ch.segments)
            )
            if len(d_arr) == len(ch.n_judged)
            else []
        )
        serialized.append(
            {
                "chart_idx": item["chart_idx"],
                "chart_id": item["chart_id"],
                "title": item["title"],
                "diftype": item["diftype"],
                "split": item["split"],
                "labels": item["labels"],
                "pred": item["pred"],
                "s_star": item["s_star"],
                "segments": ch.segments,
                "subunit_segment_idx": ch.subunit_segment_idx.tolist(),
                "subunit_start_ms": ch.subunit_start_ms.tolist(),
                "subunit_end_ms": ch.subunit_end_ms.tolist(),
                "n_judged": ch.n_judged.tolist(),
                "duration_s": ch.duration_s.tolist(),
                "hcn_lane_s": ch.hcn_lane_s.tolist(),
                "cn_lane_s": ch.cn_lane_s.tolist(),
                "is_rest": ch.is_rest.tolist(),
                "d_t": [round(float(x), 4) for x in d_arr],
                "d_eff": [round(float(x), 4) for x in item["d_eff"]],
                "fatigue": [round(float(x), 4) for x in item["fatigue"]],
                "trajectories": (
                    {k: [round(float(x), 3) for x in v] for k, v in item["trajectories"].items()}
                    if item["trajectories"] is not None
                    else None
                ),
                "segment_rollup": seg_roll,
            }
        )
    out_path.write_text(json.dumps({"n_charts": n, "charts": serialized}), encoding="utf-8")


def _format_row(res: dict, split_key: str = "cv_mean", std_key: str | None = "cv_std") -> str:
    m = res[split_key]
    s = res.get(std_key) if std_key else None

    def _fmt(k: str, places: int = 3) -> str:
        val = m.get(k, float("nan"))
        if s is None or k not in s or s[k] == 0.0:
            return f"{val:.{places}f}"
        return f"{val:.{places}f}±{s[k]:.{places}f}"

    return (
        f"{res['variant']:4s} | "
        f"EC {_fmt('ec_mae')} | HC {_fmt('hc_mae')} | EXH {_fmt('exh_mae')} | "
        f"Zasa {_fmt('zasa_mae', 4)} | "
        f"HC-EC {_fmt('gap_hc_ec_mae')} | EXH-HC {_fmt('gap_exh_hc_mae')} | "
        f"viol {m.get('order_violation_rate', 0.0)*100:.1f}%"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run DP12 5-fold CV difficulty experiments.")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--variants", nargs="+", default=list(ALL_VARIANTS), choices=list(ALL_VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--bisect-steps", type=int, default=18)
    parser.add_argument("--num-threads", type=int, default=0)
    parser.add_argument("--eval-val", action="store_true", help="Evaluate locked CV ensemble on untouched val.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    charts, cache_meta = load_feature_cache(args.cache_dir)
    train_charts = [ch for ch in charts if ch.split == "train"]
    val_charts = [ch for ch in charts if ch.split == "val"] if args.eval_val else None
    print(
        f"Loaded cache ({cache_meta.get('corpus_fingerprint', '')[:12]}): "
        f"train={len(train_charts)} charts"
        + (f", val={len(val_charts)} charts (lock-in enabled)" if val_charts is not None else " (val untouched)"),
        flush=True,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}
    t0 = time.perf_counter()

    for variant in args.variants:
        vt0 = time.perf_counter()
        res = run_cv_experiment(
            variant,
            train_charts,
            val_charts=val_charts,
            n_folds=args.folds,
            seeds=tuple(args.seeds),
            epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            bisect_steps=args.bisect_steps,
            device=args.device,
            save_dir=out_dir if args.eval_val else None,
            cache_meta=cache_meta,
        )
        summary[variant] = res
        dt = time.perf_counter() - vt0
        print(f"[CV {dt:5.1f}s] {_format_row(res, 'cv_mean', 'cv_std')}", flush=True)
        if val_charts is not None and "val_ensemble_metrics" in res:
            print(f"[VAL ens ] {_format_row(res, 'val_ensemble_metrics', None)}", flush=True)

    payload = {
        "cache_meta": cache_meta,
        "n_train": len(train_charts),
        "n_val": len(val_charts) if val_charts is not None else 0,
        "folds": args.folds,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "elapsed_s": time.perf_counter() - t0,
        "results": summary,
    }
    (out_dir / "cv_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved summary to {out_dir / 'cv_summary.json'} ({payload['elapsed_s']:.1f}s total)")


if __name__ == "__main__":
    main()
