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
from typing import Literal

import numpy as np
import torch
from torch import nn

from iidx_dp.difficulty_features import (
    FEATURE_CACHE_SCHEMA_VERSION,
    FEATURE_EXTRACTION_VERSION,
    ChartDifficultyCache,
    load_feature_cache,
)
from iidx_dp.difficulty_model import (
    AnalyticalPoolingBaseline,
    DEFAULT_GAUGE_WEIGHTS,
    FoldScaler,
    SegmentLocalDifficultyScorer,
    SegmentedDifficultySystem,
    multi_gauge_loss,
    rollup_segment_difficulties,
)
from iidx_dp.difficulty_schema import (
    ALL_VARIANTS,
    EXPLICIT_DIFF_NAMES,
    EXPLICIT_SIGNED_NAMES,
    VariantSpec,
    explicit_mirror_indices,
    explicit_mirror_pairs,
    get_variant_spec,
)
from iidx_dp.gauge_sim import (
    GAUGE_NAMES,
    SIM_GAUGE_NAMES,
    DifferentiableGaugeSimulator,
)

CVProtocol = Literal["fixed", "inner", "outer_early_stop"]
CV_PROTOCOLS: tuple[CVProtocol, ...] = ("fixed", "inner", "outer_early_stop")


def make_song_group_folds(
    charts: list[ChartDifficultyCache],
    n_folds: int = 5,
    *,
    fold_seed: int | None = None,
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
    if fold_seed is None:
        ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    else:
        sorted_keys = sorted(groups.keys())
        perm = np.random.default_rng(int(fold_seed)).permutation(len(sorted_keys))
        rank = {k: int(r) for k, r in zip(sorted_keys, perm.tolist())}
        ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), rank[kv[0]]))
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


def _provenance_from_cache_meta(cache_meta: dict | None) -> dict:
    """Extract the v2 cache provenance fields used by summaries and detailed exports."""
    meta = cache_meta if isinstance(cache_meta, dict) else {}
    schema_version = meta.get("schema_version")
    extraction_version = meta.get("feature_extraction_version")
    return {
        "corpus_fingerprint": meta.get("corpus_fingerprint"),
        "cache_schema_version": (
            int(schema_version)
            if schema_version is not None
            else FEATURE_CACHE_SCHEMA_VERSION
        ),
        "feature_extraction_version": (
            int(extraction_version)
            if extraction_version is not None
            else FEATURE_EXTRACTION_VERSION
        ),
        "checkpoint_sha256": meta.get("checkpoint_sha256"),
        "calibrator_sha256": meta.get("calibrator_sha256"),
        "features_sha256": meta.get("features_sha256"),
    }


def _sanitize_json(obj):
    """Recursively replace non-finite floats with `None` for strict JSON writes."""
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_sanitize_json(v) for v in obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _checkpoint_primitive(obj):
    """Convert nested metadata into `weights_only=True`-safe primitive containers."""
    if isinstance(obj, dict):
        return {str(k): _checkpoint_primitive(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_checkpoint_primitive(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _checkpoint_primitive(obj.tolist())
    return obj


def _chart_has_gauge_updates(ch: ChartDifficultyCache) -> bool:
    if len(ch.n_judged) == 0:
        return False
    active = ~np.asarray(ch.is_rest, dtype=bool)
    return bool(
        np.any(
            active
            & (
                (np.asarray(ch.n_judged, dtype=np.float64) > 0.0)
                | (np.asarray(ch.hcn_lane_s, dtype=np.float64) > 0.0)
            )
        )
    )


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
                        "song_group_id": ch.song_group_id,
                        "title": ch.title,
                        "diftype": ch.diftype,
                        "level": int(ch.level),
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
                        "has_gauge_updates": _chart_has_gauge_updates(ch),
                    }
                )
    return preds, details


def _fit_model(
    variant: str,
    fit_charts: list[ChartDifficultyCache],
    *,
    stop_charts: list[ChartDifficultyCache] | None,
    seed: int,
    epochs: int,
    schedule_epochs: int,
    batch_size: int,
    scorer_lr: float,
    sim_lr: float,
    patience: int,
    bisect_steps: int,
    device: str,
    source_names: tuple[str, ...] = EXPLICIT_DIFF_NAMES,
) -> tuple[nn.Module, FoldScaler, bool, int, int]:
    """Fit one model on `fit_charts`, optionally early-stopping on `stop_charts`.

    Returns `(model, scaler, collapse_to_segments, best_epoch, optimizer_steps)`.
    When `stop_charts` is `None`, no validation batch is built or evaluated and
    the model trains for exactly `epochs` epochs with cosine horizon
    `schedule_epochs`.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    spec = get_variant_spec(variant)
    validate_variant_inputs(spec, fit_charts)
    if stop_charts is not None:
        validate_variant_inputs(spec, stop_charts)

    scaler = FoldScaler.fit(
        fit_charts,
        explicit_names=spec.explicit_names,
        source_names=source_names,
        log1p_names=spec.log1p_names,
        exp_std_floor=spec.exp_std_floor,
    )
    c_hand = fit_charts[0].h_1p.shape[1]
    c_dp = fit_charts[0].d_1p.shape[1]
    model, collapse = build_variant_model(
        variant, c_hand=c_hand, c_dp=c_dp, bisect_steps=bisect_steps
    )
    model.to(device)

    opt = _make_optimizer(model, scorer_lr=scorer_lr, sim_lr=sim_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,
        T_max=max(schedule_epochs, 1),
        eta_min=scorer_lr * 0.05,
    )

    # Pre-collate the training fold once to avoid per-epoch NumPy copies.
    tr_batch_all, tr_targets_all, tr_masks_all = scaler.collate(
        fit_charts, device=device, collapse_to_segments=collapse
    )
    stop_batch = stop_targets = stop_masks = None
    if stop_charts is not None:
        stop_batch, stop_targets, stop_masks = scaler.collate(
            stop_charts, device=device, collapse_to_segments=collapse
        )

    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    optimizer_steps = 0
    n_tr = len(fit_charts)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n_tr)
        for s in range(0, n_tr, batch_size):
            idx_t = torch.as_tensor(
                perm[s : s + batch_size], dtype=torch.long, device=device
            )
            batch = tr_batch_all.select_rows(idx_t)
            targets = {g: tr_targets_all[g].index_select(0, idx_t) for g in GAUGE_NAMES}
            masks = {g: tr_masks_all[g].index_select(0, idx_t) for g in GAUGE_NAMES}
            if not any(bool(m.any()) for m in masks.values()):
                continue
            opt.zero_grad(set_to_none=True)
            _, out = model(batch)
            if not any(
                bool((masks[g] & out.has_gauge_updates).any()) for g in masks
            ):
                continue
            loss, _ = multi_gauge_loss(
                out.pred,
                targets,
                masks,
                scaler.target_std,
                cal_reg=model.calibration_reg_loss(),
                has_gauge_updates=out.has_gauge_updates,
            )
            if not loss.requires_grad:
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            optimizer_steps += 1
        sched.step()

        if stop_batch is not None:
            assert stop_targets is not None and stop_masks is not None
            model.eval()
            with torch.no_grad():
                _, stop_out = model(stop_batch)
                stop_loss, _ = multi_gauge_loss(
                    stop_out.pred,
                    stop_targets,
                    stop_masks,
                    scaler.target_std,
                    cal_reg=model.calibration_reg_loss(),
                    has_gauge_updates=stop_out.has_gauge_updates,
                )
                v_val = float(stop_loss.item())
            if v_val < best_loss - 1e-5:
                best_loss = v_val
                best_epoch = epoch
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

    if stop_charts is None:
        best_epoch = epochs
    elif best_state is not None:
        model.load_state_dict(best_state)
    return model, scaler, collapse, best_epoch, optimizer_steps


def _distinct_song_groups(charts: list[ChartDifficultyCache]) -> set[str]:
    return {ch.song_group_id or ch.chart_id for ch in charts}


def _train_one_fold_with_steps(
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
    cv_protocol: CVProtocol = "fixed",
    inner_folds: int = 4,
) -> tuple[nn.Module, FoldScaler, bool, dict[str, np.ndarray], int, int]:
    """Train one outer fold under the requested CV stopping protocol."""
    if cv_protocol not in CV_PROTOCOLS:
        raise ValueError(f"Unknown cv_protocol: {cv_protocol!r}")
    spec = get_variant_spec(variant)
    validate_variant_inputs(spec, tr_charts)
    source_names = _source_explicit_names(cache_meta)

    if cv_protocol == "fixed":
        model, scaler, collapse, best_epoch, optimizer_steps = _fit_model(
            variant,
            tr_charts,
            stop_charts=None,
            seed=seed,
            epochs=epochs,
            schedule_epochs=epochs,
            batch_size=batch_size,
            scorer_lr=scorer_lr,
            sim_lr=sim_lr,
            patience=patience,
            bisect_steps=bisect_steps,
            device=device,
            source_names=source_names,
        )
    elif cv_protocol == "inner":
        groups = _distinct_song_groups(tr_charts)
        if inner_folds < 2 or len(groups) < inner_folds or len(groups) < 2:
            raise ValueError("Insufficient song groups for inner stopping")
        inner_splits = make_song_group_folds(tr_charts, n_folds=inner_folds)
        inner_idx = seed % inner_folds
        inner_tr_idx, inner_va_idx = inner_splits[inner_idx]
        inner_tr_charts = [tr_charts[i] for i in inner_tr_idx]
        inner_va_charts = [tr_charts[i] for i in inner_va_idx]
        _, _, _, inner_best_epoch, _ = _fit_model(
            variant,
            inner_tr_charts,
            stop_charts=inner_va_charts,
            seed=seed,
            epochs=epochs,
            schedule_epochs=epochs,
            batch_size=batch_size,
            scorer_lr=scorer_lr,
            sim_lr=sim_lr,
            patience=patience,
            bisect_steps=bisect_steps,
            device=device,
            source_names=source_names,
        )
        # Re-initialize with the same seed and refit on the full outer training fold.
        model, scaler, collapse, best_epoch, optimizer_steps = _fit_model(
            variant,
            tr_charts,
            stop_charts=None,
            seed=seed,
            epochs=inner_best_epoch,
            schedule_epochs=epochs,
            batch_size=batch_size,
            scorer_lr=scorer_lr,
            sim_lr=sim_lr,
            patience=patience,
            bisect_steps=bisect_steps,
            device=device,
            source_names=source_names,
        )
    else:  # outer_early_stop (legacy Run 10 selection-biased protocol)
        model, scaler, collapse, best_epoch, optimizer_steps = _fit_model(
            variant,
            tr_charts,
            stop_charts=va_charts,
            seed=seed,
            epochs=epochs,
            schedule_epochs=epochs,
            batch_size=batch_size,
            scorer_lr=scorer_lr,
            sim_lr=sim_lr,
            patience=patience,
            bisect_steps=bisect_steps,
            device=device,
            source_names=source_names,
        )

    validate_variant_inputs(spec, va_charts)
    va_preds, _ = predict_charts(
        model, scaler, va_charts, collapse_to_segments=collapse, device=device
    )
    return model, scaler, collapse, va_preds, best_epoch, optimizer_steps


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
    cv_protocol: CVProtocol = "fixed",
    inner_folds: int = 4,
) -> tuple[nn.Module, FoldScaler, bool, dict[str, np.ndarray], int]:
    """Train one CV fold with train-fold-only scaling and the chosen CV protocol."""
    model, scaler, collapse, va_preds, best_epoch, _ = _train_one_fold_with_steps(
        variant,
        tr_charts,
        va_charts,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        scorer_lr=scorer_lr,
        sim_lr=sim_lr,
        patience=patience,
        bisect_steps=bisect_steps,
        device=device,
        cache_meta=cache_meta,
        cv_protocol=cv_protocol,
        inner_folds=inner_folds,
    )
    return model, scaler, collapse, va_preds, best_epoch


def _fold_assignments_summary(
    folds: list[tuple[list[int], list[int]]],
    train_charts: list[ChartDifficultyCache],
) -> list[dict]:
    """Serialize outer fold assignments for provenance/reproducibility."""
    rows: list[dict] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        rows.append(
            {
                "fold": int(fold_idx),
                "train_indices": [int(i) for i in tr_idx],
                "val_indices": [int(i) for i in va_idx],
                "train_chart_ids": [train_charts[i].chart_id for i in tr_idx],
                "val_chart_ids": [train_charts[i].chart_id for i in va_idx],
                "val_song_group_ids": sorted(
                    {train_charts[i].song_group_id or train_charts[i].chart_id for i in va_idx}
                ),
            }
        )
    return rows


def _variant_metadata(
    spec: VariantSpec,
    folds: list[tuple[list[int], list[int]]],
    train_charts: list[ChartDifficultyCache],
    best_epochs: list[int],
    optimizer_steps: list[int],
) -> dict:
    """Complete per-variant run metadata recorded in `cv_summary.json`."""
    return {
        "explicit_names": list(spec.explicit_names),
        "explicit_dim": len(spec.explicit_names),
        "explicit_pairs": [list(pair) for pair in explicit_mirror_pairs(spec.explicit_names)],
        "explicit_signed_names": list(EXPLICIT_SIGNED_NAMES),
        "log1p_names": list(spec.log1p_names),
        "exp_std_floor": float(spec.exp_std_floor),
        "input_mode": spec.input_mode,
        "use_stamina": bool(spec.use_stamina),
        "use_soflan_penalty": bool(spec.use_soflan_penalty),
        "collapse_to_segments": bool(spec.collapse_to_segments),
        "use_simulator": bool(spec.use_simulator),
        "fold_assignments": _fold_assignments_summary(folds, train_charts),
        "best_epochs": [int(epoch) for epoch in best_epochs],
        "optimizer_steps": [int(steps) for steps in optimizer_steps],
    }


def _expand_to_subunit_length(values, chart: ChartDifficultyCache) -> np.ndarray:
    """Expand collapsed segment-level curves back to original sub-unit length."""
    arr = np.asarray(values, dtype=np.float64)
    t = len(chart.n_judged)
    if arr.ndim == 1 and arr.shape[0] == t:
        return arr
    if arr.ndim == 1:
        uniq_segs = np.unique(chart.subunit_segment_idx)
        if arr.shape[0] == len(uniq_segs):
            seg_pos = np.searchsorted(uniq_segs, chart.subunit_segment_idx)
            return arr[seg_pos]
    return arr


def _aggregate_chart_details(
    chart: ChartDifficultyCache,
    details: list[dict],
) -> dict:
    """Average per-model chart details in `float64` without rounding for export."""
    if not details:
        raise ValueError("Cannot aggregate empty chart details")
    n_models = len(details)

    def _mean_scalar_map(key: str, keys: tuple[str, ...]) -> dict[str, float] | None:
        if any(d.get(key) is None for d in details):
            return None
        out: dict[str, float] = {}
        for gauge in keys:
            vals = [
                float(d[key][gauge])
                for d in details
                if isinstance(d.get(key), dict)
                and d[key].get(gauge) is not None
            ]
            out[gauge] = (
                float(np.mean(np.asarray(vals, dtype=np.float64)))
                if vals
                else float("nan")
            )
        return out

    pred = _mean_scalar_map("pred", GAUGE_NAMES)
    assert pred is not None
    s_star = _mean_scalar_map("s_star", SIM_GAUGE_NAMES)

    def _mean_timeline(key: str) -> np.ndarray | None:
        if any(d.get(key) is None for d in details):
            return None
        arrs = [_expand_to_subunit_length(d[key], chart) for d in details]
        return np.stack(arrs, axis=0).mean(axis=0, dtype=np.float64)

    d_t = _mean_timeline("d_t")
    d_eff = _mean_timeline("d_eff")
    fatigue = _mean_timeline("fatigue")

    trajectories: dict[str, list[float]] | None
    if any(d.get("trajectories") is None for d in details):
        trajectories = None
    else:
        gauge_keys: list[str] = list(SIM_GAUGE_NAMES)
        for item in details:
            for gauge in item["trajectories"]:
                if gauge not in gauge_keys:
                    gauge_keys.append(gauge)
        trajectories = {}
        for gauge in gauge_keys:
            if any(gauge not in d["trajectories"] for d in details):
                continue
            arrs = [
                _expand_to_subunit_length(d["trajectories"][gauge], chart)
                for d in details
            ]
            trajectories[gauge] = (
                np.stack(arrs, axis=0).mean(axis=0, dtype=np.float64).tolist()
            )

    if d_t is not None and len(d_t) == len(chart.n_judged):
        seg_rollup = rollup_segment_difficulties(
            d_t,
            chart.n_judged,
            chart.subunit_segment_idx,
            chart.is_rest,
            len(chart.segments),
        )
    else:
        seg_rollup = []

    labels = {
        str(k): (
            None
            if v is None or not math.isfinite(float(v))
            else float(v)
        )
        for k, v in chart.labels.items()
    }
    return {
        "chart_idx": int(chart.chart_idx),
        "chart_id": chart.chart_id,
        "song_group_id": chart.song_group_id,
        "title": chart.title,
        "diftype": chart.diftype,
        "level": int(chart.level),
        "split": chart.split,
        "labels": labels,
        "pred": pred,
        "s_star": s_star,
        "segments": chart.segments,
        "subunit_segment_idx": chart.subunit_segment_idx.tolist(),
        "subunit_start_ms": chart.subunit_start_ms.tolist(),
        "subunit_end_ms": chart.subunit_end_ms.tolist(),
        "n_judged": chart.n_judged.tolist(),
        "duration_s": chart.duration_s.tolist(),
        "hcn_lane_s": chart.hcn_lane_s.tolist(),
        "cn_lane_s": chart.cn_lane_s.tolist(),
        "is_rest": chart.is_rest.tolist(),
        "d_t": None if d_t is None else d_t.tolist(),
        "d_eff": None if d_eff is None else d_eff.tolist(),
        "fatigue": None if fatigue is None else fatigue.tolist(),
        "trajectories": trajectories,
        "segment_rollup": seg_rollup,
        "has_gauge_updates": _chart_has_gauge_updates(chart),
        "n_models": int(n_models),
    }


def _write_details_json(
    out_path: Path,
    *,
    prediction_split: str,
    variant: str,
    chart_entries: list[dict],
    seeds: list[int] | tuple[int, ...],
    n_folds: int,
    cache_meta: dict | None,
    cv_protocol: CVProtocol,
    fold_seed: int | None = None,
) -> None:
    prov = _provenance_from_cache_meta(cache_meta)
    payload = {
        "details_schema_version": 2,
        "variant": variant,
        "prediction_split": prediction_split,
        "corpus_fingerprint": prov["corpus_fingerprint"],
        "cache_schema_version": FEATURE_CACHE_SCHEMA_VERSION,
        "feature_extraction_version": FEATURE_EXTRACTION_VERSION,
        "checkpoint_sha256": prov["checkpoint_sha256"],
        "calibrator_sha256": prov["calibrator_sha256"],
        "features_sha256": prov["features_sha256"],
        "cv_protocol": cv_protocol,
        "selection_biased": cv_protocol == "outer_early_stop",
        "seeds": [int(s) for s in seeds],
        "folds": int(n_folds),
        "fold_seed": None if fold_seed is None else int(fold_seed),
        "n_charts": len(chart_entries),
        "charts": chart_entries,
    }
    out_path.write_text(
        json.dumps(_sanitize_json(payload), indent=2, allow_nan=False),
        encoding="utf-8",
    )


def _scaler_to_checkpoint(scaler: FoldScaler) -> dict:
    """Convert `FoldScaler` arrays to CPU tensors for `weights_only=True` loading."""
    raw = asdict(scaler)

    def _tensor(arr) -> torch.Tensor:
        return torch.from_numpy(np.array(arr, copy=True))

    return {
        "h_mean": _tensor(raw["h_mean"]),
        "d_mean": _tensor(raw["d_mean"]),
        "exp_mean": _tensor(raw["exp_mean"]),
        "exp_std": _tensor(raw["exp_std"]),
        "target_std": {str(k): float(v) for k, v in raw["target_std"].items()},
        "explicit_names": [str(name) for name in raw["explicit_names"]],
        "source_indices": [int(idx) for idx in raw["source_indices"]],
        "clip_z": float(raw["clip_z"]),
        "log1p_indices": [int(idx) for idx in raw["log1p_indices"]],
        "exp_std_floor": float(raw["exp_std_floor"]),
    }


def _save_fold_checkpoint(
    out_path: Path,
    *,
    variant: str,
    spec: VariantSpec,
    model: nn.Module,
    scaler: FoldScaler,
    collapse: bool,
    seed: int,
    fold: int,
    training_seed: int,
    best_epoch: int,
    optimizer_steps: int,
    train_charts: list[ChartDifficultyCache],
    holdout_charts: list[ChartDifficultyCache],
    cache_meta: dict | None,
    run_config: dict,
    c_hand: int,
    c_dp: int,
    bisect_steps: int,
) -> None:
    """Save one seed/fold checkpoint immediately after training that fold."""
    prov = _provenance_from_cache_meta(cache_meta)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_config = {
        "variant": variant,
        "c_hand": int(c_hand),
        "c_dp": int(c_dp),
        "d_exp": len(spec.explicit_names),
        "input_mode": spec.input_mode,
        "bottleneck_dim": 32,
        "hidden_dim": 64,
        "dropout": 0.20,
        "init_bias": 8.0,
        "use_stamina": bool(spec.use_stamina),
        "use_soflan_penalty": bool(spec.use_soflan_penalty),
        "use_simulator": bool(spec.use_simulator),
        "bisect_steps": int(bisect_steps),
    }
    payload = {
        "checkpoint_schema_version": 2,
        "variant": variant,
        "seed": int(seed),
        "fold": int(fold),
        "training_seed": int(training_seed),
        "best_epoch": int(best_epoch),
        "optimizer_steps": int(optimizer_steps),
        "model_config": model_config,
        "variant_spec": _checkpoint_primitive(asdict(spec)),
        "state_dict": {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        },
        "scaler": _scaler_to_checkpoint(scaler),
        "collapse_to_segments": bool(collapse),
        "corpus_fingerprint": prov["corpus_fingerprint"],
        "cache_schema_version": FEATURE_CACHE_SCHEMA_VERSION,
        "features_sha256": prov["features_sha256"],
        "train_chart_ids": [ch.chart_id for ch in train_charts],
        "holdout_chart_ids": [ch.chart_id for ch in holdout_charts],
        "run_config": _checkpoint_primitive(run_config),
    }
    torch.save(payload, out_path)


def run_cv_experiment(
    variant: str,
    train_charts: list[ChartDifficultyCache],
    *,
    val_charts: list[ChartDifficultyCache] | None = None,
    n_folds: int = 5,
    fold_seed: int | None = None,
    seeds: tuple[int, ...] = (42, 43, 44),
    epochs: int = 100,
    batch_size: int = 32,
    patience: int = 25,
    bisect_steps: int = 18,
    device: str = "cpu",
    save_dir: Path | None = None,
    cache_meta: dict | None = None,
    cv_protocol: CVProtocol = "fixed",
    inner_folds: int = 4,
    export_oof: bool = False,
    save_checkpoints: bool = False,
    scorer_lr: float = 1e-3,
    sim_lr: float = 1.5e-2,
) -> dict:
    """Run song-grouped 5-fold CV across seeds, plus optional untouched `val` ensemble eval."""
    if cv_protocol not in CV_PROTOCOLS:
        raise ValueError(f"Unknown cv_protocol: {cv_protocol!r}")
    if val_charts is not None:
        train_groups = _distinct_song_groups(train_charts)
        val_groups = _distinct_song_groups(val_charts)
        overlap = train_groups & val_groups
        if overlap:
            raise ValueError(
                "Song-group overlap between train_charts and val_charts: "
                f"{sorted(overlap)[:5]}"
            )
    if save_dir is not None:
        save_dir = Path(save_dir)

    if variant == "B0":
        folds = make_song_group_folds(train_charts, n_folds=n_folds, fold_seed=fold_seed)
        oof_preds = {g: np.zeros(len(train_charts), dtype=np.float64) for g in GAUGE_NAMES}
        chart_fold: dict[int, int] = {}
        for f_idx, (tr_idx, va_idx) in enumerate(folds):
            fp = _fit_predict_b0_fold(
                [train_charts[i] for i in tr_idx], [train_charts[i] for i in va_idx]
            )
            for g in GAUGE_NAMES:
                oof_preds[g][va_idx] = fp[g]
            for i in va_idx:
                chart_fold[i] = f_idx
        cv_m = compute_metrics(train_charts, oof_preds)
        result: dict = {
            "variant": "B0",
            "seeds": [0],
            "cv_per_seed": [cv_m],
            "cv_mean": cv_m,
            "cv_std": {k: 0.0 for k in cv_m},
            "oof_ensemble_metrics": cv_m,
        }
        source_names_b0 = _source_explicit_names(cache_meta)
        result.update(
            {
                "explicit_names": list(source_names_b0),
                "explicit_dim": len(source_names_b0),
                "explicit_pairs": [
                    list(pair) for pair in explicit_mirror_pairs(source_names_b0)
                ],
                "explicit_signed_names": list(EXPLICIT_SIGNED_NAMES),
                "log1p_names": [],
                "exp_std_floor": 1e-3,
                "input_mode": "chart_ridge",
                "use_stamina": False,
                "use_soflan_penalty": False,
                "collapse_to_segments": False,
                "use_simulator": False,
                "fold_assignments": _fold_assignments_summary(folds, train_charts),
                "best_epochs": [],
                "optimizer_steps": [],
                "cv_protocol": cv_protocol,
                "selection_biased": cv_protocol == "outer_early_stop",
            }
        )
        val_preds = None
        if val_charts:
            val_preds = _fit_predict_b0_fold(train_charts, val_charts)
            result["val_ensemble_metrics"] = compute_metrics(val_charts, val_preds)
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            if export_oof:
                entries: list[dict] = []
                for i, ch in enumerate(train_charts):
                    detail = {
                        "pred": {g: float(oof_preds[g][i]) for g in GAUGE_NAMES},
                        "s_star": None,
                        "d_t": None,
                        "d_eff": None,
                        "fatigue": None,
                        "trajectories": None,
                    }
                    entry = _aggregate_chart_details(ch, [detail])
                    entry["fold"] = int(chart_fold[i])
                    entry["model_seeds"] = [0]
                    entry["seeds"] = [0]
                    entry["n_models"] = 1
                    entries.append(entry)
                _write_details_json(
                    save_dir / f"{variant}_train_oof_details.json",
                    prediction_split="train-OOF",
                    variant=variant,
                    chart_entries=entries,
                    seeds=[0],
                    n_folds=n_folds,
                    cache_meta=cache_meta,
                    cv_protocol=cv_protocol,
                    fold_seed=fold_seed,
                )
            if val_charts and val_preds is not None:
                entries = []
                for j, ch in enumerate(val_charts):
                    detail = {
                        "pred": {g: float(val_preds[g][j]) for g in GAUGE_NAMES},
                        "s_star": None,
                        "d_t": None,
                        "d_eff": None,
                        "fatigue": None,
                        "trajectories": None,
                    }
                    entry = _aggregate_chart_details(ch, [detail])
                    entry["fold"] = None
                    entry["model_seeds"] = [0]
                    entry["seeds"] = [0]
                    entry["n_models"] = 1
                    entries.append(entry)
                _write_details_json(
                    save_dir / f"{variant}_val_details.json",
                    prediction_split="val",
                    variant=variant,
                    chart_entries=entries,
                    seeds=[0],
                    n_folds=n_folds,
                    cache_meta=cache_meta,
                    cv_protocol=cv_protocol,
                    fold_seed=fold_seed,
                )
        return result

    spec = get_variant_spec(variant)
    validate_variant_inputs(spec, train_charts)
    if val_charts:
        validate_variant_inputs(spec, val_charts)

    folds = make_song_group_folds(train_charts, n_folds=n_folds, fold_seed=fold_seed)
    chart_fold: dict[int, int] = {}
    for f_idx, (_, va_idx) in enumerate(folds):
        for i in va_idx:
            chart_fold[i] = f_idx
    per_seed_metrics: list[dict[str, float]] = []
    oof_seed_preds: list[dict[str, np.ndarray]] = []
    val_seed_metrics: list[dict[str, float]] = []
    val_seed_preds: list[dict[str, np.ndarray]] = []
    best_epochs: list[int] = []
    optimizer_steps: list[int] = []
    oof_details_by_chart: list[list[dict]] | None = (
        [[] for _ in range(len(train_charts))]
        if (save_dir is not None and export_oof)
        else None
    )
    val_details_by_chart: list[list[dict]] | None = (
        [[] for _ in range(len(val_charts))]
        if (save_dir is not None and val_charts)
        else None
    )
    c_hand = int(train_charts[0].h_1p.shape[1])
    c_dp = int(train_charts[0].d_1p.shape[1])
    run_config = {
        "variant": variant,
        "cv_protocol": cv_protocol,
        "selection_biased": cv_protocol == "outer_early_stop",
        "inner_folds": inner_folds,
        "seeds": list(seeds),
        "n_folds": n_folds,
        "fold_seed": None if fold_seed is None else int(fold_seed),
        "epochs": epochs,
        "batch_size": batch_size,
        "patience": patience,
        "bisect_steps": bisect_steps,
        "scorer_lr": scorer_lr,
        "sim_lr": sim_lr,
        "device": device,
    }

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
            training_seed = int(seed) * 100 + int(f_idx)
            model, scaler, collapse, va_preds, ep, opt_steps = (
                _train_one_fold_with_steps(
                    variant,
                    tr_sub,
                    va_sub,
                    seed=training_seed,
                    epochs=epochs,
                    batch_size=batch_size,
                    scorer_lr=scorer_lr,
                    sim_lr=sim_lr,
                    patience=patience,
                    bisect_steps=bisect_steps,
                    device=device,
                    cache_meta=cache_meta,
                    cv_protocol=cv_protocol,
                    inner_folds=inner_folds,
                )
            )
            best_epochs.append(ep)
            optimizer_steps.append(opt_steps)
            for g in GAUGE_NAMES:
                oof[g][va_idx] = va_preds[g]
            if oof_details_by_chart is not None:
                _, dets = predict_charts(
                    model,
                    scaler,
                    va_sub,
                    collapse_to_segments=collapse,
                    device=device,
                    return_details=True,
                )
                assert dets is not None
                for local_i, global_i in enumerate(va_idx):
                    oof_details_by_chart[global_i].append(dets[local_i])
            if val_charts and val_acc is not None:
                if val_details_by_chart is not None:
                    vp, vdets = predict_charts(
                        model,
                        scaler,
                        val_charts,
                        collapse_to_segments=collapse,
                        device=device,
                        return_details=True,
                    )
                    assert vdets is not None
                    for j, det in enumerate(vdets):
                        val_details_by_chart[j].append(det)
                else:
                    vp, _ = predict_charts(
                        model,
                        scaler,
                        val_charts,
                        collapse_to_segments=collapse,
                        device=device,
                    )
                for g in GAUGE_NAMES:
                    val_acc[g] += vp[g] / n_folds
            if save_dir is not None and save_checkpoints:
                _save_fold_checkpoint(
                    save_dir / f"{variant}_seed{seed}_folds" / f"fold{f_idx}.pt",
                    variant=variant,
                    spec=spec,
                    model=model,
                    scaler=scaler,
                    collapse=collapse,
                    seed=int(seed),
                    fold=int(f_idx),
                    training_seed=training_seed,
                    best_epoch=int(ep),
                    optimizer_steps=int(opt_steps),
                    train_charts=tr_sub,
                    holdout_charts=va_sub,
                    cache_meta=cache_meta,
                    run_config=run_config,
                    c_hand=c_hand,
                    c_dp=c_dp,
                    bisect_steps=bisect_steps,
                )
            del model, scaler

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
        **_variant_metadata(spec, folds, train_charts, best_epochs, optimizer_steps),
        "cv_protocol": cv_protocol,
        "selection_biased": cv_protocol == "outer_early_stop",
    }

    if val_charts and val_seed_preds:
        val_mean, val_std = _agg(val_seed_metrics)
        val_ens = {g: np.mean([p[g] for p in val_seed_preds], axis=0) for g in GAUGE_NAMES}
        res["val_per_seed"] = val_seed_metrics
        res["val_mean"] = val_mean
        res["val_std"] = val_std
        res["val_ensemble_metrics"] = compute_metrics(val_charts, val_ens)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        if export_oof and oof_details_by_chart is not None:
            entries = []
            for i, ch in enumerate(train_charts):
                dets = oof_details_by_chart[i]
                entry = _aggregate_chart_details(ch, dets)
                fold_i = int(chart_fold[i])
                entry["fold"] = fold_i
                entry["model_seeds"] = [
                    int(s) * 100 + fold_i for s in seeds
                ]
                entry["n_models"] = len(dets)
                entries.append(entry)
            _write_details_json(
                save_dir / f"{variant}_train_oof_details.json",
                prediction_split="train-OOF",
                variant=variant,
                chart_entries=entries,
                seeds=seeds,
                n_folds=n_folds,
                cache_meta=cache_meta,
                cv_protocol=cv_protocol,
                fold_seed=fold_seed,
            )
        if val_charts and val_details_by_chart is not None:
            entries = []
            val_model_seeds = [
                int(s) * 100 + f_idx
                for s in seeds
                for f_idx in range(n_folds)
            ]
            for j, ch in enumerate(val_charts):
                dets = val_details_by_chart[j]
                entry = _aggregate_chart_details(ch, dets)
                entry["fold"] = None
                entry["model_seeds"] = list(val_model_seeds)
                entry["n_models"] = len(dets)
                entries.append(entry)
            _write_details_json(
                save_dir / f"{variant}_val_details.json",
                prediction_split="val",
                variant=variant,
                chart_entries=entries,
                seeds=seeds,
                n_folds=n_folds,
                cache_meta=cache_meta,
                cv_protocol=cv_protocol,
                fold_seed=fold_seed,
            )

    return res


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
    parser.add_argument("--fold-seed", type=int, default=None, help="Optional RNG seed for outer song-group fold permutation.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--bisect-steps", type=int, default=18)
    parser.add_argument("--num-threads", type=int, default=0)
    parser.add_argument("--eval-val", action="store_true", help="Evaluate locked CV ensemble on untouched val.")
    parser.add_argument(
        "--cv-protocol",
        choices=("fixed", "inner", "outer_early_stop"),
        default="fixed",
        help="CV stopping protocol: fixed epochs, inner-holdout early stop, or legacy outer early stop.",
    )
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument(
        "--export-oof",
        action="store_true",
        help="Export train-OOF detailed chart curves using only models that excluded each chart.",
    )
    parser.add_argument(
        "--save-checkpoints",
        action="store_true",
        help="Save every seed x fold model checkpoint, scaler, and provenance.",
    )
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
            fold_seed=args.fold_seed,
            seeds=tuple(args.seeds),
            epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            bisect_steps=args.bisect_steps,
            device=args.device,
            save_dir=out_dir,
            cache_meta=cache_meta,
            cv_protocol=args.cv_protocol,
            inner_folds=args.inner_folds,
            export_oof=args.export_oof,
            save_checkpoints=args.save_checkpoints,
        )
        summary[variant] = res
        dt = time.perf_counter() - vt0
        print(f"[CV {dt:5.1f}s] {_format_row(res, 'cv_mean', 'cv_std')}", flush=True)
        if val_charts is not None and "val_ensemble_metrics" in res:
            print(f"[VAL ens ] {_format_row(res, 'val_ensemble_metrics', None)}", flush=True)

    prov = _provenance_from_cache_meta(cache_meta)
    payload = {
        "run_schema_version": 2,
        "cache_meta": cache_meta,
        "corpus_fingerprint": prov["corpus_fingerprint"],
        "feature_cache_schema_version": prov["cache_schema_version"],
        "feature_extraction_version": prov["feature_extraction_version"],
        "checkpoint_sha256": prov["checkpoint_sha256"],
        "calibrator_sha256": prov["calibrator_sha256"],
        "features_sha256": prov["features_sha256"],
        "variants": list(args.variants),
        "seeds": list(args.seeds),
        "folds": args.folds,
        "fold_seed": args.fold_seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "patience": args.patience,
        "bisect_steps": args.bisect_steps,
        "cv_protocol": args.cv_protocol,
        "inner_folds": args.inner_folds,
        "selection_biased": args.cv_protocol == "outer_early_stop",
        "scorer_lr": 1e-3,
        "sim_lr": 1.5e-2,
        "weight_decay": 2e-2,
        "clip_z": 6.0,
        "gauge_weights": dict(DEFAULT_GAUGE_WEIGHTS),
        "huber_delta": 0.5,
        "lambda_gap": 0.25,
        "lambda_cal": 0.005,
        "device": args.device,
        "num_threads": args.num_threads,
        "n_train": len(train_charts),
        "n_val": len(val_charts) if val_charts is not None else 0,
        "eval_val": val_charts is not None,
        "elapsed_s": time.perf_counter() - t0,
        "results": summary,
    }
    (out_dir / "cv_summary.json").write_text(
        json.dumps(_sanitize_json(payload), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Saved summary to {out_dir / 'cv_summary.json'} ({payload['elapsed_s']:.1f}s total)")


if __name__ == "__main__":
    main()
