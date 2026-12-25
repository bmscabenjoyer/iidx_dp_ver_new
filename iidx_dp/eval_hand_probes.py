"""Frozen single-hand synthetic pattern probes with optional train-only centering.

Implements the lane-deconfounded player-observation probes from docs/HAND_MAE_HANDOFF.md
directly on raw ChartEvents (no 10 ms grid round trip). Keep synthetic probe results
strictly separate from reconstruction loss and human judgments.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from iidx_dp.corpus import (
    HOLD_ACTIVE,
    HOLD_END,
    HOLD_KIND_SHIFT,
    HOLD_START,
    RAW_DP_LANES,
    TAP,
    ChartEvents,
    Corpus,
)
from iidx_dp.hand_masking import HandInputs, extract_hand, mask_hand
from iidx_dp.hand_model import HandModel, collate_inputs
from iidx_dp.hand_readout import (
    DEFAULT_HOLD_WEIGHT,
    HandReadoutCalibrator,
    extract_hand_sequences,
    factorized_hand_similarity,
    fit_hand_readout_from_corpus,
    sample_train_unmasked_inputs,
)
from iidx_dp.model import _masked_mean_max_pool


@dataclass(frozen=True)
class HandProbeTriplet:
    name: str
    anchor: HandInputs
    positive: HandInputs
    negative: HandInputs


def _make_probe_inputs(
    notes: list[tuple[float, list[int]]],
    *,
    bpm: float = 150.0,
    holds: list[tuple[int, int, int, int]] | None = None,
) -> HandInputs:
    times = np.array([t for t, _ in notes], dtype=np.float64)
    lanes = np.zeros((len(times), RAW_DP_LANES), dtype=np.uint8)
    for i, (_, cols) in enumerate(notes):
        for col in cols:
            lanes[i, col] = TAP
    if holds:
        for start_i, end_i, col, kind in holds:
            shift = kind << HOLD_KIND_SHIFT
            lanes[start_i, col] = np.uint8(int(HOLD_START) | shift)
            if end_i > start_i + 1:
                lanes[start_i + 1 : end_i, col] = np.uint8(int(HOLD_ACTIVE) | shift)
            lanes[end_i, col] = np.uint8(int(HOLD_END) | shift)
    beats = times * (bpm / 60_000.0)
    ev = ChartEvents(
        "probe", lanes, times, beats,
        np.array([0.0], dtype=np.float64), np.array([bpm], dtype=np.float64),
        np.zeros(RAW_DP_LANES, dtype=np.uint8),
    )
    crop = extract_hand(ev, 0, 0.0, float(times[-1]) + 100.0)
    return mask_hand(crop, "placement", np.zeros(len(crop.taps), dtype=bool)).inputs


def build_hand_observation_probes() -> list[HandProbeTriplet]:
    """Build 6 controlled one-hand pattern probes matching docs/HAND_MAE_HANDOFF.md.

    CN and HCN share identical physical hand motion and are merged for pattern
    similarity (reserved for downstream difficulty), so hold evaluation focuses
    on hold presence vs. tap-only without lane-shift confounds.
    """
    probes: list[HandProbeTriplet] = []

    # 1. Hold presence vs. tap-only without lane-shift confounds.
    t8 = [i * 200.0 for i in range(32)]
    base_notes = [(t, [5 if i % 2 == 0 else 7]) for i, t in enumerate(t8)]
    fast_notes = [(i * 190.0, [5 if i % 2 == 0 else 7]) for i in range(32)]
    tap_only = [(t, ([1, 5] if i % 8 == 0 else ([5] if i % 2 == 0 else [7]))) for i, t in enumerate(t8)]
    cn_holds = [(b, b + 6, 1, 0) for b in range(0, 32, 8)]
    probes.append(HandProbeTriplet(
        "hold_cn_vs_tap_same_lanes",
        _make_probe_inputs(base_notes, bpm=150.0, holds=cn_holds),
        _make_probe_inputs(fast_notes, bpm=157.9, holds=cn_holds),
        _make_probe_inputs(tap_only, bpm=150.0),
    ))

    # 3. Shifted staircase (order preserved) vs reordered identical chords.
    sc_anchor = [(i * 100.0, [[1, 3], [2, 4], [3, 5]][i % 3]) for i in range(24)]
    sc_shifted = [(i * 100.0, [[3, 5], [4, 6], [5, 7]][i % 3]) for i in range(24)]
    sc_reordered = [(i * 100.0, [[1, 3], [3, 5], [2, 4]][i % 3]) for i in range(24)]
    probes.append(HandProbeTriplet(
        "shifted_stair_vs_reordered_chords",
        _make_probe_inputs(sc_anchor),
        _make_probe_inputs(sc_shifted),
        _make_probe_inputs(sc_reordered),
    ))

    # 4. Physical-time speed: +8% spacing vs +37% faster spacing on identical stair.
    stair = lambda step_ms: [(i * step_ms, [1 + (i % 7)]) for i in range(32)]
    probes.append(HandProbeTriplet(
        "tempo_8pct_vs_37pct_ms",
        _make_probe_inputs(stair(100.0), bpm=150.0),
        _make_probe_inputs(stair(92.6), bpm=162.0),
        _make_probe_inputs(stair(73.2), bpm=205.0),
    ))

    # 5. Trill length at fixed 100 ms rate: 16 vs 12 vs 4.
    trill = lambda n: [(i * 100.0, [2 if i % 2 == 0 else 3]) for i in range(n)]
    probes.append(HandProbeTriplet(
        "trill_length_16_vs_12_vs_4",
        _make_probe_inputs(trill(16)),
        _make_probe_inputs(trill(12)),
        _make_probe_inputs(trill(4)),
    ))

    # 6. Fast scratch return (300/100 ms) vs fast entry (100/300 ms).
    def scr_pattern(gap_in: float, gap_out: float) -> list[tuple[float, list[int]]]:
        out, t = [], 0.0
        for _ in range(8):
            out.append((t, [2, 4]))
            t += gap_in
            out.append((t, [0]))
            t += gap_out
            out.append((t, [3, 5]))
            t += 400.0
        return out

    probes.append(HandProbeTriplet(
        "scratch_return_vs_entry",
        _make_probe_inputs(scr_pattern(300.0, 100.0)),
        _make_probe_inputs(scr_pattern(280.0, 110.0)),
        _make_probe_inputs(scr_pattern(100.0, 300.0)),
    ))

    # 7. Distant scratch chord geometry: S+7 closer to S+6 than S+1.
    scr_chord = lambda key: [(i * 200.0, [0, key] if i % 2 == 0 else [2, 4]) for i in range(16)]
    probes.append(HandProbeTriplet(
        "muri_S+7_vs_S+6_vs_S+1",
        _make_probe_inputs(scr_chord(7)),
        _make_probe_inputs(scr_chord(6)),
        _make_probe_inputs(scr_chord(1)),
    ))
    return probes


@torch.inference_mode()
def encode_pooled_inputs(
    model: HandModel,
    rows: list[HandInputs],
    *,
    axis: str = "context",
    batch_size: int = 32,
) -> np.ndarray:
    """Encode unmasked HandInputs into mean+max pooled float64 vectors."""
    if axis not in ("local", "mid", "context"):
        raise ValueError(f'axis must be "local", "mid", or "context", got {axis!r}')
    device = next(model.parameters()).device
    training = model.training
    model.eval()
    chunks = []
    try:
        for start in range(0, len(rows), batch_size):
            batch = collate_inputs(rows[start : start + batch_size], device)
            out = model(batch)
            if axis == "mid":
                if out.mid is None:
                    raise ValueError('axis="mid" requires HandModel with transformer_layers >= 2')
                hidden = out.mid
            else:
                hidden = getattr(out, axis)
            pooled = _masked_mean_max_pool(hidden, batch.valid)
            chunks.append(pooled.cpu().numpy().astype(np.float64))
    finally:
        model.train(training)
    return np.concatenate(chunks, axis=0)


def fit_train_center(
    model: HandModel,
    corpus: Corpus,
    *,
    axis: str = "context",
    n_crops: int = 256,
    seed: int = 20261225,
) -> np.ndarray:
    """Fit mean vector strictly on unmasked IIDX DP10-12 train crops."""
    inputs = sample_train_unmasked_inputs(corpus, n_crops=n_crops, seed=seed)
    return encode_pooled_inputs(model, inputs, axis=axis).mean(axis=0, keepdims=True)


def evaluate_hand_probes(
    model: HandModel,
    *,
    axis: str = "context",
    center: np.ndarray | None = None,
) -> dict:
    """Score all controlled single-hand probes with optional train-fitted centering."""
    probes = build_hand_observation_probes()
    flat = [x for p in probes for x in (p.anchor, p.positive, p.negative)]
    emb = encode_pooled_inputs(model, flat, axis=axis)
    if center is not None:
        emb = emb - center
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    a, p, n = emb.reshape(len(probes), 3, -1).transpose(1, 0, 2)
    pos_cos = (a * p).sum(axis=1)
    neg_cos = (a * n).sum(axis=1)
    details = []
    for probe, pv, nv in zip(probes, pos_cos.tolist(), neg_cos.tolist()):
        details.append({
            "probe": probe.name, "pos": pv, "neg": nv,
            "margin": pv - nv, "passed": bool(pv > nv),
        })
    return {
        "axis": axis,
        "readout": "mean_max",
        "centered": center is not None,
        "passed": sum(d["passed"] for d in details),
        "total": len(details),
        "mean_margin": float(np.mean([d["margin"] for d in details])),
        "probes": details,
    }


def evaluate_hand_probes_factorized(
    model: HandModel,
    calibrator: HandReadoutCalibrator,
    *,
    hold_weight: float = DEFAULT_HOLD_WEIGHT,
) -> dict:
    """Score all 6 pattern probes using the factorized learned + explicit hold readout."""
    probes = build_hand_observation_probes()
    flat = [x for p in probes for x in (p.anchor, p.positive, p.negative)]
    seqs = extract_hand_sequences(model, flat, layer=calibrator.layer)
    axes = calibrator.transform(seqs, flat)
    sim = factorized_hand_similarity(axes, axes, hold_weight=hold_weight)
    details = []
    for i, probe in enumerate(probes):
        pv = float(sim[3 * i, 3 * i + 1])
        nv = float(sim[3 * i, 3 * i + 2])
        details.append({
            "probe": probe.name, "pos": pv, "neg": nv,
            "margin": pv - nv, "passed": bool(pv > nv),
        })
    return {
        "layer": calibrator.layer,
        "readout": calibrator.mode,
        "hold_weight": hold_weight,
        "passed": sum(d["passed"] for d in details),
        "total": len(details),
        "mean_margin": float(np.mean([d["margin"] for d in details])),
        "probes": details,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--corpus", type=Path, help="Corpus for train-only calibration")
    parser.add_argument("--center-crops", type=int, default=512)
    parser.add_argument("--readout", choices=("ms_rate_resid", "mean_std_delta", "mean_max"),
                        default="ms_rate_resid")
    parser.add_argument("--layer", choices=("local", "mid", "context"), default="mid")
    parser.add_argument("--hold-weight", type=float, default=DEFAULT_HOLD_WEIGHT)
    args = parser.parse_args(argv)

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = state["config"]
    model = HandModel(
        timing=cfg["variant"] in ("H2", "H3"),
        transformer_layers=int(cfg.get("transformer_layers", 0)),
        dropout=float(cfg.get("dropout", 0.0)),
    ).eval()
    model.load_state_dict(state["model"])
    if args.readout == "mean_max":
        axis = args.layer
        center = None
        if args.corpus is not None:
            corpus = Corpus.open(args.corpus, allow_test=False)
            center = fit_train_center(model, corpus, axis=axis, n_crops=args.center_crops)
        report = evaluate_hand_probes(model, axis=axis, center=center)
    else:
        if args.corpus is None:
            parser.error(f"--readout {args.readout} requires --corpus for train-only calibration")
        corpus = Corpus.open(args.corpus, allow_test=False)
        cal = fit_hand_readout_from_corpus(
            model, corpus, layer=args.layer, mode=args.readout, n_crops=args.center_crops
        )
        report = evaluate_hand_probes_factorized(model, cal, hold_weight=args.hold_weight)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
