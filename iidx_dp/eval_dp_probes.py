"""Controlled two-hand coordination probes for the DP retrieval readout.

Probes are built from raw synthetic ChartEvents and evaluated as unmasked
`DPInputs`, keeping synthetic probe scores separate from reconstruction loss
and human judgments. Each probe holds per-hand or physical-time controls fixed
while changing one cross-hand coordination variable.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from iidx_dp.corpus import (
    HAND_COLUMNS, HOLD_END, HOLD_START, RAW_DP_LANES, TAP, ChartEvents, Corpus,
)
from iidx_dp.dp_masking import DPInputs, extract_dp_window, mask_dp, swap_dp_inputs
from iidx_dp.dp_model import DPFusionModel, load_frozen_h3
from iidx_dp.dp_readout import (
    DPReadoutCalibrator, extract_dp_sequences, factorized_dp_similarity,
    fit_dp_readout_from_corpus,
)
from iidx_dp.hand_model import HandModel


@dataclass(frozen=True)
class DPProbe:
    name: str
    anchor: DPInputs
    positive: DPInputs
    negative: DPInputs


Event = tuple[float, int, int, int]  # (time_ms, side, canonical_lane, note_val)


def _make_dp_inputs(events: list[Event], *, bpm: float = 150.0) -> DPInputs:
    """Build unmasked DPInputs from canonical-hand events via ChartEvents."""
    if not events:
        raise ValueError("probe event list must be non-empty")
    row_times: list[float] = []
    row_events: list[list[tuple[int, int, int]]] = []
    for time_ms, side, lane, note_val in sorted(events, key=lambda e: e[0]):
        if not row_times or time_ms != row_times[-1]:
            row_times.append(float(time_ms))
            row_events.append([])
        row_events[-1].append((side, lane, note_val))
    lanes = np.zeros((len(row_times), RAW_DP_LANES), dtype=np.uint8)
    for row_idx, entries in enumerate(row_events):
        for side, lane, note_val in entries:
            raw_col = int(HAND_COLUMNS[side][lane])
            lanes[row_idx, raw_col] = np.uint8(int(lanes[row_idx, raw_col]) | note_val)
    times = np.asarray(row_times, dtype=np.float64)
    ev = ChartEvents(
        "probe", lanes, times, times * (bpm / 60_000.0),
        np.array([0.0]), np.array([bpm]), np.zeros(RAW_DP_LANES, dtype=np.uint8),
    )
    crops = extract_dp_window(ev, 0.0, float(times[-1]) + 100.0)
    return mask_dp(*crops, target_side=-1, task="none").inputs


def _stair(lanes: list[int], side: int, step_ms: float, offset_ms: float = 0.0) -> list[Event]:
    return [(i * step_ms + offset_ms, side, lane, int(TAP)) for i, lane in enumerate(lanes)]


def build_dp_coordination_probes() -> list[DPProbe]:
    """Return 5 controlled cross-hand coordination probe triplets."""
    probes: list[DPProbe] = []

    # 1. Pure cross-hand phase: identical 1H staircases, only 2P offset changes.
    stair = [1, 2, 3, 4, 5, 6, 7, 6, 5, 4, 3, 2, 1, 2, 3, 4]
    probes.append(DPProbe(
        "sync_vs_alternation_matched_1h",
        _make_dp_inputs(_stair(stair, 0, 160.0) + _stair(stair, 1, 160.0)),
        _make_dp_inputs(_stair(stair, 0, 160.0) + _stair(stair, 1, 160.0, 12.0)),
        _make_dp_inputs(_stair(stair, 0, 160.0) + _stair(stair, 1, 160.0, 80.0)),
    ))

    # 2. Mirror-symmetric two-hand geometry vs a left-to-right sweep.
    anchor_lanes = [1, 2, 3, 4, 5, 6, 7] * 4
    shifted_lanes = [2, 3, 4, 5, 6, 7, 6] * 4
    sweep_2p = [7, 6, 5, 4, 3, 2, 1] * 4
    probes.append(DPProbe(
        "symmetric_db_vs_sweep",
        _make_dp_inputs(_stair(anchor_lanes, 0, 160.0) + _stair(anchor_lanes, 1, 160.0)),
        _make_dp_inputs(_stair(shifted_lanes, 0, 160.0) + _stair(shifted_lanes, 1, 160.0)),
        _make_dp_inputs(_stair(anchor_lanes, 0, 160.0) + _stair(sweep_2p, 1, 160.0)),
    ))

    # 3. Opposite-hand continuous CN hold (lane 2 vs lane 3) vs tap-only.
    one_p = _stair([1, 2, 3, 4, 5, 6, 7, 6, 5, 4, 3, 2], 0, 120.0)
    two_p_taps = _stair([5] * 12, 1, 120.0)

    def held_2p(lane: int | None) -> list[Event]:
        events = list(one_p) + list(two_p_taps)
        if lane is not None:
            events.append((0.0, 1, lane, int(HOLD_START)))
            events.append((12 * 120.0, 1, lane, int(HOLD_END)))
        return events

    probes.append(DPProbe(
        "opp_hold_vs_tap_only",
        _make_dp_inputs(held_2p(2)),
        _make_dp_inputs(held_2p(3)),
        _make_dp_inputs(held_2p(None)),
    ))

    # 4. Balanced simultaneous 2H chords vs split pure-one-hand blocks.
    chord_lanes = [1, 2, 3, 4, 5, 6, 7, 1]
    shifted_chords = [2, 3, 4, 5, 6, 7, 1, 2]
    anchor_chords = [
        (i * 180.0, side, lane, int(TAP))
        for i, lane in enumerate(chord_lanes) for side in (0, 1)
    ]
    shifted_events = [
        (i * 180.0, side, lane, int(TAP))
        for i, lane in enumerate(shifted_chords) for side in (0, 1)
    ]
    one_hand_blocks = [
        (i * 180.0, 0, chord_lanes[i], int(TAP)) for i in range(8)
    ] + [
        ((8 + i) * 180.0, 1, chord_lanes[i], int(TAP)) for i in range(8)
    ]
    probes.append(DPProbe(
        "bilateral_vs_onehand_handoff",
        _make_dp_inputs(anchor_chords),
        _make_dp_inputs(shifted_events),
        _make_dp_inputs(one_hand_blocks),
    ))

    # 5. Alternating 1P/2P stream speed: +8% and +37% over identical lanes.
    def alternating(step_ms: float) -> list[Event]:
        return [(i * step_ms, i % 2, 1 + (i % 7), int(TAP)) for i in range(32)]

    probes.append(DPProbe(
        "tempo_8pct_vs_37pct_2h",
        _make_dp_inputs(alternating(100.0)),
        _make_dp_inputs(alternating(108.0)),
        _make_dp_inputs(alternating(137.0)),
    ))
    return probes


def _cosine_similarity(axes: np.ndarray) -> np.ndarray:
    x = axes.astype(np.float64)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return x @ x.T


def evaluate_dp_probes(
    model: DPFusionModel,
    calibrator: DPReadoutCalibrator,
    *,
    weights: dict[str, float] | None = None,
) -> dict:
    """Score all coordination probes across every DP retrieval similarity mode."""
    probes = build_dp_coordination_probes()
    swapped = [swap_dp_inputs(probe.anchor) for probe in probes]
    flat = [row for probe in probes
            for row in (probe.anchor, probe.positive, probe.negative)] + swapped
    hands, coords = extract_dp_sequences(model, flat, coord_layer=calibrator.coord_layer)
    axes = calibrator.transform(hands, coords, flat)
    swapped_offset = 3 * len(probes)
    report: dict[str, dict] = {}
    for mode in ("hand_pattern", "dp_coord", "dp_explicit", "factorized"):
        if mode == "factorized":
            sim = factorized_dp_similarity(axes, axes, weights=weights).astype(np.float64)
        else:
            sim = _cosine_similarity(axes[mode])
        details, mirror_cos = [], []
        for i, probe in enumerate(probes):
            anchor_idx = 3 * i
            pos = float(sim[anchor_idx, anchor_idx + 1])
            neg = float(sim[anchor_idx, anchor_idx + 2])
            details.append({
                "probe": probe.name, "pos": pos, "neg": neg,
                "margin": pos - neg, "passed": bool(pos > neg),
            })
            mirror_cos.append(float(sim[anchor_idx, swapped_offset + i]))
        report[mode] = {
            "passed": sum(item["passed"] for item in details),
            "total": len(probes),
            "mean_margin": float(np.mean([item["margin"] for item in details])),
            "mirror_min_cos": float(min(mirror_cos)),
            "probes": details,
        }
    return report


def _load_dp_checkpoint(path: Path, expected_fingerprint: str) -> DPFusionModel:
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = state["config"]
    if cfg.get("fingerprint") != expected_fingerprint:
        raise ValueError("DP checkpoint corpus fingerprint does not match --corpus")
    h3_cfg = cfg["h3_config"]
    encoder = HandModel(
        timing=h3_cfg["variant"] in ("H2", "H3"),
        transformer_layers=int(h3_cfg.get("transformer_layers", 0)),
        dropout=float(h3_cfg.get("dropout", 0.0)),
    )
    model = DPFusionModel(
        encoder, d_model=int(cfg["d_model"]), n_layers=int(cfg["n_layers"]),
        heads=int(cfg["heads"]), dropout=float(cfg.get("dropout", 0.0)),
        freeze_hand_encoder=True,
    )
    model.load_state_dict(state["model"])
    return model.eval()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dp-checkpoint", type=Path)
    source.add_argument("--h3-checkpoint", type=Path,
                        help="H3 checkpoint for a random-DP-fusion control")
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--coord-layer", choices=("mid", "final"), default="mid")
    parser.add_argument("--center-crops", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    corpus = Corpus.open(args.corpus, allow_test=False)
    if args.dp_checkpoint is not None:
        model = _load_dp_checkpoint(args.dp_checkpoint, corpus.fingerprint)
    else:
        encoder, h3_cfg = load_frozen_h3(args.h3_checkpoint)
        if h3_cfg.get("fingerprint") != corpus.fingerprint:
            raise ValueError("frozen H3 checkpoint corpus fingerprint does not match --corpus")
        torch.manual_seed(args.seed)
        model = DPFusionModel(encoder).eval()
    calibrator = fit_dp_readout_from_corpus(
        model, corpus, coord_layer=args.coord_layer, n_crops=args.center_crops,
    )
    print(json.dumps(evaluate_dp_probes(model, calibrator), indent=2))


if __name__ == "__main__":
    main()
