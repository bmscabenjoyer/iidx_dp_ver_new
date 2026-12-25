"""Tempo-controlled four-bar two-hand retrieval on validation IIDX DP10–12."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iidx_dp.corpus import Corpus
from iidx_dp.dp_masking import extract_dp_window, mask_dp
from iidx_dp.dp_model import DPFusionModel, load_frozen_h3
from iidx_dp.dp_readout import (
    DEFAULT_DP_WEIGHTS,
    DP_COORD_LAYERS,
    extract_dp_sequences,
    fit_dp_readout_from_corpus,
)
from iidx_dp.hand_masking import TapConflictError, TiedTimestampError
from iidx_dp.hand_model import HandModel
from iidx_dp.hand_readout import _l2_normalize
from iidx_dp.time_grid import extract_bar_passages

WEIGHTS = {
    "hand_only": {"hand_pattern": 1.0},
    "dp_coord_only": {"dp_coord": 1.0},
    "dp_explicit_only": {"dp_explicit": 1.0},
    "hand_plus_explicit": {"hand_pattern": 0.65, "dp_explicit": 0.35},
    "factorized": DEFAULT_DP_WEIGHTS,
}
METHODS = tuple(WEIGHTS)


def _passages(corpus, max_charts, min_events):
    table = corpus.table("val")
    keep = (table.source == "iidx_dp") & table.level.isin([10, 11, 12])
    keep = keep.to_numpy(dtype=bool, na_value=False)
    indices = corpus.chart_indices("val")[keep]
    groups = table.song_group_id.to_numpy()[keep]
    positions = np.arange(len(indices))
    if 0 < max_charts < len(indices):
        positions = np.linspace(0, len(indices) - 1, max_charts, dtype=int)

    rows, inputs = [], []
    for pos in positions:
        ev = corpus.events(int(indices[pos]))
        for spec in extract_bar_passages(ev, bars=4):
            start, end = spec.start_ms, spec.end_ms
            try:
                c1, c2 = extract_dp_window(ev, start, end)
                if len(c1.taps) + len(c2.taps) < min_events:
                    continue
                dp = mask_dp(c1, c2, target_side=-1, task="none").inputs
            except (TapConflictError, TiedTimestampError):
                continue
            hold = any(c.holds.any() or c.active_hold_at_start.any() for c in (c1, c2))
            t1, t2 = c1.times_ms, c2.times_ms
            if len(t1) and len(t2):
                dt = np.abs(t1[:, None] - t2[None, :])
                async_2h = bool((dt.min(axis=1) > 18.0).any() or (dt.min(axis=0) > 18.0).any())
            else:
                async_2h = False
            bpm = 60_000 * (spec.end_beat - spec.start_beat) / (end - start)
            rows.append((ev.chart_id, groups[pos], start, end, bpm, hold, async_2h))
            inputs.append(dp)
    columns = ["chart", "song", "start", "end", "bpm", "hold", "async_2h"]
    return len(positions), pd.DataFrame(rows, columns=columns), inputs


def _encode(model, calibrator, inputs):
    batches = []
    for offset in range(0, len(inputs), 32):
        batch = inputs[offset:offset + 32]
        hands, coords = extract_dp_sequences(
            model, batch, coord_layer=calibrator.coord_layer
        )
        batches.append(calibrator.transform(hands, coords, batch))
    # Match factorized_dp_similarity's float64 cosine and float32 score contract.
    axes = {}
    for key in DEFAULT_DP_WEIGHTS:
        axis = np.concatenate([b[key] for b in batches]).astype(np.float64)
        axes[key] = _l2_normalize(axis)
    return axes


def _rank(scores, positive, negative):
    """Rank the best positive against negatives, counting tied negatives halfway."""
    best = scores[positive].max()
    rivals = scores[negative]
    return 1 + np.count_nonzero(rivals > best) + 0.5 * np.count_nonzero(rivals == best)


def _ranks(meta, axes):
    """Return (passages, methods) ranks with NaN for ineligible queries."""
    ranks = np.full((len(meta), len(METHODS)), np.nan)
    if meta.empty:
        return ranks
    chart = pd.factorize(meta.chart)[0]
    song = pd.factorize(meta.song)[0]
    start, end = meta.start.to_numpy(), meta.end.to_numpy()
    tempo = np.log(meta.bpm.to_numpy())

    # Share each axis across methods without storing full pairwise matrices.
    for offset in range(0, len(meta), 128):
        batch = slice(offset, offset + 128)
        cosines = {key: x[batch] @ x.T for key, x in axes.items()}
        for j, i in enumerate(range(offset, min(offset + 128, len(meta)))):
            matched = np.abs(tempo - tempo[i]) <= 0.10
            disjoint = (end <= start[i]) | (start >= end[i])
            positive = matched & (chart == chart[i]) & disjoint
            negative = matched & (song != song[i])
            if not positive.any() or not negative.any():
                continue
            for column, weights in enumerate(WEIGHTS.values()):
                scores = sum(w * cosines[key][j] for key, w in weights.items())
                ranks[i, column] = _rank(scores.astype(np.float32), positive, negative)
    return ranks


def _report(meta, ranks):
    hold = meta.hold.to_numpy(dtype=bool)
    groups = {
        "all": np.ones(len(meta), bool),
        "hold": hold,
        "no_hold": ~hold,
        "async": meta.async_2h.to_numpy(dtype=bool),
    }
    eligible = np.isfinite(ranks[:, 0])
    methods = {name: {} for name in METHODS}
    report = {"methods": methods}
    for group, mask in groups.items():
        selected = ranks[mask & eligible]
        report[f"n_passages_{group}"] = int(mask.sum())
        report[f"n_queries_{group}"] = len(selected)
        for name, values in zip(METHODS, selected.T):
            methods[name][group] = {
                "recall@1": float(np.mean(values == 1)) if values.size else None,
                "mrr": float(np.mean(1 / values)) if values.size else None,
            }
    return report


def load_dp_model(
    dp_checkpoint: Path | None, h3_checkpoint: Path | None, *, seed: int, device: str
) -> tuple[DPFusionModel, dict]:
    """Return the evaluation model and source config for corpus verification."""
    if dp_checkpoint is None:
        if h3_checkpoint is None:
            raise ValueError("random DP requires an H3 checkpoint")
        hand, config = load_frozen_h3(h3_checkpoint, device=device)
        torch.manual_seed(seed)
        model = DPFusionModel(hand, d_model=192, n_layers=3, heads=6, dropout=0.1)
    else:
        state = torch.load(dp_checkpoint, map_location="cpu", weights_only=True)
        config = state["config"]
        h3 = config["h3_config"]
        hand = HandModel(
            timing=True, transformer_layers=int(h3["transformer_layers"]),
            dropout=float(h3.get("dropout", 0.0)),
        )
        model = DPFusionModel(
            hand, d_model=config["d_model"], n_layers=config["n_layers"],
            heads=config["heads"], dropout=config["dropout"], freeze_hand_encoder=True,
        )
        model.load_state_dict(state["model"])
    return model.to(device).eval(), config


def main(argv: list[str] | None = None) -> None:
    """Print retrieval metrics for a trained or randomly initialized fusion model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dp-checkpoint", type=Path)
    source.add_argument("--random-dp", action="store_true")
    parser.add_argument("--h3-checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--coord-layer", choices=DP_COORD_LAYERS, default="mid")
    parser.add_argument("--center-crops", type=int, default=512)
    parser.add_argument("--max-charts", type=int, default=0)
    parser.add_argument("--min-events", type=int, default=16)
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args(argv)
    if args.random_dp != (args.h3_checkpoint is not None):
        parser.error("--random-dp and --h3-checkpoint must be used together")
    if args.max_charts < 0 or args.min_events < 1 or args.center_crops < 1:
        parser.error("Require max-charts >= 0 and positive min-events and center-crops")

    corpus = Corpus.open(args.corpus, allow_test=False)
    model, config = load_dp_model(
        args.dp_checkpoint, args.h3_checkpoint, seed=args.seed,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    if config.get("fingerprint") != corpus.fingerprint:
        raise ValueError("checkpoint corpus fingerprint does not match --corpus")
    cal = fit_dp_readout_from_corpus(
        model, corpus, coord_layer=args.coord_layer, n_crops=args.center_crops
    )
    count, meta, inputs = _passages(corpus, args.max_charts, args.min_events)
    axes = _encode(model, cal, inputs) if inputs else {}
    report = _report(meta, _ranks(meta, axes))
    report["config"] = {
        "source": (
            str(args.dp_checkpoint) if args.dp_checkpoint
            else f"random:seed{args.seed}:{args.h3_checkpoint}"
        ),
        "coord_layer": args.coord_layer,
        "weights": DEFAULT_DP_WEIGHTS,
        "center_crops": args.center_crops,
        "max_charts": args.max_charts,
        "min_events": args.min_events,
    }
    report["n_charts"] = count
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
