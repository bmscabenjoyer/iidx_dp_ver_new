"""Tempo-controlled four-bar single-hand retrieval on validation IIDX DP10–12."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iidx_dp.corpus import Corpus
from iidx_dp.eval_hand_probes import evaluate_hand_probes_factorized
from iidx_dp.hand_masking import TapConflictError, extract_hand, mask_hand
from iidx_dp.hand_model import HandModel
from iidx_dp.hand_readout import (
    DEFAULT_HOLD_WEIGHT,
    extract_hand_sequences,
    fit_hand_readout_from_corpus,
)
from iidx_dp.time_grid import extract_bar_passages

METHODS = ("learned_only", "factorized", "hold_axis_only", "binary_hold_only")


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
            # Effective BPM over the full window, including tempo changes.
            bpm = 60_000 * (spec.end_beat - spec.start_beat) / (end - start)
            for side in (0, 1):
                crop = extract_hand(ev, side, start, end)
                n = len(crop.taps)
                if n < min_events:
                    continue
                try:
                    example = mask_hand(crop, "placement", np.zeros(n, bool))
                except TapConflictError:
                    continue
                hold = bool(crop.holds.any() or crop.active_hold_at_start.any())
                rows.append((ev.chart_id, groups[pos], side, start, end, bpm, hold))
                inputs.append(example.inputs)
    columns = ["chart", "song", "side", "start", "end", "bpm", "hold"]
    return len(positions), pd.DataFrame(rows, columns=columns), inputs


def _encode(model, calibrator, inputs):
    # Pool in batches so event sequences need not stay resident for all charts.
    batches = []
    for offset in range(0, len(inputs), 32):
        batch = inputs[offset:offset + 32]
        seqs = extract_hand_sequences(model, batch, layer=calibrator.layer)
        batches.append(calibrator.transform(seqs, batch))
    # Match factorized_hand_similarity's float64 cosine normalization.
    axes = {}
    for key in ("pattern", "hold"):
        axis = np.concatenate([b[key] for b in batches]).astype(np.float64)
        norms = np.linalg.norm(axis, axis=1, keepdims=True)
        axes[key] = axis / np.maximum(norms, 1e-12)
    return axes


def _rank(scores, positive, negative):
    """Rank the best positive against negatives, counting tied negatives halfway."""
    best = scores[positive].max()
    rivals = scores[negative]
    return 1 + np.count_nonzero(rivals > best) + 0.5 * np.count_nonzero(rivals == best)


def _ranks(meta, axes, weight):
    """Return (passages, methods) ranks with NaN for ineligible queries."""
    ranks = np.full((len(meta), len(METHODS)), np.nan)
    if meta.empty:
        return ranks
    chart = pd.factorize(meta.chart)[0]
    song = pd.factorize(meta.song)[0]
    side, hold = meta.side.to_numpy(), meta.hold.to_numpy()
    start, end = meta.start.to_numpy(), meta.end.to_numpy()
    tempo = np.log(meta.bpm.to_numpy())

    # Bound similarity storage to 128 rows per axis.
    pattern, explicit = axes["pattern"], axes["hold"]
    for offset in range(0, len(meta), 128):
        batch = slice(offset, offset + 128)
        learned = pattern[batch] @ pattern.T
        holds = explicit[batch] @ explicit.T
        for j, (p, h) in enumerate(zip(learned, holds)):
            i = offset + j
            matched = np.abs(tempo - tempo[i]) <= 0.10
            disjoint = (end <= start[i]) | (start >= end[i])
            same_hand = (chart == chart[i]) & (side == side[i])
            positive = matched & same_hand & disjoint
            negative = matched & (song != song[i])
            if not positive.any() or not negative.any():
                continue
            fused = (1 - weight) * p + weight * h
            scores = (p, fused, h, hold == hold[i])
            ranks[i] = [_rank(s, positive, negative) for s in scores]
    return ranks


def _report(meta, ranks):
    hold = meta.hold.to_numpy(dtype=bool)
    groups = {"all": np.ones(len(meta), bool), "hold": hold, "no_hold": ~hold}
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


def _model(args):
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        config = state["config"]
        layers = int(config.get("transformer_layers", 0))
        model = HandModel(
            timing=config["variant"] in ("H2", "H3"),
            transformer_layers=layers,
            dropout=float(config.get("dropout", 0.0)),
        )
        model.load_state_dict(state["model"])
    else:
        torch.manual_seed(args.seed)
        layers = 2 if args.random_variant == "H3" else 0
        model = HandModel(timing=True, transformer_layers=layers)
    return model.eval(), args.layer or ("mid" if layers >= 2 else "context")


def main(argv: list[str] | None = None) -> None:
    """Print retrieval metrics and Obs6 as a single JSON document."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--random-variant", choices=("H2", "H3"), default="H3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--layer", choices=("local", "mid", "context"),
                        help="Defaults to mid, or context without two transformer layers")
    parser.add_argument("--readout", choices=("ms_rate_resid", "mean_std_delta"),
                        default="ms_rate_resid")
    parser.add_argument("--hold-weight", type=float, default=DEFAULT_HOLD_WEIGHT)
    parser.add_argument("--center-crops", type=int, default=512)
    parser.add_argument("--max-charts", type=int, default=0)
    parser.add_argument("--min-events", type=int, default=6)
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args(argv)
    if args.max_charts < 0 or args.min_events < 1 or args.center_crops < 1:
        parser.error("Require max-charts >= 0 and positive min-events and center-crops")
    if not 0 <= args.hold_weight <= 1:
        parser.error("hold-weight must be in [0, 1]")

    corpus = Corpus.open(args.corpus, allow_test=False)
    model, layer = _model(args)
    cal = fit_hand_readout_from_corpus(
        model, corpus, layer=layer, mode=args.readout, n_crops=args.center_crops
    )
    count, meta, inputs = _passages(corpus, args.max_charts, args.min_events)
    axes = _encode(model, cal, inputs) if inputs else {}
    report = _report(meta, _ranks(meta, axes, args.hold_weight))
    report["config"] = {
        "source": str(args.checkpoint) if args.checkpoint else f"random:{args.random_variant}:seed{args.seed}",
        "layer": layer,
        "readout": args.readout,
        "hold_weight": args.hold_weight,
        "center_crops": args.center_crops,
        "max_charts": args.max_charts,
        "min_events": args.min_events,
    }
    report["n_charts"] = count
    report["obs6"] = evaluate_hand_probes_factorized(
        model, cal, hold_weight=args.hold_weight
    )
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
