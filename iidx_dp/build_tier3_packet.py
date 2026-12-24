"""Build a blind Tier 3 A/B judging packet from two retrieval systems on `val`.

Supports comparing any pair of systems (`checkpoint`, `untrained`, `b0`,
`tempo_density`) on non-test splits (`val` only), sampling cross-song top-1
disagreements stratified across songs and levels.

Example:
  python -m iidx_dp.build_tier3_packet \
    --corpus data/v1_dp10_dp12_bms_ereter_20261223 \
    --out-dir runs/tier3_run3_vs_b1 \
    --system-a-name run3_center_s42 \
    --system-a-kind checkpoint \
    --system-a-ckpt runs/azure_run1/stage1_iidx_seed42/named-outputs/run_dir/latest.pt \
    --system-a-calibrator runs/reval_fixed_tier2/stage1_seed42/axis_calibrator_full_train.npz \
    --system-b-name b1_center_s42 \
    --system-b-kind untrained \
    --system-b-init-seed 42 \
    --system-b-calibrator runs/reval_fixed_tier2/b1_untrained_seed42/axis_calibrator_full_train.npz \
    --explicit-scalers runs/reval_fixed_tier2/explicit_scalers_full_train.npz \
    --n-items 40 --seed 42
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from iidx_dp.calibration import AxisCenterCalibrator
from iidx_dp.corpus import Corpus
from iidx_dp.descriptors import DescriptorScaler, l2_normalize
from iidx_dp.eval_retrieval import (
    DEFAULT_AXIS_WEIGHTS,
    _extract_tempo_density_features,
    _optional_int,
    encode_explicit_axes,
    fit_explicit_scalers_from_corpus,
    iter_split_passage_batches,
)
from iidx_dp.tier3_ab import select_disagreement_pairs, write_tier3_packet
from iidx_dp.time_grid import PassageSpec, TimeGridSample

VALID_SYSTEM_KINDS: tuple[str, ...] = ("checkpoint", "untrained", "b0", "tempo_density")
VALID_AXES: tuple[str, ...] = ("combined", "local_cnn", "context_tr", "explicit")


@dataclass(frozen=True)
class SystemSpec:
    """Declarative specification for one retrieval system in a Tier 3 comparison."""

    name: str
    kind: str  # "checkpoint" | "untrained" | "b0" | "tempo_density"
    axis: str = "combined"
    checkpoint: str | None = None
    calibrator: str | None = None
    no_center: bool = False
    init_seed: int = 42

    def to_metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "axis": self.axis,
            "checkpoint": self.checkpoint,
            "calibrator": self.calibrator,
            "no_center": self.no_center,
            "init_seed": self.init_seed if self.kind == "untrained" else None,
        }


def load_explicit_scalers_npz(path: str | Path) -> tuple[DescriptorScaler, DescriptorScaler]:
    """Load saved 1H/2H `DescriptorScaler` parameters from a pickle-free `.npz` file."""
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        if {"m1", "s1", "m2", "s2"}.issubset(keys):
            m1, s1, m2, s2 = data["m1"], data["s1"], data["m2"], data["s2"]
        elif {"mean_1h", "std_1h", "mean_2h", "std_2h"}.issubset(keys):
            m1, s1, m2, s2 = data["mean_1h"], data["std_1h"], data["mean_2h"], data["std_2h"]
        else:
            raise ValueError(f"Unrecognized explicit scaler keys in {path}: {sorted(keys)}")
    return (
        DescriptorScaler(mean=np.asarray(m1, dtype=np.float32), std=np.asarray(s1, dtype=np.float32)),
        DescriptorScaler(mean=np.asarray(m2, dtype=np.float32), std=np.asarray(s2, dtype=np.float32)),
    )


def _fit_axis_calibrator(
    corpus: Corpus,
    model: Any,
    *,
    device: Any,
    sources: tuple[str, ...],
    batch_size: int = 64,
    max_charts: int | None = None,
) -> AxisCenterCalibrator:
    """Fit `AxisCenterCalibrator` strictly on `train` passages."""
    from iidx_dp.model import encode_passages_raw_axes

    accum: dict[str, dict[str, list[np.ndarray]]] = {
        "one_hand": {"local_cnn": []},
        "two_hand": {"local_cnn": [], "context_tr": []},
    }
    for _, b_samples in iter_split_passage_batches(
        corpus,
        "train",
        sources=sources,
        batch_size=batch_size,
        max_charts=max_charts,
    ):
        raw = encode_passages_raw_axes(
            model,
            b_samples,
            device=device,
            include_explicit=False,
            stack_both_1h=True,
        )
        accum["one_hand"]["local_cnn"].append(raw["one_hand"]["local_cnn"])
        accum["two_hand"]["local_cnn"].append(raw["two_hand"]["local_cnn"])
        accum["two_hand"]["context_tr"].append(raw["two_hand"]["context_tr"])
    stacked = {
        mode: {axis: np.concatenate(parts, axis=0) for axis, parts in axes.items()}
        for mode, axes in accum.items()
    }
    return AxisCenterCalibrator.fit(stacked)


def _load_model_for_system(spec: SystemSpec, device: Any) -> Any:
    import torch

    from iidx_dp.model import DPChartEncoder, ModelConfig
    from iidx_dp.pretrain import seed_everything

    if spec.kind == "checkpoint":
        if not spec.checkpoint:
            raise ValueError(f"System {spec.name!r} has kind='checkpoint' without --checkpoint path")
        ckpt = torch.load(spec.checkpoint, map_location=device, weights_only=False)
        cfg_dict = ckpt.get("model_config")
        cfg = ModelConfig(**cfg_dict) if isinstance(cfg_dict, dict) else ModelConfig()
        model = DPChartEncoder(cfg).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        return model
    if spec.kind == "untrained":
        seed_everything(spec.init_seed)
        model = DPChartEncoder(ModelConfig()).to(device)
        model.eval()
        return model
    raise ValueError(f"System kind {spec.kind!r} does not use a neural encoder")


def _build_batch_encoder(
    spec: SystemSpec,
    *,
    corpus: Corpus,
    device: Any,
    scaler_1h: DescriptorScaler | None,
    scaler_2h: DescriptorScaler | None,
    train_sources: tuple[str, ...],
    batch_size: int,
    calib_max_charts: int | None,
) -> Callable[[list[TimeGridSample]], dict[str, Any]]:
    if spec.kind == "tempo_density":
        return lambda samples: {"tempo_density": _extract_tempo_density_features(samples)}

    if spec.kind == "b0":
        return lambda samples: encode_explicit_axes(samples, scaler_1h, scaler_2h)

    from iidx_dp.model import encode_passages_multi_axis

    model = _load_model_for_system(spec, device)
    calibrator: AxisCenterCalibrator | None = None
    if not spec.no_center:
        if spec.calibrator:
            calibrator = AxisCenterCalibrator.load(spec.calibrator)
        else:
            calibrator = _fit_axis_calibrator(
                corpus,
                model,
                device=device,
                sources=train_sources,
                batch_size=batch_size,
                max_charts=calib_max_charts,
            )

    include_explicit = spec.axis in ("combined", "explicit")
    return lambda samples: encode_passages_multi_axis(
        model,
        samples,
        device=device,
        scaler_1h=scaler_1h,
        scaler_2h=scaler_2h,
        calibrator=calibrator,
        include_explicit=include_explicit,
    )


def _make_similarity_block_fn(
    spec: SystemSpec,
    encoded_batches: list[dict[str, Any]],
    *,
    mode: str,
) -> Callable[[int, int], np.ndarray]:
    if spec.kind == "tempo_density":
        feats = np.concatenate([b["tempo_density"][mode] for b in encoded_batches], axis=0).astype(np.float32)
        bpm_col = feats[:, 0:1]
        dens = feats[:, 1:3]

        def td_sim(lo: int, hi: int) -> np.ndarray:
            d_bpm = np.abs(bpm_col[lo:hi] - bpm_col.T)
            diff_d = dens[lo:hi, None, :] - dens[None, :, :]
            d_dens = np.sqrt(np.sum(diff_d * diff_d, axis=-1))
            return (-10.0 * d_bpm - d_dens).astype(np.float32)

        return td_sim

    axis_names = list(encoded_batches[0][mode].keys())
    stacked = {
        a: l2_normalize(np.concatenate([b[mode][a] for b in encoded_batches], axis=0))
        for a in axis_names
    }
    if spec.kind == "b0":
        weights = {"explicit": 1.0}
    elif spec.axis == "combined":
        weights = {a: DEFAULT_AXIS_WEIGHTS[a] for a in axis_names if a in DEFAULT_AXIS_WEIGHTS}
    else:
        if spec.axis not in stacked:
            raise ValueError(f"Axis {spec.axis!r} unavailable for system {spec.name!r} in mode {mode!r}")
        weights = {spec.axis: 1.0}

    total_w = sum(float(w) for w in weights.values())

    def cos_sim(lo: int, hi: int) -> np.ndarray:
        sim: np.ndarray | None = None
        for axis, w in weights.items():
            mat = stacked[axis]
            part = (mat[lo:hi] @ mat.T) * (float(w) / total_w)
            sim = part if sim is None else (sim + part)
        assert sim is not None
        return sim.astype(np.float32)

    return cos_sim


def build_packet_from_systems(
    corpus: Corpus,
    system_a: SystemSpec,
    system_b: SystemSpec,
    *,
    out_dir: str | Path,
    mode: str = "two_hand",
    source: str = "iidx_dp",
    n_items: int = 40,
    bpm_log_tol: float = 0.10,
    min_events: int = 16,
    seed: int = 42,
    packet_id: str | None = None,
    explicit_scalers_path: str | Path | None = None,
    device: Any = None,
    batch_size: int = 64,
    val_max_charts: int | None = None,
    calib_max_charts: int | None = None,
) -> dict[str, Any]:
    """Encode `val` passages under both systems, sample disagreements, and write a Tier 3 packet."""
    if mode not in ("one_hand", "two_hand"):
        raise ValueError(f"mode must be 'one_hand' or 'two_hand', got {mode!r}")

    needs_torch = any(s.kind in ("checkpoint", "untrained") for s in (system_a, system_b))
    resolved_device: Any = None
    if needs_torch:
        import torch

        resolved_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

    needs_explicit = any(
        s.kind == "b0" or (s.kind in ("checkpoint", "untrained") and s.axis in ("combined", "explicit"))
        for s in (system_a, system_b)
    )
    scaler_1h: DescriptorScaler | None = None
    scaler_2h: DescriptorScaler | None = None
    if needs_explicit:
        if explicit_scalers_path:
            scaler_1h, scaler_2h = load_explicit_scalers_npz(explicit_scalers_path)
        else:
            scaler_1h, scaler_2h = fit_explicit_scalers_from_corpus(
                corpus,
                split="train",
                sources=(source,),
                max_charts=calib_max_charts,
            )

    enc_a_fn = _build_batch_encoder(
        system_a,
        corpus=corpus,
        device=resolved_device,
        scaler_1h=scaler_1h,
        scaler_2h=scaler_2h,
        train_sources=(source,),
        batch_size=batch_size,
        calib_max_charts=calib_max_charts,
    )
    enc_b_fn = _build_batch_encoder(
        system_b,
        corpus=corpus,
        device=resolved_device,
        scaler_1h=scaler_1h,
        scaler_2h=scaler_2h,
        train_sources=(source,),
        batch_size=batch_size,
        calib_max_charts=calib_max_charts,
    )

    val_table = corpus.table("val")
    level_by_chart: dict[str, int | None] = {}
    chart_meta_by_id: dict[str, dict[str, Any]] = {}
    for _, row in val_table.iterrows():
        cid = str(row["chart_id"])
        lvl = _optional_int(row["level"]) if "level" in row.index else None
        if lvl is None and "delta_level" in row.index:
            lvl = _optional_int(row["delta_level"])
        level_by_chart[cid] = lvl
        chart_meta_by_id[cid] = {
            "title": str(row["title"]) if "title" in row.index else "",
            "diftype": str(row["diftype"]) if "diftype" in row.index else "",
            "level": lvl,
        }

    specs: list[PassageSpec] = []
    bpms: list[float] = []
    levels: list[int | None] = []
    batches_a: list[dict[str, Any]] = []
    batches_b: list[dict[str, Any]] = []

    for b_specs, b_samples in iter_split_passage_batches(
        corpus,
        "val",
        sources=(source,),
        batch_size=batch_size,
        max_charts=val_max_charts,
    ):
        batches_a.append(enc_a_fn(b_samples))
        batches_b.append(enc_b_fn(b_samples))
        for spec, sample in zip(b_specs, b_samples):
            specs.append(spec)
            bpms.append(float(sample.rhythm[:, 0].mean()))
            levels.append(level_by_chart.get(spec.chart_id))

    if not specs:
        raise ValueError(f"No val passages extracted for source={source!r}")

    sim_a_fn = _make_similarity_block_fn(system_a, batches_a, mode=mode)
    sim_b_fn = _make_similarity_block_fn(system_b, batches_b, mode=mode)
    pairs, sampling_stats = select_disagreement_pairs(
        specs,
        np.asarray(bpms, dtype=np.float64),
        sim_a_fn,
        sim_b_fn,
        n_items=n_items,
        bpm_log_tol=bpm_log_tol,
        min_events=min_events,
        levels=levels,
        seed=seed,
    )
    if not pairs:
        raise ValueError("No cross-song top-1 disagreements found between System A and System B")

    blind_path, key_path = write_tier3_packet(
        corpus,
        specs,
        pairs,
        system_a_name=system_a.name,
        system_b_name=system_b.name,
        out_dir=out_dir,
        mode=mode,
        source=source,
        split="val",
        seed=seed,
        packet_id=packet_id,
        extra_key_meta={
            "corpus_fingerprint": corpus.fingerprint,
            "bpm_log_tol": bpm_log_tol,
            "min_events": min_events,
            "system_a_spec": system_a.to_metadata(),
            "system_b_spec": system_b.to_metadata(),
            "sampling_stats": sampling_stats,
        },
        chart_meta_by_id=chart_meta_by_id,
    )
    return {
        "blind_packet": str(blind_path),
        "answer_key": str(key_path),
        "sampling_stats": sampling_stats,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a Tier 3 blind A/B packet from two retrieval systems on val.")
    p.add_argument("--corpus", required=True, help="Path to schema_version=1 corpus directory.")
    p.add_argument("--out-dir", required=True, help="Output directory for the blind A/B packet.")
    p.add_argument("--packet-id", default=None, help="Optional human-readable packet ID (defaults to dir name).")
    p.add_argument("--mode", choices=["two_hand", "one_hand"], default="two_hand")
    p.add_argument("--source", default="iidx_dp", help="Source filter on val (default: iidx_dp).")
    p.add_argument("--n-items", type=int, default=40, help="Number of blind A/B pairs to sample (default: 40).")
    p.add_argument("--bpm-log-tol", type=float, default=0.10, help="Max |Δlog BPM| for candidates (<=0 disables).")
    p.add_argument("--min-events", type=int, default=16, help="Min active events per passage (default: 16).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default=None, help="Torch device (default: cuda if available else cpu).")
    p.add_argument("--explicit-scalers", default=None, help="Optional precomputed train explicit scalers .npz.")
    p.add_argument("--val-max-charts", type=int, default=None, help="Optional cap on val charts for smoke checks.")
    p.add_argument("--calib-max-charts", type=int, default=None, help="Optional cap on train calibration charts.")

    for tag in ("a", "b"):
        p.add_argument(f"--system-{tag}-name", required=True)
        p.add_argument(f"--system-{tag}-kind", required=True, choices=list(VALID_SYSTEM_KINDS))
        p.add_argument(f"--system-{tag}-axis", default="combined", choices=list(VALID_AXES))
        p.add_argument(f"--system-{tag}-ckpt", default=None)
        p.add_argument(f"--system-{tag}-calibrator", default=None)
        p.add_argument(f"--system-{tag}-no-center", action="store_true")
        p.add_argument(f"--system-{tag}-init-seed", type=int, default=42)

    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    # Structurally enforce sealed test split.
    corpus = Corpus.open(args.corpus, allow_test=False)
    sys_a = SystemSpec(
        name=args.system_a_name,
        kind=args.system_a_kind,
        axis=args.system_a_axis,
        checkpoint=args.system_a_ckpt,
        calibrator=args.system_a_calibrator,
        no_center=args.system_a_no_center,
        init_seed=args.system_a_init_seed,
    )
    sys_b = SystemSpec(
        name=args.system_b_name,
        kind=args.system_b_kind,
        axis=args.system_b_axis,
        checkpoint=args.system_b_ckpt,
        calibrator=args.system_b_calibrator,
        no_center=args.system_b_no_center,
        init_seed=args.system_b_init_seed,
    )
    report = build_packet_from_systems(
        corpus,
        sys_a,
        sys_b,
        out_dir=args.out_dir,
        mode=args.mode,
        source=args.source,
        n_items=args.n_items,
        bpm_log_tol=args.bpm_log_tol,
        min_events=args.min_events,
        seed=args.seed,
        packet_id=args.packet_id,
        explicit_scalers_path=args.explicit_scalers,
        device=args.device,
        batch_size=args.batch_size,
        val_max_charts=args.val_max_charts,
        calib_max_charts=args.calib_max_charts,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
