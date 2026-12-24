"""Portable PyTorch CLI for Stage 1 Masked Span Reconstruction pretraining.

Supports CPU smoke checks, single-GPU training, and `torchrun` DDP on remote
compute while strictly enforcing `Corpus.open(..., allow_test=False)`.

Usage examples:
  # Default Stage 1 pretraining on IIDX DP10-12 only (3 seeds: 42, 43, 44):
  python -m iidx_dp.pretrain \
    --corpus data/v1_dp10_dp12_bms_ereter_20261223 \
    --out-dir runs/stage1_iidx_seed42 \
    --sources iidx_dp --seed 42 --steps 10000 --batch-size 32

  # Evaluate untrained control baseline (B1) on Tier 1 + Tier 2 val:
  python -m iidx_dp.pretrain \
    --corpus data/v1_dp10_dp12_bms_ereter_20261223 \
    --out-dir runs/b1_untrained_seed42 \
    --eval-only --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

from iidx_dp.calibration import AxisCenterCalibrator
from iidx_dp.corpus import Corpus
from iidx_dp.descriptors import DescriptorScaler
from iidx_dp.eval_retrieval import (
    evaluate_tier1_synthetic,
    evaluate_tier2_val_corpus,
    iter_split_passage_batches,
)
from iidx_dp.masking import SpanMaskConfig, sample_span_masks
from iidx_dp.model import (
    DPChartEncoder,
    ModelConfig,
    count_parameters,
    encode_passages_multi_axis,
    encode_passages_raw_axes,
    model_config_to_dict,
)
from iidx_dp.time_grid import CROP_FRAMES, FRAME_MS, sample_random_crop


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RandomCropMAEDataset(Dataset):
    """Samples random 16.0 s crops and pre-CNN span masks on the fly from `train`."""

    def __init__(
        self,
        corpus: Corpus,
        chart_indices: np.ndarray,
        *,
        epoch_samples: int,
        n_frames: int = CROP_FRAMES,
        mask_cfg: SpanMaskConfig = SpanMaskConfig(),
        base_seed: int = 42,
    ) -> None:
        if len(chart_indices) == 0:
            raise ValueError("No training charts matched the selected sources")
        self.corpus = corpus
        self.chart_indices = np.asarray(chart_indices, dtype=np.int64)
        self.epoch_samples = int(epoch_samples)
        self.n_frames = int(n_frames)
        self.mask_cfg = mask_cfg
        self.base_seed = int(base_seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return self.epoch_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.base_seed + self._epoch * 1_000_003 + index)
        c_idx = int(self.chart_indices[int(rng.integers(0, len(self.chart_indices)))])
        ev = self.corpus.events(c_idx)
        sample = sample_random_crop(ev, rng, n_frames=self.n_frames, frame_ms=FRAME_MS)
        m1, m2 = sample_span_masks(sample.n_frames, rng, self.mask_cfg)
        return {
            "hand_1p": torch.from_numpy(sample.hand_flat(0)),
            "hand_2p": torch.from_numpy(sample.hand_flat(1)),
            "rhythm": torch.from_numpy(sample.rhythm),
            "mask_1p": torch.from_numpy(m1),
            "mask_2p": torch.from_numpy(m2),
        }


def _setup_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return rank, local_rank, world_size, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, device


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return base_lr * (min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress)))


def _select_train_indices(corpus: Corpus, sources: tuple[str, ...]) -> np.ndarray:
    table = corpus.table("train")
    all_idx = corpus.chart_indices("train")
    mask = table["source"].isin(sources).to_numpy()
    return all_idx[mask]


def _resolve_amp_config(amp: str, device_type: str) -> tuple[bool, torch.dtype]:
    """Validate AMP flags and return `(use_amp, amp_dtype)` for the target device."""
    if amp == "none":
        return False, torch.float32
    if device_type == "cpu":
        if amp == "fp16":
            raise ValueError("--amp fp16 is not supported on CPU; use --amp bf16, auto, or none")
        if amp == "bf16":
            warnings.warn(
                "--amp bf16 on CPU uses CPU bfloat16 autocast (GradScaler stays disabled)",
                RuntimeWarning,
                stacklevel=2,
            )
            return True, torch.bfloat16
        return False, torch.float32
    if amp == "auto":
        # Require native Ampere+ (sm_80+) BF16; use native TensorCore FP16 on Turing/T4 (sm_75).
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported():
            return True, torch.bfloat16
        return True, torch.float16
    if amp == "bf16":
        return True, torch.bfloat16
    if amp == "fp16":
        return True, torch.float16
    raise ValueError(f"Unsupported --amp mode: {amp!r}")


def _resolve_scaler_sources(corpus: Corpus, sources: tuple[str, ...]) -> tuple[str, ...]:
    """Keep explicit-descriptor scalers on selected sources, falling back to iidx_dp."""
    available = set(corpus.table("train")["source"].astype(str).tolist())
    selected = tuple(source for source in sources if source in available)
    if selected:
        return selected
    if "iidx_dp" in available:
        return ("iidx_dp",)
    return sources


def atomic_torch_save(obj: object, path: str | Path) -> None:
    """Write a PyTorch object to `path` via a same-directory temp file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    try:
        torch.save(obj, tmp_name)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def validate_checkpoint_model_config(ckpt: dict, cfg: ModelConfig) -> None:
    """Raise ValueError when a checkpoint was trained with a different model config."""
    expected = model_config_to_dict(cfg)
    actual = ckpt.get("model_config")
    if actual is None:
        raise ValueError("Checkpoint is missing model_config; cannot validate compatibility")
    if actual != expected:
        raise ValueError(
            f"Checkpoint model_config mismatch: checkpoint={actual} current={expected}"
        )


def save_training_checkpoint(
    path: str | Path,
    *,
    step: int,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    seed: int,
    corpus_fingerprint: str,
    sources: tuple[str, ...],
    model_config: dict,
    best_val_loss: float | None = None,
) -> dict:
    """Build the full training-state dict and write it atomically."""
    state = {
        "step": int(step),
        "epoch": int(epoch),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "seed": int(seed),
        "corpus_fingerprint": str(corpus_fingerprint),
        "sources": list(sources),
        "model_config": dict(model_config),
    }
    if best_val_loss is not None:
        state["best_val_loss"] = float(best_val_loss)
    atomic_torch_save(state, path)
    return state


def load_training_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    cfg: ModelConfig,
    device: torch.device | str = "cpu",
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    require_full_state: bool = False,
) -> dict:
    """Load model (and optionally optimizer/scaler) state with config validation."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    validate_checkpoint_model_config(ckpt, cfg)
    required = {
        "step",
        "epoch",
        "model_state",
        "optimizer_state",
        "scaler_state",
        "seed",
        "corpus_fingerprint",
        "sources",
        "model_config",
    }
    if require_full_state:
        missing = sorted(required - set(ckpt.keys()))
        if missing:
            raise ValueError(f"Checkpoint is missing full-state fields: {missing}")
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and ckpt.get("optimizer_state") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scaler is not None and ckpt.get("scaler_state") is not None:
        scaler.load_state_dict(ckpt["scaler_state"])
    return ckpt


@torch.no_grad()
def evaluate_val_mae_loss(
    model: DPChartEncoder,
    corpus: Corpus,
    val_indices: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 16,
    n_batches: int = 16,
    mask_cfg: SpanMaskConfig = SpanMaskConfig(),
    n_frames: int = CROP_FRAMES,
    base_seed: int = 20240101,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float32,
) -> float | None:
    """Compute deterministic masked-reconstruction MAE loss on `val` charts only."""
    indices = np.asarray(val_indices, dtype=np.int64)
    if len(indices) == 0 or n_batches <= 0 or batch_size <= 0:
        return None
    ds = RandomCropMAEDataset(
        corpus,
        indices,
        epoch_samples=int(n_batches) * int(batch_size),
        n_frames=n_frames,
        mask_cfg=mask_cfg,
        base_seed=base_seed,
    )
    loader = DataLoader(ds, batch_size=int(batch_size), shuffle=False, num_workers=0, drop_last=False)
    was_training = model.training
    model.eval()
    total_loss = 0.0
    n_seen = 0
    try:
        for batch_idx, batch in enumerate(loader):
            if batch_idx >= n_batches:
                break
            h1 = batch["hand_1p"].to(device, non_blocking=True)
            h2 = batch["hand_2p"].to(device, non_blocking=True)
            rhy = batch["rhythm"].to(device, non_blocking=True)
            m1 = batch["mask_1p"].to(device, non_blocking=True)
            m2 = batch["mask_2p"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(h1, h2, rhy, m1, m2)
                loss = out["loss"]
            total_loss += float(loss.item())
            n_seen += 1
    finally:
        model.train(was_training)
    return total_loss / n_seen if n_seen > 0 else None


def fit_retrieval_calibrators_from_corpus(
    model: DPChartEncoder,
    corpus: Corpus,
    *,
    device: torch.device,
    sources: tuple[str, ...] | None = None,
    max_charts: int | None = None,
    batch_size: int = 64,
    stride_bars: int = 4,
    sample_seed: int = 42,
) -> tuple[DescriptorScaler, DescriptorScaler, AxisCenterCalibrator]:
    """Fit explicit z-score scalers and learned mean-centering on `train` passages in one pass.

    Defaults to `max_charts=None` (full `train` split). When `max_charts` is capped,
    charts are drawn via deterministic `(source, level)`-stratified sampling.
    """
    chunks: dict[str, dict[str, list[np.ndarray]]] = {"one_hand": {}, "two_hand": {}}
    for _, b_samples in iter_split_passage_batches(
        corpus,
        "train",
        sources=sources,
        stride_bars=stride_bars,
        max_charts=max_charts,
        batch_size=batch_size,
        sample_seed=sample_seed,
    ):
        raw = encode_passages_raw_axes(
            model,
            b_samples,
            device=device,
            include_explicit=True,
            stack_both_1h=True,
        )
        for mode in ("one_hand", "two_hand"):
            for axis, arr in raw[mode].items():
                chunks[mode].setdefault(axis, []).append(arr)

    if not chunks["two_hand"]:
        raise ValueError("No train passages available to fit retrieval calibrators")

    raw_all = {
        mode: {axis: np.concatenate(parts, axis=0) for axis, parts in axes.items()}
        for mode, axes in chunks.items()
    }
    scaler_1h = DescriptorScaler.fit(raw_all["one_hand"]["explicit"])
    scaler_2h = DescriptorScaler.fit(raw_all["two_hand"]["explicit"])
    calibrator = AxisCenterCalibrator.fit(raw_all)
    return scaler_1h, scaler_2h, calibrator


def run_retrieval_evaluation(
    model: DPChartEncoder,
    corpus: Corpus,
    *,
    device: torch.device,
    eval_batch_size: int = 64,
    scaler_max_charts: int | None = None,
    scaler_sample_seed: int = 42,
    val_max_charts: int | None = None,
    sources: tuple[str, ...] = ("iidx_dp",),
    calibrator_out_path: str | Path | None = None,
) -> dict:
    """Run Tier 1 synthetic + Tier 2 val proxy retrieval evaluation (test remains sealed)."""
    scaler_sources = _resolve_scaler_sources(corpus, sources)
    scaler_1h, scaler_2h, calibrator = fit_retrieval_calibrators_from_corpus(
        model,
        corpus,
        device=device,
        sources=scaler_sources,
        max_charts=scaler_max_charts,
        batch_size=eval_batch_size,
        sample_seed=scaler_sample_seed,
    )
    if calibrator_out_path is not None:
        calibrator.save(calibrator_out_path)

    def encode_fn(samples):
        return encode_passages_multi_axis(
            model,
            samples,
            device=device,
            scaler_1h=scaler_1h,
            scaler_2h=scaler_2h,
            calibrator=calibrator,
            include_explicit=True,
        )

    tier1 = evaluate_tier1_synthetic(encode_fn)
    tier2 = evaluate_tier2_val_corpus(
        corpus,
        encode_fn,
        stride_bars=4,
        batch_size=eval_batch_size,
        max_charts=val_max_charts,
    )
    return {
        "corpus_fingerprint": corpus.fingerprint,
        "calibration": "mean_center",
        "tier1_synthetic": tier1,
        "tier2_val_proxy": tier2,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1 Masked Span Reconstruction pretraining for IIDX DP.")
    p.add_argument("--corpus", type=str, required=True, help="Path to schema_version=1 corpus directory.")
    p.add_argument("--out-dir", type=str, required=True, help="Output directory for checkpoints & metrics.")
    p.add_argument("--sources", nargs="+", default=["iidx_dp"], help="Train source filter (default: iidx_dp).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=10_000)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    p.add_argument("--d-hand", type=int, default=96)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--mask-ratio", type=float, default=0.35)
    p.add_argument("--joint-prob", type=float, default=0.70)
    p.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint to resume or evaluate.")
    p.add_argument("--eval-only", action="store_true", help="Skip training and run Tier 1 + Tier 2 val eval.")
    p.add_argument("--resume", action="store_true", help="Resume full training state from --checkpoint.")
    p.add_argument("--eval-every", type=int, default=500, help="Run val MAE loss every N steps (0 disables).")
    p.add_argument("--val-loss-batches", type=int, default=16, help="Batches per val MAE loss evaluation.")
    p.add_argument("--skip-val-eval", action="store_true", help="Skip end-of-run Tier 1/2 val evaluation.")
    p.add_argument("--val-max-charts", type=int, default=None, help="Optional cap on val charts for smoke checks.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rank, _, world_size, device = _setup_distributed()
    is_main = rank == 0
    seed_everything(args.seed + rank)
    use_amp, amp_dtype = _resolve_amp_config(args.amp, device.type)
    if args.resume and not args.checkpoint:
        raise ValueError("--resume requires --checkpoint")

    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Structurally enforce sealed test split.
    corpus = Corpus.open(args.corpus, allow_test=False)
    sources = tuple(args.sources)
    train_indices = _select_train_indices(corpus, sources)
    val_indices = corpus.chart_indices("val")

    cfg = ModelConfig(
        d_hand=args.d_hand,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
    )
    mask_cfg = SpanMaskConfig(mask_ratio=args.mask_ratio, joint_prob=args.joint_prob)
    model = DPChartEncoder(cfg).to(device)

    loaded_ckpt: dict | None = None
    if args.checkpoint:
        loaded_ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        validate_checkpoint_model_config(loaded_ckpt, cfg)
        if not args.eval_only:
            required_keys = {
                "step",
                "epoch",
                "model_state",
                "optimizer_state",
                "scaler_state",
                "seed",
                "corpus_fingerprint",
                "sources",
                "model_config",
            }
            missing_keys = sorted(required_keys - set(loaded_ckpt.keys()))
            if missing_keys:
                raise ValueError(f"Checkpoint is missing full-state fields: {missing_keys}")
        model.load_state_dict(loaded_ckpt["model_state"])

    if is_main:
        meta = {
            "corpus_fingerprint": corpus.fingerprint,
            "sources": list(sources),
            "n_train_charts": int(len(train_indices)),
            "seed": args.seed,
            "world_size": world_size,
            "n_params": count_parameters(model),
            "model_config": model_config_to_dict(cfg),
            "mask_config": {
                "mask_ratio": mask_cfg.mask_ratio,
                "min_span_frames": mask_cfg.min_span_frames,
                "max_span_frames": mask_cfg.max_span_frames,
                "joint_prob": mask_cfg.joint_prob,
            },
        }
        (out_dir / "run_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if not args.eval_only:
        ddp_model: torch.nn.Module = DDP(model, device_ids=[device.index]) if world_size > 1 and device.type == "cuda" else (
            DDP(model) if world_size > 1 else model
        )
        optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=use_amp and amp_dtype == torch.float16 and device.type == "cuda",
        )

        step = 0
        epoch = 0
        best_val_loss = float("inf")
        if loaded_ckpt is not None:
            optimizer.load_state_dict(loaded_ckpt["optimizer_state"])
            if loaded_ckpt.get("scaler_state") is not None:
                scaler.load_state_dict(loaded_ckpt["scaler_state"])
            step = int(loaded_ckpt["step"])
            epoch = int(loaded_ckpt["epoch"])
            best_val_loss = float(loaded_ckpt.get("best_val_loss", float("inf")))

        ds = RandomCropMAEDataset(
            corpus,
            train_indices,
            epoch_samples=max(args.batch_size * 64, args.steps * args.batch_size),
            mask_cfg=mask_cfg,
            base_seed=args.seed + rank * 997,
        )
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )

        metrics_path = out_dir / "metrics.jsonl"
        t0 = time.time()
        ddp_model.train()
        raw_model = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model

        while step < args.steps:
            ds.set_epoch(epoch)
            for batch in loader:
                if step >= args.steps:
                    break
                lr = _cosine_lr(step, args.steps, args.warmup_steps, args.lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                h1 = batch["hand_1p"].to(device, non_blocking=True)
                h2 = batch["hand_2p"].to(device, non_blocking=True)
                rhy = batch["rhythm"].to(device, non_blocking=True)
                m1 = batch["mask_1p"].to(device, non_blocking=True)
                m2 = batch["mask_2p"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    out = ddp_model(h1, h2, rhy, m1, m2)
                    loss = out["loss"]

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()

                step += 1
                if is_main and (step == 1 or step % args.log_every == 0 or step == args.steps):
                    rec = {
                        "step": step,
                        "lr": round(lr, 7),
                        "loss": round(float(loss.item()), 5),
                        "loss_onset": round(float(out["loss_onset"].item()), 5),
                        "loss_hold_active": round(float(out["loss_hold_active"].item()), 5),
                        "loss_hold_kind": round(float(out["loss_hold_kind"].item()), 5),
                        "loss_offset": round(float(out["loss_offset"].item()), 5),
                        "elapsed_s": round(time.time() - t0, 1),
                    }
                    with metrics_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    print(json.dumps(rec), flush=True)

                if is_main and args.eval_every > 0 and step % args.eval_every == 0:
                    val_loss = evaluate_val_mae_loss(
                        raw_model,
                        corpus,
                        val_indices,
                        device=device,
                        batch_size=args.batch_size,
                        n_batches=args.val_loss_batches,
                        mask_cfg=mask_cfg,
                        use_amp=use_amp,
                        amp_dtype=amp_dtype,
                    )
                    if val_loss is not None:
                        val_rec = {
                            "step": step,
                            "val_loss": round(float(val_loss), 5),
                            "elapsed_s": round(time.time() - t0, 1),
                        }
                        with metrics_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(val_rec) + "\n")
                        print(json.dumps(val_rec), flush=True)
                        if val_loss < best_val_loss:
                            best_val_loss = float(val_loss)
                            save_training_checkpoint(
                                out_dir / "best.pt",
                                step=step,
                                epoch=epoch,
                                model=raw_model,
                                optimizer=optimizer,
                                scaler=scaler,
                                seed=args.seed,
                                corpus_fingerprint=corpus.fingerprint,
                                sources=sources,
                                model_config=model_config_to_dict(cfg),
                                best_val_loss=best_val_loss,
                            )

                if is_main and (step % args.save_every == 0 or step == args.steps):
                    save_training_checkpoint(
                        out_dir / "latest.pt",
                        step=step,
                        epoch=epoch,
                        model=raw_model,
                        optimizer=optimizer,
                        scaler=scaler,
                        seed=args.seed,
                        corpus_fingerprint=corpus.fingerprint,
                        sources=sources,
                        model_config=model_config_to_dict(cfg),
                        best_val_loss=best_val_loss if best_val_loss != float("inf") else None,
                    )
            epoch += 1

    if is_main and not args.skip_val_eval:
        report = run_retrieval_evaluation(
            model,
            corpus,
            device=device,
            val_max_charts=args.val_max_charts,
            sources=sources,
            calibrator_out_path=out_dir / "axis_calibrator.npz",
        )
        (out_dir / "val_retrieval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report["tier2_val_proxy"], indent=2), flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
