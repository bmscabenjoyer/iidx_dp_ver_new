"""Single-device DP fusion pretraining over frozen H3 with reproducible sampling and validation."""

import argparse
import json
import math
from pathlib import Path

import torch

from iidx_dp.corpus import Corpus
from iidx_dp.dp_model import DPFusionModel, collate_dp_inputs, load_frozen_h3
from iidx_dp.dp_sampling import CROP_MS, DPSampler
from iidx_dp.eval_dp import (
    DP_VAL_SEED, dp_async_validation_set, dp_hold_validation_set, dp_loss,
    dp_validation_set, evaluate_dp, evaluate_frozen_h3_baseline,
)
from iidx_dp.hand_objectives import DEFAULT_TIMING_WEIGHT
from iidx_dp.pretrain import _cosine_lr, _resolve_amp_config, atomic_torch_save


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--h3-checkpoint", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--schedule-steps", type=int,
                        help="Total steps for cosine LR decay (defaults to --steps)")
    parser.add_argument("--timing-weight", type=float, default=DEFAULT_TIMING_WEIGHT)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--val-crops", type=int, default=256, help="Crops per task")
    parser.add_argument("--hold-val-crops", type=int, default=64,
                        help="Additional hold-bearing validation placement crops")
    parser.add_argument("--async-val-crops", type=int, default=64)
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", choices=("none", "auto", "bf16", "fp16"), default="none")
    parser.add_argument("--resume", type=Path, help="Continue to --steps total steps")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate --resume")
    args = parser.parse_args(argv)
    if args.eval_only and not args.resume:
        parser.error("--eval-only requires --resume")
    if min(args.steps, args.batch_size, args.eval_every, args.log_every, args.val_crops) < 1:
        parser.error("counts and intervals must be positive")
    if min(args.warmup_steps, args.hold_val_crops, args.async_val_crops) < 0:
        parser.error("warmup steps and optional validation counts must be nonnegative")
    if args.schedule_steps is not None and args.schedule_steps < 1:
        parser.error("--schedule-steps must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0 or args.seed < 0:
        parser.error("expected a positive finite learning rate and nonnegative seed")
    if not (0.0 < args.min_lr_ratio <= 1.0):
        parser.error("--min-lr-ratio must be in (0, 1]")
    if not math.isfinite(args.timing_weight) or args.timing_weight <= 0:
        parser.error("--timing-weight must be positive and finite")
    if not (0.0 <= args.dropout < 1.0):
        parser.error("--dropout must be in [0, 1)")
    if args.schedule_steps is None:
        args.schedule_steps = args.steps
    return args


def _val_objective(val_report: dict, timing_weight: float) -> float:
    return 0.5 * (val_report["placement"]["loss"] + timing_weight * val_report["timing"]["kl"])


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    use_amp, amp_dtype = _resolve_amp_config(args.amp, args.device)
    amp_precision = ("bf16" if amp_dtype == torch.bfloat16 else "fp16") if use_amp else "fp32"
    latest = args.out_dir / "latest.pt"
    best = args.out_dir / "best.pt"
    if not args.eval_only:
        h3_resolved = args.h3_checkpoint.resolve()
        if h3_resolved in (latest.resolve(), best.resolve()):
            raise ValueError("--out-dir would overwrite --h3-checkpoint")
        if args.resume:
            if latest.exists() and args.resume.resolve() != latest.resolve():
                raise FileExistsError(f"Use a fresh output directory or --resume {latest}")
        elif latest.exists() or best.exists():
            raise FileExistsError(f"Output directory already contains checkpoints; use a fresh dir or --resume {latest}")
    torch.manual_seed(args.seed)
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    corpus = Corpus.open(args.corpus, allow_test=False)
    h3_model, h3_config = load_frozen_h3(args.h3_checkpoint, device=args.device)
    if h3_config.get("fingerprint") != corpus.fingerprint:
        raise ValueError("frozen H3 checkpoint corpus fingerprint does not match --corpus")
    model = DPFusionModel(
        h3_model, d_model=args.d_model, n_layers=args.n_layers, heads=args.heads,
        dropout=args.dropout, freeze_hand_encoder=True,
    ).to(args.device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp and amp_dtype == torch.float16 and args.device == "cuda",
    )
    sampler = DPSampler(corpus, "train", args.seed)
    schedule_steps = args.schedule_steps
    config = {
        "h3_config": h3_config, "seed": args.seed, "fingerprint": corpus.fingerprint,
        "batch_size": args.batch_size, "lr": args.lr, "warmup_steps": args.warmup_steps,
        "min_lr_ratio": args.min_lr_ratio, "schedule_steps": schedule_steps,
        "timing_weight": args.timing_weight,
        "d_model": args.d_model, "n_layers": args.n_layers, "heads": args.heads,
        "dropout": args.dropout, "amp": args.amp, "amp_precision": amp_precision,
        "crop_ms": CROP_MS, "dp_val_seed": DP_VAL_SEED,
        "val_crops": args.val_crops, "hold_val_crops": args.hold_val_crops,
        "async_val_crops": args.async_val_crops,
    }
    step = 0
    best_val = float("inf")
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        expected = dict(config)
        saved = dict(state["config"])
        saved.setdefault("amp", "none")
        saved.setdefault("amp_precision", "fp32")
        if args.eval_only:
            expected.pop("schedule_steps", None)
            saved.pop("schedule_steps", None)
            expected.pop("amp", None)
            saved.pop("amp", None)
            expected.pop("amp_precision", None)
            saved.pop("amp_precision", None)
        if saved != expected:
            raise ValueError("checkpoint configuration or corpus mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scaler.is_enabled() and "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        sampler.rng.bit_generator.state = state["rng"]
        sampler.counts.update(state["counts"])
        torch.set_rng_state(state["torch_rng"])
        if args.device == "cuda" and torch.cuda.is_available() and "cuda_rng" in state:
            torch.cuda.set_rng_state(state["cuda_rng"])
        step = state["step"]
        # Only inherit historical best_val if best.pt exists in this output directory.
        best_val = float(state.get("best_val", float("inf"))) if best.exists() else float("inf")
        if not args.eval_only and step >= args.steps:
            raise ValueError("--steps must exceed the completed checkpoint step")

    validation = dp_validation_set(corpus, args.val_crops)
    subsets = {
        "hold_rows": dp_hold_validation_set(corpus, args.hold_val_crops),
        "async_rows": dp_async_validation_set(corpus, args.async_val_crops),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"config": config, "start_step": step, "steps": args.steps,
                      "schedule_steps": schedule_steps}), flush=True)

    def report(**metrics: object) -> None:
        record = {"step": step, "counts": dict(sampler.counts), **metrics}
        line = json.dumps(record, allow_nan=False)
        print(line, flush=True)
        with (args.out_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def checkpoint_payload() -> dict:
        payload = {
            "config": config, "step": step, "best_val": best_val,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "counts": dict(sampler.counts), "rng": sampler.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
        }
        if args.device == "cuda" and torch.cuda.is_available():
            payload["cuda_rng"] = torch.cuda.get_rng_state()
        if scaler.is_enabled():
            payload["scaler"] = scaler.state_dict()
        return payload

    if step == 0 or args.eval_only:
        baseline = evaluate_frozen_h3_baseline(h3_model, validation, args.batch_size, **subsets)
        if args.eval_only:
            val_rep = evaluate_dp(model, validation, args.batch_size, **subsets)
            report(
                frozen_h3_baseline=baseline, val=val_rep,
                val_objective=_val_objective(val_rep, args.timing_weight),
            )
            return
        report(frozen_h3_baseline=baseline)

    consecutive_skips = 0
    while step < args.steps:
        lr = _cosine_lr(step, schedule_steps, args.warmup_steps, args.lr, args.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr
        examples = []
        for _ in range(args.batch_size):
            task = "timing" if sampler.rng.random() < 0.5 else "placement"
            examples.append(sampler.draw(task))
        batch = collate_dp_inputs([ex.inputs for ex in examples], args.device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=args.device, dtype=amp_dtype, enabled=use_amp):
            loss = dp_loss(model(batch), examples, timing_weight=args.timing_weight)
        if scaler.is_enabled():
            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable, 1.0, error_if_nonfinite=False
            )
            scaler.step(optimizer)
            scaler.update()
            if (not bool(torch.isfinite(grad_norm))) or (scaler.get_scale() < scale_before):
                sampler.counts["amp_skipped"] += 1
                consecutive_skips += 1
                if consecutive_skips >= 100:
                    raise FloatingPointError("AMP GradScaler skipped 100 consecutive steps")
                continue
            consecutive_skips = 0
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
        step += 1
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            report(train_loss=loss.item(), lr=lr)
        if step % args.eval_every == 0 or step == args.steps:
            val_rep = evaluate_dp(model, validation, args.batch_size, **subsets)
            val_obj = _val_objective(val_rep, args.timing_weight)
            is_best = val_obj < best_val
            if is_best:
                best_val = val_obj
            payload = checkpoint_payload()
            # Persist best.pt before latest.pt so an interruption cannot leave a stale best_val.
            if is_best:
                atomic_torch_save(payload, best)
            atomic_torch_save(payload, latest)
            report(val=val_rep, val_objective=val_obj)


if __name__ == "__main__":
    main()
