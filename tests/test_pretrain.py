"""Offline synthetic unit tests for iidx_dp.pretrain (CPU-only, optional torch)."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from iidx_dp.corpus import RAW_DP_LANES, REQUIRED_TABLE_COLUMNS, SCHEMA_VERSION, STRING_COLUMNS, TAP


def _make_row(chart_id: str, song_group_id: str, split: str, title: str, n_events: int) -> dict:
    row: dict = {col: np.nan for col in REQUIRED_TABLE_COLUMNS}
    for col in STRING_COLUMNS:
        row[col] = ""
    row.update(
        {
            "chart_id": chart_id,
            "song_group_id": song_group_id,
            "source": "iidx_dp",
            "source_uri": f"synthetic://{chart_id}",
            "split": split,
            "title": title,
            "diftype": "ANOTHER",
            "level": 12,
            "n_events": n_events,
            "has_holds": False,
            "has_stops": False,
            "has_mines": False,
            "has_random": False,
            "label_match_method": "unmatched",
        }
    )
    return row


def _write_synthetic_corpus(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    charts = []
    for i, (chart_id, split, n_events) in enumerate(
        (("train_c0", "train", 8), ("val_c1", "val", 6), ("test_c2", "test", 4))
    ):
        lanes = np.zeros((n_events, RAW_DP_LANES), dtype=np.uint8)
        lanes[:, 1] = TAP
        lanes[::2, 8] = TAP
        times = np.arange(n_events, dtype=np.float64) * 100.0
        beats = np.arange(n_events, dtype=np.float64) * 0.5
        meta = _make_row(chart_id, f"group_{i}", split, chart_id, n_events)
        charts.append((meta, lanes, times, beats, np.array([0.0]), np.array([150.0])))

    offsets = [0]
    bpm_offsets = [0]
    all_lanes, all_times, all_beats, all_bpm_beats, all_bpm_values = [], [], [], [], []
    for meta, lanes, times, beats, bpm_b, bpm_v in charts:
        all_lanes.append(lanes)
        all_times.append(times)
        all_beats.append(beats)
        all_bpm_beats.append(bpm_b)
        all_bpm_values.append(bpm_v)
        offsets.append(offsets[-1] + len(lanes))
        bpm_offsets.append(bpm_offsets[-1] + len(bpm_b))

    pd.DataFrame([meta for meta, *_ in charts]).to_parquet(root / "charts.parquet", index=False)
    np.savez_compressed(
        root / "events.npz",
        offsets=np.array(offsets, dtype=np.int64),
        lanes=np.concatenate(all_lanes, axis=0),
        times_ms=np.concatenate(all_times),
        beats=np.concatenate(all_beats),
        bpm_offsets=np.array(bpm_offsets, dtype=np.int64),
        bpm_beats=np.concatenate(all_bpm_beats),
        bpm_values=np.concatenate(all_bpm_values),
    )
    (root / "dataset_info.json").write_text(
        json.dumps({"schema_version": SCHEMA_VERSION, "charts": len(charts)}, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = []
    for name in sorted(p.name for p in root.iterdir() if p.is_file()):
        digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}\n")
    (root / "MANIFEST.sha256").write_text("".join(lines), encoding="utf-8")
    return root


@unittest.skipIf(torch is None, "torch optional dependency not installed")
class TestPretrain(unittest.TestCase):
    def setUp(self) -> None:
        from iidx_dp import pretrain
        from iidx_dp.model import DPChartEncoder, ModelConfig

        self.pretrain = pretrain
        torch.manual_seed(0)
        self.cfg = ModelConfig(d_hand=8, d_model=16, n_layers=1, n_heads=2, dropout=0.0)
        self.model = DPChartEncoder(self.cfg)

    def _batch(self):
        g = torch.Generator().manual_seed(7)
        b, t_len = 1, 16
        h1 = torch.zeros((b, t_len, 72))
        h2 = torch.zeros((b, t_len, 72))
        h1[:, ::4, 0] = 1.0
        h2[:, 1::4, 1] = 1.0
        rhy = torch.randn((b, t_len, 6), generator=g) * 0.1
        m1 = torch.zeros((b, t_len), dtype=torch.bool)
        m2 = torch.zeros((b, t_len), dtype=torch.bool)
        m1[:, 4:12] = True
        m2[:, 4:8] = True
        return h1, h2, rhy, m1, m2

    def test_atomic_save_and_checkpoint_resume_continuity(self) -> None:
        opt = torch.optim.AdamW(self.model.parameters(), lr=1e-2)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        h1, h2, rhy, m1, m2 = self._batch()

        self.model.train()
        opt.zero_grad(set_to_none=True)
        out = self.model(h1, h2, rhy, m1, m2)
        out["loss"].backward()
        opt.step()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpt_path = tmp_dir / "latest.pt"
            self.pretrain.save_training_checkpoint(
                ckpt_path,
                step=7,
                epoch=3,
                model=self.model,
                optimizer=opt,
                scaler=scaler,
                seed=42,
                corpus_fingerprint="synthetic-fp",
                sources=("iidx_dp",),
                model_config=self.pretrain.model_config_to_dict(self.cfg),
            )
            self.assertTrue(ckpt_path.is_file())
            self.assertEqual([p.name for p in tmp_dir.iterdir() if p.name.endswith(".tmp")], [])

            from iidx_dp.model import DPChartEncoder

            model2 = DPChartEncoder(self.cfg)
            opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-2)
            scaler2 = torch.amp.GradScaler("cuda", enabled=False)
            ckpt = self.pretrain.load_training_checkpoint(
                ckpt_path,
                model=model2,
                cfg=self.cfg,
                device=torch.device("cpu"),
                optimizer=opt2,
                scaler=scaler2,
                require_full_state=True,
            )
            self.assertEqual(ckpt["step"], 7)
            self.assertEqual(ckpt["epoch"], 3)
            self.assertEqual(ckpt["sources"], ["iidx_dp"])

            # Restored model + optimizer must continue identically to the original.
            model2.train()
            opt.zero_grad(set_to_none=True)
            loss_a = self.model(h1, h2, rhy, m1, m2)["loss"]
            loss_a.backward()
            opt.step()
            opt2.zero_grad(set_to_none=True)
            loss_b = model2(h1, h2, rhy, m1, m2)["loss"]
            loss_b.backward()
            opt2.step()
            self.assertAlmostEqual(float(loss_a.item()), float(loss_b.item()), places=6)
            for p_a, p_b in zip(self.model.parameters(), model2.parameters()):
                self.assertTrue(torch.allclose(p_a, p_b, atol=1e-6))

            # Mismatched model_config must be rejected.
            other_cfg = type(self.cfg)(d_hand=16, d_model=16, n_layers=1, n_heads=2, dropout=0.0)
            with self.assertRaises(ValueError):
                self.pretrain.load_training_checkpoint(
                    ckpt_path,
                    model=DPChartEncoder(other_cfg),
                    cfg=other_cfg,
                    device=torch.device("cpu"),
                )

            # Failed writes must not leave a partial target or temp file behind.
            bad_path = tmp_dir / "bad.pt"
            with mock.patch.object(self.pretrain.torch, "save", side_effect=RuntimeError("disk full")):
                with self.assertRaises(RuntimeError):
                    self.pretrain.atomic_torch_save({"x": 1}, bad_path)
            self.assertFalse(bad_path.exists())
            self.assertEqual([p for p in tmp_dir.iterdir() if p.name.startswith(".bad.pt.")], [])

    def test_val_mae_loss_on_tiny_synthetic_corpus(self) -> None:
        from iidx_dp.corpus import Corpus
        from iidx_dp.masking import SpanMaskConfig

        with tempfile.TemporaryDirectory() as tmp:
            corpus = Corpus.open(_write_synthetic_corpus(Path(tmp) / "corpus"), allow_test=False)
            val_indices = corpus.chart_indices("val")
            self.assertEqual(len(val_indices), 1)

            self.model.train()
            loss_a = self.pretrain.evaluate_val_mae_loss(
                self.model,
                corpus,
                val_indices,
                device=torch.device("cpu"),
                batch_size=2,
                n_batches=2,
                mask_cfg=SpanMaskConfig(mask_ratio=0.35, min_span_frames=4, max_span_frames=8),
                n_frames=64,
                use_amp=False,
            )
            self.assertTrue(self.model.training)
            self.assertIsNotNone(loss_a)
            self.assertTrue(np.isfinite(loss_a))
            self.assertGreaterEqual(loss_a, 0.0)

            loss_b = self.pretrain.evaluate_val_mae_loss(
                self.model,
                corpus,
                val_indices,
                device=torch.device("cpu"),
                batch_size=2,
                n_batches=2,
                mask_cfg=SpanMaskConfig(mask_ratio=0.35, min_span_frames=4, max_span_frames=8),
                n_frames=64,
                use_amp=False,
            )
            self.assertAlmostEqual(loss_a, loss_b, places=6)

    def test_invalid_cpu_fp16_amp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.pretrain._resolve_amp_config("fp16", "cpu")
        with self.assertWarns(RuntimeWarning):
            use_amp, amp_dtype = self.pretrain._resolve_amp_config("bf16", "cpu")
        self.assertTrue(use_amp)
        self.assertEqual(amp_dtype, torch.bfloat16)
        use_amp, _ = self.pretrain._resolve_amp_config("none", "cpu")
        self.assertFalse(use_amp)

    def test_run_retrieval_evaluation_fits_and_saves_mean_center_calibrator(self) -> None:
        from iidx_dp.calibration import AxisCenterCalibrator
        from iidx_dp.corpus import Corpus

        # Build a tiny synthetic corpus with 8-bar charts so 4-bar passages exist in train & val.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "corpus"
            root.mkdir(parents=True, exist_ok=True)
            charts = []
            for i, (cid, split) in enumerate(
                (("tr_0", "train"), ("tr_1", "train"), ("va_0", "val"), ("va_1", "val"), ("te_0", "test"))
            ):
                beats = np.arange(0.0, 32.0, 0.5, dtype=np.float64)  # 8 bars (64 events)
                n_ev = len(beats)
                lanes = np.zeros((n_ev, RAW_DP_LANES), dtype=np.uint8)
                lanes[:, 1 + (i % 7)] = TAP
                lanes[:, 8 + ((i + 2) % 7)] = TAP
                times = beats * (60_000.0 / 150.0)
                meta = _make_row(cid, f"grp_{i}", split, cid, n_ev)
                charts.append((meta, lanes, times, beats, np.array([0.0]), np.array([150.0])))

            offsets, bpm_offsets = [0], [0]
            all_l, all_t, all_b, all_bb, all_bv = [], [], [], [], []
            for meta, lanes, times, beats, bb, bv in charts:
                all_l.append(lanes)
                all_t.append(times)
                all_b.append(beats)
                all_bb.append(bb)
                all_bv.append(bv)
                offsets.append(offsets[-1] + len(lanes))
                bpm_offsets.append(bpm_offsets[-1] + len(bb))

            pd.DataFrame([m for m, *_ in charts]).to_parquet(root / "charts.parquet", index=False)
            np.savez_compressed(
                root / "events.npz",
                offsets=np.array(offsets, dtype=np.int64),
                lanes=np.concatenate(all_l, axis=0),
                times_ms=np.concatenate(all_t),
                beats=np.concatenate(all_b),
                bpm_offsets=np.array(bpm_offsets, dtype=np.int64),
                bpm_beats=np.concatenate(all_bb),
                bpm_values=np.concatenate(all_bv),
            )
            (root / "dataset_info.json").write_text(
                json.dumps({"schema_version": SCHEMA_VERSION, "charts": len(charts)}, indent=2) + "\n",
                encoding="utf-8",
            )
            lines = [
                f"{hashlib.sha256((root / name).read_bytes()).hexdigest()}  {name}\n"
                for name in sorted(p.name for p in root.iterdir() if p.is_file())
            ]
            (root / "MANIFEST.sha256").write_text("".join(lines), encoding="utf-8")

            corpus = Corpus.open(root, allow_test=False)
            cal_path = Path(tmp) / "axis_calibrator.npz"
            # Verify default scaler_max_charts=None fits on all train charts without truncation.
            report = self.pretrain.run_retrieval_evaluation(
                self.model,
                corpus,
                device=torch.device("cpu"),
                eval_batch_size=8,
                sources=("iidx_dp",),
                calibrator_out_path=cal_path,
            )
            self.assertEqual(report["calibration"], "mean_center")
            self.assertTrue(cal_path.is_file())
            cal = AxisCenterCalibrator.load(cal_path)
            self.assertEqual(cal.one_hand_local.dim, 2 * self.cfg.d_hand)
            self.assertEqual(cal.two_hand_local.dim, 4 * self.cfg.d_hand)
            self.assertEqual(cal.two_hand_context.dim, 2 * self.cfg.d_model)
            self.assertAlmostEqual(
                report["tier2_val_proxy"]["iidx_dp"]["two_hand"]["combined"]["mirror_mean_cos"],
                1.0,
                places=4,
            )


if __name__ == "__main__":
    unittest.main()
