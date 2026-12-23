"""Offline CPU PyTorch unit tests for iidx_dp.model and pretraining smoke check."""

from __future__ import annotations

import unittest

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from iidx_dp.eval_retrieval import build_synthetic_triplets
from iidx_dp.masking import SpanMaskConfig, sample_span_masks
from iidx_dp.time_grid import CROP_FRAMES, HAND_FLAT_CHANNELS, RHYTHM_CHANNELS, TOKEN_STRIDE, mirror_sample


@unittest.skipIf(torch is None, "torch optional dependency not installed")
class TestModel(unittest.TestCase):
    def setUp(self) -> None:
        from iidx_dp.model import DPChartEncoder, ModelConfig

        torch.manual_seed(0)
        self.cfg = ModelConfig(d_hand=32, d_model=64, n_layers=2, n_heads=4, dropout=0.0)
        self.model = DPChartEncoder(self.cfg)
        self.model.eval()

    def test_exact_target_hiding_invariance_through_cnn_and_transformer(self) -> None:
        # Changing any masked target frame must NOT change encoder outputs or decoder predictions.
        b, t_len = 2, 160
        g = torch.Generator().manual_seed(42)
        h1 = torch.rand((b, t_len, HAND_FLAT_CHANNELS), generator=g)
        h2 = torch.rand((b, t_len, HAND_FLAT_CHANNELS), generator=g)
        rhy = torch.randn((b, t_len, RHYTHM_CHANNELS), generator=g)
        m1 = torch.zeros((b, t_len), dtype=torch.bool)
        m2 = torch.zeros((b, t_len), dtype=torch.bool)
        m1[:, 40:100] = True
        m2[:, 40:80] = True  # mix of joint [40:80] and 1P-only [80:100]

        h1_mut = h1.clone()
        h2_mut = h2.clone()
        h1_mut[m1] = 12345.0
        h2_mut[m2] = -98765.0

        with torch.no_grad():
            out_a = self.model.forward_mae(h1, h2, rhy, m1, m2)
            out_b = self.model.forward_mae(h1_mut, h2_mut, rhy, m1, m2)

        self.assertTrue(torch.equal(out_a["h_1p"], out_b["h_1p"]))
        self.assertTrue(torch.equal(out_a["h_2p"], out_b["h_2p"]))
        self.assertTrue(torch.equal(out_a["h_dp"], out_b["h_dp"]))
        self.assertTrue(torch.equal(out_a["pred_1p"], out_b["pred_1p"]))
        self.assertTrue(torch.equal(out_a["pred_2p"], out_b["pred_2p"]))

    def test_unmasked_frame_mutation_changes_output_positive_control(self) -> None:
        b, t_len = 2, 160
        g = torch.Generator().manual_seed(43)
        h1 = torch.rand((b, t_len, HAND_FLAT_CHANNELS), generator=g)
        h2 = torch.rand((b, t_len, HAND_FLAT_CHANNELS), generator=g)
        rhy = torch.randn((b, t_len, RHYTHM_CHANNELS), generator=g)
        m1 = torch.zeros((b, t_len), dtype=torch.bool)
        m2 = torch.zeros((b, t_len), dtype=torch.bool)
        m1[:, 40:100] = True
        m2[:, 40:80] = True

        h1_mut = h1.clone()
        h1_mut[~m1] = h1_mut[~m1] + 1.0

        with torch.no_grad():
            out_a = self.model.forward_mae(h1, h2, rhy, m1, m2)
            out_b = self.model.forward_mae(h1_mut, h2, rhy, m1, m2)

        self.assertFalse(torch.allclose(out_a["h_1p"], out_b["h_1p"]))
        self.assertFalse(torch.allclose(out_a["h_dp"], out_b["h_dp"]))
        self.assertFalse(torch.allclose(out_a["pred_1p"], out_b["pred_1p"]))

    def test_canonical_stem_equivalence_and_side_awareness(self) -> None:
        from iidx_dp.model import encode_passages_multi_axis

        b, t_len = 2, 160
        g = torch.Generator().manual_seed(44)
        h1 = torch.rand((b, t_len, HAND_FLAT_CHANNELS), generator=g)
        h2 = torch.rand((b, t_len, HAND_FLAT_CHANNELS), generator=g)
        rhy = torch.randn((b, t_len, RHYTHM_CHANNELS), generator=g)

        with torch.no_grad():
            seq_ab = self.model.encode_sequences(h1, h2, rhy)
            seq_ba = self.model.encode_sequences(h2, h1, rhy)

        # Shared-weight stem: canonical 1P stream of (h1, h2) equals canonical 2P of (h2, h1).
        self.assertTrue(torch.allclose(seq_ab["h_1p"], seq_ba["h_2p"], atol=1e-6))
        self.assertTrue(torch.allclose(seq_ab["h_2p"], seq_ba["h_1p"], atol=1e-6))
        # Side embeddings make raw fused Transformer output side-aware.
        self.assertFalse(torch.allclose(seq_ab["h_dp"], seq_ba["h_dp"], atol=1e-5))

        # Swap-symmetrized 2H readouts remain identical under 1P/2P mirroring.
        triplets = build_synthetic_triplets()
        s_asym = next(t.anchor for t in triplets if t.name == "2h_mirror_1p2p_exact")
        s_mir = mirror_sample(s_asym)
        enc = encode_passages_multi_axis(self.model, [s_asym, s_mir], include_explicit=False)
        for axis in ("local_cnn", "context_tr"):
            cos = float(np.dot(enc["two_hand"][axis][0], enc["two_hand"][axis][1]))
            self.assertAlmostEqual(cos, 1.0, places=5, msg=f"2H axis {axis} broke swap symmetry")

    def test_frame_mask_only_padding_invariance(self) -> None:
        g = torch.Generator().manual_seed(45)
        t_solo, t_pad = 88, 160
        h1_solo = torch.rand((1, t_solo, HAND_FLAT_CHANNELS), generator=g)
        h2_solo = torch.rand((1, t_solo, HAND_FLAT_CHANNELS), generator=g)
        rhy_solo = torch.randn((1, t_solo, RHYTHM_CHANNELS), generator=g)
        fmask_solo = torch.ones((1, t_solo), dtype=torch.bool)

        h1_batch = torch.rand((2, t_pad, HAND_FLAT_CHANNELS), generator=g)
        h2_batch = torch.rand((2, t_pad, HAND_FLAT_CHANNELS), generator=g)
        rhy_batch = torch.randn((2, t_pad, RHYTHM_CHANNELS), generator=g)
        h1_batch[0, :t_solo] = h1_solo[0]
        h2_batch[0, :t_solo] = h2_solo[0]
        rhy_batch[0, :t_solo] = rhy_solo[0]
        fmask_batch = torch.ones((2, t_pad), dtype=torch.bool)
        fmask_batch[0, t_solo:] = False

        h1_garbage = h1_batch.clone()
        h2_garbage = h2_batch.clone()
        rhy_garbage = rhy_batch.clone()
        h1_garbage[0, t_solo:] = 999.0
        h2_garbage[0, t_solo:] = -777.0
        rhy_garbage[0, t_solo:] = 321.0

        with torch.no_grad():
            solo = self.model.encode_sequences(h1_solo, h2_solo, rhy_solo, frame_mask=fmask_solo)
            batched = self.model.encode_sequences(h1_batch, h2_batch, rhy_batch, frame_mask=fmask_batch)
            batched_garbage = self.model.encode_sequences(
                h1_garbage, h2_garbage, rhy_garbage, frame_mask=fmask_batch
            )

        # Auto-derived token_mask must isolate padded tokens so valid tokens match solo exactly.
        for key in ("h_1p", "h_2p", "h_dp"):
            self.assertTrue(torch.allclose(batched[key][0, : t_solo // TOKEN_STRIDE], solo[key][0], atol=1e-5))
            self.assertTrue(
                torch.allclose(
                    batched[key][0, : t_solo // TOKEN_STRIDE],
                    batched_garbage[key][0, : t_solo // TOKEN_STRIDE],
                    atol=1e-6,
                )
            )

    def test_all_false_token_mask_finite_output(self) -> None:
        from iidx_dp.model import _masked_mean_max_pool

        b, t_len = 2, 64
        g = torch.Generator().manual_seed(46)
        h1 = torch.rand((b, t_len, HAND_FLAT_CHANNELS), generator=g)
        h2 = torch.rand((b, t_len, HAND_FLAT_CHANNELS), generator=g)
        rhy = torch.randn((b, t_len, RHYTHM_CHANNELS), generator=g)
        m1 = torch.zeros((b, t_len), dtype=torch.bool)
        m2 = torch.zeros((b, t_len), dtype=torch.bool)
        m1[:, 16:32] = True
        m2[:, 16:32] = True
        token_mask = torch.zeros((b, t_len // TOKEN_STRIDE), dtype=torch.bool)

        with torch.no_grad():
            out = self.model.forward_mae(h1, h2, rhy, m1, m2, token_mask=token_mask)
        for key in ("h_1p", "h_2p", "h_dp", "pred_1p", "pred_2p", "loss"):
            self.assertTrue(torch.isfinite(out[key]).all(), f"non-finite output in {key}")

        seq = torch.randn((2, 4, 8))
        pooled = _masked_mean_max_pool(seq, torch.zeros((2, 4), dtype=torch.bool))
        self.assertTrue(torch.equal(pooled, torch.zeros_like(pooled)))

    def test_mirror_symmetry_and_canonical_stem_equivalence(self) -> None:
        from iidx_dp.model import encode_passages_multi_axis

        triplets = build_synthetic_triplets()
        s_asym = next(t.anchor for t in triplets if t.name == "2h_mirror_1p2p_exact")
        s_mir = mirror_sample(s_asym)

        enc = encode_passages_multi_axis(self.model, [s_asym, s_mir], include_explicit=True)
        # Swap-symmetrized 2H local_cnn and context_tr must match identically on mirrored charts.
        for axis in ("local_cnn", "context_tr", "explicit"):
            v_orig, v_mir = enc["two_hand"][axis][0], enc["two_hand"][axis][1]
            cos = float(np.dot(v_orig, v_mir))
            self.assertAlmostEqual(cos, 1.0, places=5, msg=f"2H axis {axis} broke mirror symmetry")

    def test_padding_invariance_and_default_param_budget(self) -> None:
        from iidx_dp.model import DPChartEncoder, ModelConfig, count_parameters, encode_passages_multi_axis

        default_model = DPChartEncoder(ModelConfig())
        n_params = count_parameters(default_model)
        # Default model should sit cleanly in the ~1.0M-3.0M lightweight hybrid range.
        self.assertGreater(n_params, 1_000_000)
        self.assertLess(n_params, 3_000_000)

        triplets = build_synthetic_triplets()
        s_short = triplets[0].anchor  # 150 BPM -> 640 frames
        s_fast = next(t.negative for t in triplets if t.name == "1h_tempo_8pct_vs_37pct")  # 205 BPM -> ~469 frames

        # Encoding s_fast alone vs batched with longer s_short must match closely on token-masked pooling.
        solo = encode_passages_multi_axis(self.model, [s_fast], include_explicit=False)
        batched = encode_passages_multi_axis(self.model, [s_short, s_fast], include_explicit=False)
        cos_ctx = float(np.dot(solo["two_hand"]["context_tr"][0], batched["two_hand"]["context_tr"][1]))
        self.assertGreater(cos_ctx, 0.999)

    def test_two_step_mae_training_smoke_check(self) -> None:
        self.model.train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        rng = np.random.default_rng(11)
        t_len = 320  # 3.2 s synthetic smoke crop (divisible by TOKEN_STRIDE=8)
        m1, m2 = sample_span_masks(t_len, rng, SpanMaskConfig(min_span_frames=40, max_span_frames=80))

        h1 = torch.zeros((2, t_len, HAND_FLAT_CHANNELS))
        h2 = torch.zeros((2, t_len, HAND_FLAT_CHANNELS))
        h1[:, ::10, 0] = 1.0  # synthetic taps
        h2[:, ::10, 1] = 1.0  # synthetic hold starts
        h2[:, :, 2] = 1.0     # synthetic hold active
        h2[:, :, 4] = 1.0     # CN kind
        rhy = torch.zeros((2, t_len, RHYTHM_CHANNELS))
        m1_t = torch.from_numpy(np.stack([m1, m1], axis=0))
        m2_t = torch.from_numpy(np.stack([m2, m2], axis=0))

        losses = []
        for _ in range(2):
            opt.zero_grad()
            out = self.model.forward_mae(h1, h2, rhy, m1_t, m2_t)
            loss = out["loss"]
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))

        self.assertEqual(len(losses), 2)
        self.assertEqual(CROP_FRAMES % TOKEN_STRIDE, 0)


if __name__ == "__main__":
    unittest.main()
