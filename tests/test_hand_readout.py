"""Offline unit tests for factorized single-hand readout and explicit hold axis."""

import tempfile
import unittest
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
from iidx_dp.hand_model import HandModel
from iidx_dp.hand_readout import (
    HOLD_AXIS_DIM,
    HandReadoutCalibrator,
    extract_hand_sequences,
    factorized_hand_similarity,
    fit_hand_readout_from_corpus,
    hold_axis_features,
    symmetric_maxsim,
)
from tests.test_pretrain import _write_synthetic_corpus


def _make_inputs(lanes: np.ndarray, times: list[float]) -> HandInputs:
    ms = np.asarray(times, dtype=np.float64)
    ev = ChartEvents(
        "syn", lanes, ms, ms / 400.0,
        np.array([0.0], dtype=np.float64), np.array([150.0], dtype=np.float64),
        np.zeros(RAW_DP_LANES, dtype=np.uint8),
    )
    crop = extract_hand(ev, 0, 0.0, float(ms[-1]) + 100.0)
    return mask_hand(crop, "placement", np.zeros(len(crop.taps), dtype=bool)).inputs


class TestHandReadout(unittest.TestCase):
    def test_cn_and_hcn_produce_identical_hold_axis_while_bss_and_mss_differ(self):
        times = [0.0, 200.0, 400.0, 600.0, 800.0]

        def key_hold(kind: int) -> HandInputs:
            lanes = np.zeros((5, RAW_DP_LANES), dtype=np.uint8)
            shift = kind << HOLD_KIND_SHIFT
            lanes[0, 1] = np.uint8(int(HOLD_START) | shift)
            lanes[1:4, 1] = np.uint8(int(HOLD_ACTIVE) | shift)
            lanes[4, 1] = np.uint8(int(HOLD_END) | shift)
            lanes[1, 5] = TAP
            lanes[3, 7] = TAP
            return _make_inputs(lanes, times)

        f_cn = hold_axis_features(key_hold(0))
        f_hcn = hold_axis_features(key_hold(1))
        self.assertEqual(f_cn.shape, (HOLD_AXIS_DIM,))
        np.testing.assert_array_equal(f_cn, f_hcn)
        self.assertGreater(f_cn[0], 0.0)  # key_hold_row_ratio
        self.assertGreater(f_cn[1], 0.0)  # key_hold_with_tap_ratio
        self.assertAlmostEqual(float(f_cn[4]), 1.0, places=5)  # full 800ms span held

        # BSS (single hold) vs MSS (chained junction end+start at row 2) on scratch lane 0.
        l_bss = np.zeros((5, RAW_DP_LANES), dtype=np.uint8)
        l_bss[0, 0] = np.uint8(int(HOLD_START) | (2 << HOLD_KIND_SHIFT))
        l_bss[1:4, 0] = np.uint8(int(HOLD_ACTIVE) | (2 << HOLD_KIND_SHIFT))
        l_bss[4, 0] = np.uint8(int(HOLD_END) | (2 << HOLD_KIND_SHIFT))
        l_bss[2, 3] = TAP

        l_mss = l_bss.copy()
        l_mss[0, 0] = np.uint8(int(HOLD_START) | (3 << HOLD_KIND_SHIFT))
        l_mss[2, 0] = np.uint8(int(HOLD_END | HOLD_START) | (3 << HOLD_KIND_SHIFT))
        l_mss[4, 0] = np.uint8(int(HOLD_END) | (3 << HOLD_KIND_SHIFT))

        f_bss = hold_axis_features(_make_inputs(l_bss, times))
        f_mss = hold_axis_features(_make_inputs(l_mss, times))
        self.assertEqual(float(f_bss[6]), 0.0)  # scratch_hold_junction_rate == 0 for BSS
        self.assertGreater(float(f_mss[6]), 0.0)  # > 0 for MSS junction

    def test_tap_only_pairs_keep_constant_hold_cosine_and_roundtrip_npz(self):
        times = [i * 100.0 for i in range(8)]
        l_tap1 = np.zeros((8, RAW_DP_LANES), dtype=np.uint8)
        l_tap2 = np.zeros((8, RAW_DP_LANES), dtype=np.uint8)
        l_hold = np.zeros((8, RAW_DP_LANES), dtype=np.uint8)
        for i in range(8):
            l_tap1[i, 1 + (i % 3)] = TAP
            l_tap2[i, 4 + (i % 3)] = TAP
            l_hold[i, 5 if i % 2 == 0 else 7] = TAP
        l_hold[0, 1] = HOLD_START
        l_hold[1:7, 1] = HOLD_ACTIVE
        l_hold[7, 1] = HOLD_END

        rows = [_make_inputs(l_tap1, times), _make_inputs(l_tap2, times), _make_inputs(l_hold, times)]
        torch.manual_seed(0)
        model = HandModel(timing=True, transformer_layers=2).eval()
        seqs = extract_hand_sequences(model, rows, layer="mid")
        for mode in ("ms_rate_resid", "mean_std_delta"):
            with self.subTest(mode=mode):
                cal = HandReadoutCalibrator.fit(seqs, rows, layer="mid", mode=mode)
                axes = cal.transform(seqs, rows)
                hold_sim = axes["hold"] @ axes["hold"].T
                # Both tap-only rows map to the identical hold vector -> cosine +1.0.
                self.assertAlmostEqual(float(hold_sim[0, 1]), 1.0, places=5)
                self.assertLess(float(hold_sim[0, 2]), 0.0)
                comb = factorized_hand_similarity(axes, axes, hold_weight=0.25)
                self.assertEqual(comb.shape, (3, 3))
                self.assertTrue(np.isfinite(comb).all())

                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "hand_readout.npz"
                    cal.save(path)
                    loaded = HandReadoutCalibrator.load(path)
                axes2 = loaded.transform(seqs, rows)
                np.testing.assert_allclose(axes["pattern"], axes2["pattern"], atol=1e-6)
                np.testing.assert_allclose(axes["hold"], axes2["hold"], atol=1e-6)

    def test_fit_from_corpus_train_only_and_maxsim(self):
        torch.manual_seed(1)
        model = HandModel(timing=True, transformer_layers=2).eval()
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Corpus.open(_write_synthetic_corpus(Path(tmp)), allow_test=False)
            cal = fit_hand_readout_from_corpus(model, corpus, n_crops=8)
        self.assertEqual(cal.layer, "mid")
        self.assertEqual(cal.hold_mean.shape, (HOLD_AXIS_DIM,))
        seq = np.arange(12, dtype=np.float64).reshape(4, 3) + 1.0
        self.assertAlmostEqual(symmetric_maxsim(seq, seq, window=3), 1.0, places=6)
        # Shared effective window handles sequences shorter than `window` cleanly.
        const2 = np.ones((2, 3), dtype=np.float64)
        const3 = np.ones((3, 3), dtype=np.float64)
        self.assertAlmostEqual(symmetric_maxsim(const2, const3, window=3), 1.0, places=6)
        with self.assertRaisesRegex(ValueError, "token_mean"):
            symmetric_maxsim(const2, const3, token_mean=np.zeros(9), window=3)
        # Short (<250ms) fully held passage must still report time fraction 1.0.
        lanes = np.zeros((2, RAW_DP_LANES), dtype=np.uint8)
        lanes[0, 1] = HOLD_START
        lanes[1, 1] = HOLD_END
        short_f = hold_axis_features(_make_inputs(lanes, [0.0, 100.0]))
        self.assertAlmostEqual(float(short_f[4]), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
