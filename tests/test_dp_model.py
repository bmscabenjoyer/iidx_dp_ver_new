"""Offline checks for continuous-time two-hand fusion."""

from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from iidx_dp.dp_masking import DPInputs, mask_dp, swap_dp_inputs
from iidx_dp.dp_model import DPOutput, DPFusionModel, collate_dp_inputs, load_frozen_h3
from iidx_dp.hand_masking import HandCrop
from iidx_dp.hand_model import HandModel


def crop(*times: float) -> HandCrop:
    n = len(times)
    taps = np.zeros((n, 8), dtype=np.float32)
    taps[np.arange(n), np.arange(n) % 7 + 1] = 1
    return HandCrop(
        np.asarray(times, dtype=np.float32),
        taps,
        np.zeros((n, 8, 5), dtype=np.float32),
        duration_ms=1000.0,
    )


def unmasked(left: HandCrop, right: HandCrop) -> DPInputs:
    return mask_dp(left, right, target_side=-1, task="none").inputs


class DPFusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self) -> None:
        torch.manual_seed(42)
        encoder = HandModel(timing=True, channels=16, transformer_layers=2, dropout=0.3)
        self.model = DPFusionModel(encoder, d_model=24, heads=4).eval()
        self.left = crop(0, 80, 200, 300, 500)
        self.right = crop(100, 200, 318)
        self.right.holds[0, 7, 2] = 1
        self.right.holds[1:, 7, 0] = 1
        self.right.holds[2, 7, 4] = 1
        self.mask = np.array([False, True, False, True, False])

    @torch.no_grad()
    def predict(self, *rows: DPInputs) -> DPOutput:
        return self.model(collate_dp_inputs(list(rows)))

    def test_swap_equivariance(self) -> None:
        dp = mask_dp(
            self.left, self.right, target_side=0, task="timing", mask=self.mask
        ).inputs
        original = self.predict(dp)
        swapped = self.predict(swap_dp_inputs(dp))
        for field in fields(original):
            name = field.name
            other = name[:-2] + ("2p" if name.endswith("1p") else "1p")
            torch.testing.assert_close(
                getattr(swapped, name), getattr(original, other), atol=1e-5, rtol=0
            )

    def test_hidden_targets_cannot_change_outputs(self) -> None:
        changed_taps = crop(*self.left.times_ms)
        changed_taps.taps[self.mask] = np.eye(8, dtype=np.float32)[[0, 6]]
        # Move hidden taps across the opposite hold's start and release.
        changed_times = crop(0, 140, 200, 400, 500)
        for task, changed in (("placement", changed_taps), ("timing", changed_times)):
            with self.subTest(task=task):
                before, after = [
                    self.predict(mask_dp(
                        hand, self.right, target_side=0, task=task, mask=self.mask
                    ).inputs)
                    for hand in (self.left, changed)
                ]
                for field in fields(before):
                    self.assertTrue(torch.equal(
                        getattr(before, field.name), getattr(after, field.name)
                    ), field.name)

        # Moving a hidden hold start on target_side must not leak through opposite-hand occupancy.
        h_a, h_b = crop(100, 150, 500), crop(100, 350, 500)
        for h in (h_a, h_b):
            h.taps[1:] = 0
            h.holds[1, 3, 2] = 1
            h.holds[2, 3, 0] = 1
            h.holds[2, 3, 4] = 1
        opp = crop(100, 250, 500)
        mask3 = np.array([False, True, False])
        out_a = self.predict(mask_dp(h_a, opp, target_side=0, task="timing", mask=mask3).inputs)
        out_b = self.predict(mask_dp(h_b, opp, target_side=0, task="timing", mask=mask3).inputs)
        for field in fields(out_a):
            self.assertTrue(torch.equal(getattr(out_a, field.name), getattr(out_b, field.name)), field.name)

    def test_opposite_notes_and_silent_holds_affect_target(self) -> None:
        changed = crop(100, 200, 318)
        changed.holds[:] = self.right.holds
        changed.taps[1, 5] = 1
        sustained = crop()
        sustained.active_hold_at_start[4, 1] = 1
        for other, altered in ((self.right, changed), (crop(), sustained)):
            before, after = [
                self.predict(mask_dp(
                    self.left, hand, target_side=0, task="placement", mask=self.mask
                ).inputs)
                for hand in (other, altered)
            ]
            self.assertFalse(torch.allclose(before.h_1p, after.h_1p))
            self.assertFalse(torch.allclose(before.tap_logits_1p, after.tap_logits_1p))
            if not len(other.times_ms):
                for out in (before, after):
                    self.assertEqual(out.gap_logits_2p.shape, (1, 0))
                    self.assertEqual(out.h_2p.count_nonzero(), 0)

    def test_empty_crop(self) -> None:
        batch = collate_dp_inputs([unmasked(crop(), crop())])
        self.assertEqual(batch.opp_hold_1p.shape, (1, 1, 8))
        self.assertFalse(batch.opp_hold_valid_1p.any())
        self.assertFalse(batch.opp_hold_valid_2p.any())
        out = self.model(batch)
        for value in vars(out).values():
            self.assertTrue(torch.isfinite(value).all())
        for h in (out.h_1p, out.h_2p, out.mid_1p, out.mid_2p):
            self.assertEqual(h.count_nonzero(), 0)
        for gaps in (out.gap_logits_1p, out.gap_logits_2p):
            self.assertEqual(gaps.shape, (1, 0))

    def test_padding_invariance(self) -> None:
        short = unmasked(crop(60, 90), crop(50, 200))
        alone = self.predict(short)
        padded = self.predict(short, unmasked(self.left, self.right))
        for field in fields(alone):
            expected = getattr(alone, field.name)
            actual = getattr(padded, field.name)
            torch.testing.assert_close(
                actual[:1, :expected.shape[1]], expected, atol=1e-5, rtol=0
            )
            if field.name.startswith(("h_", "mid_")):
                self.assertEqual(actual[0, 2:].count_nonzero(), 0)

    def test_frozen_encoder_during_training(self) -> None:
        model = self.model.train(True)
        encoder = model.hand_encoder
        self.assertTrue(model.training)
        self.assertFalse(encoder.training)
        self.assertTrue(all(not p.requires_grad for p in encoder.parameters()))
        original = [p.clone() for p in encoder.parameters()]
        projection = model.in_hand.weight.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        out = model(collate_dp_inputs([unmasked(self.left, self.right)]))
        loss = out.tap_logits_1p.square().mean() + out.gap_logits_2p.square().mean()
        loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(model.in_hand.weight, projection))
        for param, before in zip(encoder.parameters(), original):
            self.assertIsNone(param.grad)
            self.assertTrue(torch.equal(param, before))

    def test_load_frozen_h3(self) -> None:
        hand = HandModel(timing=True, transformer_layers=2, dropout=0.1)
        config = {"variant": "H3", "transformer_layers": 2, "dropout": 0.1}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            torch.save({"config": config, "model": hand.state_dict()}, path)
            restored, actual = load_frozen_h3(path)
        self.assertEqual(config, actual)
        self.assertFalse(restored.training)
        for before, after in zip(hand.parameters(), restored.parameters()):
            self.assertFalse(after.requires_grad)
            self.assertTrue(torch.equal(before, after))
