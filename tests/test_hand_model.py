"""CPU checks for the single-hand encoder and its two objectives."""

import math
import unittest

import numpy as np
import torch

from iidx_dp.corpus import ChartEvents
from iidx_dp.hand_masking import extract_hand, mask_hand
from iidx_dp.hand_model import HandModel, collate_inputs
from iidx_dp.hand_objectives import hand_loss, placement_loss, timing_loss


def example(times, task, hidden, dense=False):
    ms = np.asarray(times, dtype=np.float64)
    if dense:
        ms = np.union1d(ms, np.arange(300))
    lanes = np.zeros((len(ms), 16), dtype=np.uint8)
    lanes[np.isin(ms, times), 1] = 1
    if dense:
        lanes[:, 8] = 1
    chart = ChartEvents(
        "syn", lanes, ms, ms / 500, np.array([0.]), np.array([120.]),
        np.zeros(16, dtype=np.uint8),
    )
    crop = extract_hand(chart, 0, 0, 1000)
    return mask_hand(crop, task, np.asarray(hidden, dtype=bool))


class TestHandModel(unittest.TestCase):
    def test_balanced_input_projection_norms(self):
        torch.manual_seed(0)
        model = HandModel(timing=True)
        scr_norm = float(model.scratch.weight.detach().norm(dim=0).mean())
        key_norm = float(model.keys.weight.detach().norm(dim=0).mean())
        hold_norm = float(model.holds.weight.detach().norm(dim=0).mean())
        ratio = scr_norm / key_norm
        self.assertGreater(ratio, 0.5)
        self.assertLess(ratio, 2.0)
        self.assertAlmostEqual(hold_norm, key_norm, delta=0.25)

    def test_padding_and_opposite_hand(self):
        for layers in (0, 2):
            with self.subTest(transformer_layers=layers):
                torch.manual_seed(layers)
                model = HandModel(timing=True, transformer_layers=layers, dropout=0.1).eval()
                short = example([0, 300], "placement", [0, 0])
                dense = example([0, 300], "placement", [0, 0], dense=True)
                long = example(range(10), "placement", [0] * 10)
                alone = model(collate_inputs([short.inputs]))
                batch = model(collate_inputs([short.inputs, dense.inputs, long.inputs]))
                for name in ("local", "context", "tap_logits", "gap_logits"):
                    expected = getattr(alone, name)[0]
                    actual = getattr(batch, name)
                    for row in (0, 1):
                        torch.testing.assert_close(actual[row, :len(expected)], expected)
                if layers >= 2:
                    for row in (0, 1):
                        torch.testing.assert_close(batch.mid[row, :len(alone.mid[0])], alone.mid[0])
                    self.assertEqual(batch.mid[0, 2:].count_nonzero(), 0)
                else:
                    self.assertIsNone(batch.mid)
                self.assertEqual(batch.context[0, 2:].count_nonzero(), 0)

    def test_h3_masked_target_invariance_and_visible_duration_sensitivity(self):
        torch.manual_seed(7)
        model = HandModel(timing=True, transformer_layers=2).eval()
        # Moving hidden interior timestamps must not change any H3 model output.
        a = example([0, 100, 150, 250, 300, 500, 600], "timing", [0, 0, 1, 1, 1, 0, 0])
        b = example([0, 100, 120, 420, 480, 500, 600], "timing", [0, 0, 1, 1, 1, 0, 0])
        out_a = model(collate_inputs([a.inputs]))
        out_b = model(collate_inputs([b.inputs]))
        for name in ("local", "mid", "context", "tap_logits", "gap_logits"):
            torch.testing.assert_close(getattr(out_a, name), getattr(out_b, name), atol=0, rtol=0)
        # Changing the visible right anchor duration MUST change H3 outputs.
        c = example([0, 100, 150, 250, 300, 800, 900], "timing", [0, 0, 1, 1, 1, 0, 0])
        out_c = model(collate_inputs([c.inputs]))
        self.assertGreater((out_a.gap_logits - out_c.gap_logits).abs().max().item(), 1e-4)

    def test_conditional_ce_and_empty_lanes(self):
        logits = torch.zeros(3, 8, requires_grad=True)
        labels = torch.zeros_like(logits)
        labels[0, :2] = 1
        eligible = torch.zeros_like(logits, dtype=torch.bool)
        eligible[0, :3] = True
        eligible[1] = True
        loss = placement_loss(logits, labels, eligible)
        self.assertAlmostEqual(loss.item(), math.log(2) + 0.5 * math.log(3), places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[~eligible].count_nonzero(), 0)
        self.assertTrue((logits.grad[1] > 0).all())

    def test_gap_softmax_per_span(self):
        ex = example([0, 10, 40, 50, 60, 80], "timing", [0, 1, 0, 1, 1, 0])
        logits = torch.tensor([[1., 3., 1., 1., 2.]]).log()
        self.assertAlmostEqual(timing_loss(logits, [ex]).item(), 0, places=6)
        self.assertGreater(timing_loss(torch.zeros_like(logits), [ex]).item(), 0)

    def test_timing_weight_scales_timing_only_loss(self):
        model = HandModel(timing=True).eval()
        ex = example([0, 100, 400], "timing", [0, 1, 0])
        out = model(collate_inputs([ex.inputs]))
        l1 = hand_loss(out, [ex], timing_weight=1.0).item()
        l10 = hand_loss(out, [ex], timing_weight=10.0).item()
        self.assertAlmostEqual(l10, 10.0 * l1, places=5)
        with self.assertRaises(ValueError):
            hand_loss(out, [ex], timing_weight=0.0)

    def test_optimizer_step(self):
        placement = example([0, 100, 300], "placement", [1, 0, 0])
        timing = example([0, 100, 300], "timing", [0, 1, 0])
        empty = example([], "placement", [])
        for use_time, layers in ((False, 0), (True, 0), (True, 2)):
            model = HandModel(timing=use_time, transformer_layers=layers, dropout=0.1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
            examples = [placement, empty]
            if use_time:
                examples.append(timing)
            output = model(collate_inputs([e.inputs for e in examples]))
            self.assertEqual(output.gap_logits is not None, use_time)
            loss = hand_loss(output, examples)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for param in model.parameters():
                self.assertTrue(torch.isfinite(param.grad).all())
            optimizer.step()
            out = model(collate_inputs([empty.inputs]))
            self.assertEqual(hand_loss(out, [empty]).item(), 0)
