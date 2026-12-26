"""Offline synthetic unit tests for DifferentiableGaugeSimulator."""

from __future__ import annotations

import unittest

import torch

from iidx_dp.gauge_sim import (
    SIM_GAUGE_NAMES,
    DifferentiableGaugeSimulator,
    GaugeMetaBatch,
    MonotonePiecewiseLinear,
    hc_low_life_step,
)


def _make_meta(
    n_judged: list[float],
    duration_s: list[float] | None = None,
    hcn_lane_s: list[float] | None = None,
    is_rest: list[bool] | None = None,
    valid: list[bool] | None = None,
    dtype: torch.dtype = torch.float32,
) -> GaugeMetaBatch:
    t = len(n_judged)
    dur = duration_s if duration_s is not None else [1.5] * t
    hcn = hcn_lane_s if hcn_lane_s is not None else [0.0] * t
    rest = is_rest if is_rest is not None else [n == 0 and h == 0 for n, h in zip(n_judged, hcn)]
    val = valid if valid is not None else [True] * t
    nj_t = torch.tensor([n_judged], dtype=dtype)
    val_t = torch.tensor([val], dtype=torch.bool)
    rest_t = torch.tensor([rest], dtype=torch.bool)
    total = (nj_t * (val_t & (~rest_t))).sum(dim=1).clamp(min=1.0)
    return GaugeMetaBatch(
        n_judged=nj_t,
        duration_s=torch.tensor([dur], dtype=dtype),
        hcn_lane_s=torch.tensor([hcn], dtype=dtype),
        is_rest=rest_t,
        valid=val_t,
        chart_total_judged=total,
    )


class TestGaugeSimulator(unittest.TestCase):
    def test_hc_low_life_step_monotonicity_and_zero_spurious_gain(self) -> None:
        rho = torch.tensor(0.5, dtype=torch.float64)
        # Zero and small positive deltas below 30% must produce ZERO artificial gain.
        g_low = torch.tensor([15.0], dtype=torch.float64)
        for delta_val in (0.0, 0.05, 5.0):
            d_pos = torch.tensor([delta_val], dtype=torch.float64)
            next_pos = hc_low_life_step(g_low, d_pos, rho)
            self.assertAlmostEqual(float(next_pos.item()), 15.0 + delta_val, places=10)

        # Large negative delta well below 30% should scale by ~rho_low = 0.5
        # (within the tiny O(log(2)/(2*beta)) smoothing offset).
        d_neg = torch.tensor([-20.0], dtype=torch.float64)
        next_neg = hc_low_life_step(g_low, d_neg, rho)
        self.assertAlmostEqual(float(next_neg.item()), 5.0, delta=0.1)

        # Exact derivative bounds across a dense grid of (G, delta).
        g_grid = torch.linspace(-10.0, 100.0, 25, dtype=torch.float64)
        d_grid = torch.linspace(-80.0, 20.0, 25, dtype=torch.float64)
        gg, dd = torch.meshgrid(g_grid, d_grid, indexing="ij")
        gg = gg.reshape(-1).requires_grad_(True)
        dd = dd.reshape(-1).requires_grad_(True)
        out = hc_low_life_step(gg, dd, rho)
        dg, ddelta = torch.autograd.grad(out.sum(), (gg, dd))
        self.assertTrue(bool((dg >= 0.49).all() and (dg <= 1.01).all()))
        self.assertTrue(bool((ddelta >= 0.49).all() and (ddelta <= 1.01).all()))

    def test_margin_strict_monotonicity_all_gauges(self) -> None:
        sim = DifferentiableGaugeSimulator(use_stamina=True).double()
        # Include a huge burst so HC crosses 30% sharply in one step.
        d_t = torch.tensor([[6.0, 12.0, 14.0, 7.0, 8.0, 11.0]], dtype=torch.float64)
        meta = _make_meta(
            [40.0, 60.0, 80.0, 30.0, 40.0, 50.0],
            hcn_lane_s=[0.0, 1.5, 2.0, 0.0, 0.0, 0.5],
            dtype=torch.float64,
        )
        d_eff, _ = sim._compute_fatigue(d_t, meta)
        skills = torch.linspace(-5.0, 25.0, 31, dtype=torch.float64)
        out = sim(d_t, meta)
        for g in SIM_GAUGE_NAMES:
            # Global non-decreasing over wide range.
            margins = [
                float(sim.simulate_gauge(g, torch.tensor([s], dtype=torch.float64), d_eff, meta)[0].item())
                for s in skills
            ]
            diffs = [b - a for a, b in zip(margins[:-1], margins[1:])]
            self.assertTrue(all(diff >= 0.0 for diff in diffs), f"Decreasing {g}: min diff={min(diffs)}")
            # Strictly increasing across the root transition s*_g +- 0.4.
            s0 = float(out.s_star[g].item())
            local_s = torch.linspace(s0 - 0.4, s0 + 0.4, 9, dtype=torch.float64)
            local_m = [
                float(sim.simulate_gauge(g, torch.tensor([s], dtype=torch.float64), d_eff, meta)[0].item())
                for s in local_s
            ]
            self.assertTrue(
                all(b > a for a, b in zip(local_m[:-1], local_m[1:])),
                f"Non-strict root transition on {g}: {local_m}",
            )

    def test_bisection_root_accuracy_and_ift_gradcheck(self) -> None:
        torch.manual_seed(0)
        sim = DifferentiableGaugeSimulator(use_stamina=True, bisect_steps=45).double()
        d_init = torch.tensor([[7.0, 10.5, 11.5, 6.0, 9.5, 11.0]], dtype=torch.float64)
        meta = _make_meta(
            [35.0, 45.0, 55.0, 30.0, 40.0, 50.0],
            hcn_lane_s=[0.0, 1.2, 0.0, 0.0, 0.8, 0.0],
            dtype=torch.float64,
        )

        # Verify root accuracy |m_g(s*_g)| < 1e-4.
        with torch.no_grad():
            out = sim(d_init, meta)
            for g in SIM_GAUGE_NAMES:
                m_at_root, _ = sim.simulate_gauge(g, out.s_star[g], out.d_eff, meta)
                self.assertLess(abs(float(m_at_root.item())), 1e-4, f"Root error on {g}")

        # Finite-difference gradient check w.r.t. d_t and key simulator parameters.
        eps = 1e-5
        for g in SIM_GAUGE_NAMES:
            d_var = d_init.clone().detach().requires_grad_(True)
            sim.zero_grad()
            out_g = sim(d_var, meta)
            out_g.s_star[g].sum().backward()
            grad_d_auto = d_var.grad.detach().clone()
            grad_alpha_auto = float(sim.raw_alpha.grad.item())
            grad_gamma_auto = float(sim.raw_gamma_f.grad.item())

            # Central finite differences on d_t.
            with torch.no_grad():
                for idx in range(d_init.shape[1]):
                    dp = d_init.clone()
                    dm = d_init.clone()
                    dp[0, idx] += eps
                    dm[0, idx] -= eps
                    fd = float((sim(dp, meta).s_star[g] - sim(dm, meta).s_star[g]).item()) / (2.0 * eps)
                    auto = float(grad_d_auto[0, idx].item())
                    self.assertAlmostEqual(auto, fd, delta=max(2e-4, 2e-3 * abs(fd)), msg=f"{g} d[{idx}]")

                # Central finite difference on raw_alpha and raw_gamma_f.
                for pname, auto_val in (("raw_alpha", grad_alpha_auto), ("raw_gamma_f", grad_gamma_auto)):
                    param = getattr(sim, pname)
                    orig = param.data.clone()
                    param.data = orig + eps
                    vp = float(sim(d_init, meta).s_star[g].item())
                    param.data = orig - eps
                    vm = float(sim(d_init, meta).s_star[g].item())
                    param.data = orig
                    fd = (vp - vm) / (2.0 * eps)
                    self.assertAlmostEqual(auto_val, fd, delta=max(2e-4, 2e-3 * abs(fd)), msg=f"{g} {pname}")

    def test_padding_invariance(self) -> None:
        sim = DifferentiableGaugeSimulator(use_stamina=True)
        d_short = torch.tensor([[6.0, 9.0, 11.0, 8.0]], requires_grad=True)
        m_short = _make_meta([30.0, 40.0, 50.0, 35.0], hcn_lane_s=[0.0, 0.5, 0.0, 0.0])
        out_short = sim(d_short, m_short)
        loss_short = sum(out_short.pred.values()).sum()
        grad_short = torch.autograd.grad(loss_short, d_short)[0]

        d_pad = torch.tensor([[6.0, 9.0, 11.0, 8.0, 25.0, -5.0]], requires_grad=True)
        m_pad = _make_meta(
            [30.0, 40.0, 50.0, 35.0, 99.0, 99.0],
            hcn_lane_s=[0.0, 0.5, 0.0, 0.0, 10.0, 10.0],
            valid=[True, True, True, True, False, False],
        )
        out_pad = sim(d_pad, m_pad)
        loss_pad = sum(out_pad.pred.values()).sum()
        grad_pad = torch.autograd.grad(loss_pad, d_pad)[0]

        for g in ("ec", "hc", "exh", "zasa"):
            self.assertAlmostEqual(float(out_short.pred[g].item()), float(out_pad.pred[g].item()), places=5)
        self.assertLess(float((grad_short - grad_pad[:, :4]).abs().max().item()), 1e-5)
        self.assertAlmostEqual(float(grad_pad[:, 4:].abs().max().item()), 0.0, places=6)

    def test_gauge_physics_invariants(self) -> None:
        sim = DifferentiableGaugeSimulator(use_stamina=False)

        # 1. Early peak vs late peak: late peak hurts EC/NC far more than HC/EXH.
        n_base = [40.0] * 12
        d_early = torch.tensor([[12.0, 12.0] + [6.0] * 10])
        d_late = torch.tensor([[6.0] * 10 + [12.0, 12.0]])
        m = _make_meta(n_base)
        o_early = sim(d_early, m)
        o_late = sim(d_late, m)
        ec_shift = float((o_late.s_star["ec"] - o_early.s_star["ec"]).item())
        nc_shift = float((o_late.s_star["nc"] - o_early.s_star["nc"]).item())
        hc_shift = float((o_late.s_star["hc"] - o_early.s_star["hc"]).item())
        self.assertGreater(ec_shift, 1.0)
        self.assertGreater(nc_shift, 1.0)
        self.assertGreater(ec_shift, abs(hc_shift) + 0.5)

        # 2. Adding HCN exposure raises HC/EXH more than EC.
        d_flat = torch.tensor([[9.0] * 10])
        m_no_hcn = _make_meta([40.0] * 10, hcn_lane_s=[0.0] * 10)
        m_hcn = _make_meta([40.0] * 10, hcn_lane_s=[0.0, 0.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        o0 = sim(d_flat, m_no_hcn)
        o1 = sim(d_flat, m_hcn)
        dhc_hcn = float((o1.s_star["hc"] - o0.s_star["hc"]).item())
        dexh_hcn = float((o1.s_star["exh"] - o0.s_star["exh"]).item())
        dec_hcn = float((o1.s_star["ec"] - o0.s_star["ec"]).item())
        self.assertGreater(dhc_hcn, dec_hcn)
        self.assertGreater(dexh_hcn, dec_hcn)

        # 3. Recovery between two bursts lowers HC difficulty compared to back-to-back bursts.
        d_b2b = torch.tensor([[6.0, 6.0, 12.5, 12.5, 6.0, 6.0, 6.0, 6.0]])
        d_sep = torch.tensor([[6.0, 6.0, 12.5, 6.0, 6.0, 6.0, 12.5, 6.0]])
        m_8 = _make_meta([45.0] * 8)
        self.assertLess(
            float(sim(d_sep, m_8).s_star["hc"].item()),
            float(sim(d_b2b, m_8).s_star["hc"].item()),
        )

        # 4. EXH > HC > EC ordering and sharper spike widens EXH - HC.
        self.assertGreater(float(o0.s_star["exh"].item()), float(o0.s_star["hc"].item()))
        self.assertGreater(float(o0.s_star["hc"].item()), float(o0.s_star["ec"].item()))
        d_spike = torch.tensor([[7.0, 7.0, 7.0, 14.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0]])
        o_spike = sim(d_spike, m_no_hcn)
        self.assertGreater(
            float((o_spike.s_star["exh"] - o_spike.s_star["hc"]).item()),
            float((o0.s_star["exh"] - o0.s_star["hc"]).item()),
        )

    def test_stamina_accumulation_and_rest_decay(self) -> None:
        sim = DifferentiableGaugeSimulator(use_stamina=True)
        with torch.no_grad():
            sim.raw_gamma_f.fill_(0.0)  # gamma_F = softplus(0) ~ 0.693
        d_t = torch.tensor([[10.0, 10.0, 10.0, 0.0, 10.0]])
        meta = _make_meta(
            [40.0, 40.0, 40.0, 0.0, 40.0],
            duration_s=[1.5, 1.5, 1.5, 15.0, 1.5],
            is_rest=[False, False, False, True, False],
        )
        out = sim(d_t, meta)
        f = out.fatigue[0]
        self.assertGreater(float(f[2].item()), float(f[0].item()))
        self.assertLess(float(f[3].item()), float(f[2].item()))
        self.assertGreater(float(out.d_eff[0, 2].item()), float(d_t[0, 2].item()))

    def test_hc_identity_anchor_and_zasa_monotonicity(self) -> None:
        sim = DifferentiableGaugeSimulator(use_stamina=True)
        d_t = torch.tensor([[8.0, 9.0, 10.0, 8.5]])
        meta = _make_meta([35.0, 40.0, 45.0, 35.0])
        out = sim(d_t, meta, return_trajectories=True)
        self.assertEqual(float(out.pred["hc"].item()), float(out.s_star["hc"].item()))
        self.assertIsNotNone(out.trajectories)
        self.assertEqual(tuple(out.trajectories["hc"].shape), (1, 4))

        cal = MonotonePiecewiseLinear()
        xs = torch.linspace(-5.0, 20.0, 50)
        ys = cal(xs)
        self.assertTrue(bool((ys[1:] > ys[:-1]).all()))

    def test_unbracketed_one_note_chart_is_bounded_and_finite(self) -> None:
        sim = DifferentiableGaugeSimulator(use_stamina=False)
        d_t = torch.tensor([[8.0]], requires_grad=True)
        meta = _make_meta([1.0], duration_s=[1.0])
        out = sim(d_t, meta)
        for g in ("ec", "nc", "hc", "exh"):
            val = float(out.s_star[g].item())
            self.assertTrue(sim.s_lo <= val <= sim.s_hi, f"{g} unbounded: {val}")
        # Backward must remain finite (zero gradient on unbracketed root).
        loss = sum(out.pred.values()).sum()
        if loss.requires_grad:
            loss.backward()
            self.assertTrue(d_t.grad is None or bool(torch.isfinite(d_t.grad).all()))


if __name__ == "__main__":
    unittest.main()
