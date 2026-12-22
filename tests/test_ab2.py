"""Unit tests for regime-restarted variable-step AB2 sampler math (runs with stdlib; optional torch check)."""

import importlib.util
import pathlib
import sys
import types
import unittest

_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_pkg_modules():
    pkg_name = "moss_accel_ab2_pkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(_ROOT)]
        sys.modules[pkg_name] = pkg
    for mod in ("plan", "ab2"):
        full = f"{pkg_name}.{mod}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(full, _ROOT / f"{mod}.py")
            m = importlib.util.module_from_spec(spec)
            sys.modules[full] = m
            spec.loader.exec_module(m)
    return sys.modules[f"{pkg_name}.plan"], sys.modules[f"{pkg_name}.ab2"]


plan, ab2 = _load_pkg_modules()


class RestartedAB2MathTest(unittest.TestCase):
    def test_uncapped_ab2_is_exact_on_quadratic_trajectory(self):
        # x(s) = 1.5*s^2 - 0.8*s + 0.3 => dx/ds = 3.0*s - 0.8 (linear in sigma -> exact for variable-step AB2)
        sigmas = [1.0, 0.92, 0.80, 0.61, 0.35, 0.0]
        x_exact = lambda s: 1.5 * s * s - 0.8 * s + 0.3
        v_exact = lambda s: 3.0 * s - 0.8

        # Seed step 0 at exact x(sigmas[1]) with exact v(sigmas[0]) so AB2 starts on-trajectory.
        x = x_exact(sigmas[1])
        v_prev = v_exact(sigmas[0])
        h_prev = sigmas[1] - sigmas[0]
        for i in range(1, len(sigmas) - 1):
            v_cur = v_exact(sigmas[i])
            x, h_cur = ab2.step_restarted_ab2(
                x, v_cur, sigmas[i], sigmas[i + 1], v_prev, h_prev, restart=False, ratio_cap=10.0
            )
            self.assertAlmostEqual(x, x_exact(sigmas[i + 1]), places=12)
            v_prev, h_prev = v_cur, h_cur

    def test_restart_discards_previous_velocity_at_cutoff(self):
        x0 = 2.0
        v_cur = 1.0
        v_guided_poison = 1000.0
        x_restarted, h = ab2.step_restarted_ab2(
            x0, v_cur, 0.701, 0.630, v_guided_poison, -0.065, restart=True, ratio_cap=0.50
        )
        self.assertAlmostEqual(h, -0.071, places=12)
        self.assertAlmostEqual(x_restarted, x0 + (-0.071) * v_cur, places=12)

    def test_ratio_cap_zero_matches_euler_and_cap_clamps_large_step_growth(self):
        x_eu, _ = ab2.step_restarted_ab2(1.0, 2.0, 0.5, 0.1, 0.0, -0.1, restart=False, ratio_cap=0.0)
        self.assertAlmostEqual(x_eu, 1.0 + (-0.4) * 2.0, places=12)
        # h_cur=-0.4, h_prev=-0.1 => raw ratio = 2.0, clamped to 0.50 -> step_v = 2.0 + 0.50*(2.0 - 0.0) = 3.0
        x_cap, _ = ab2.step_restarted_ab2(1.0, 2.0, 0.5, 0.1, 0.0, -0.1, restart=False, ratio_cap=0.50)
        self.assertAlmostEqual(x_cap, 1.0 + (-0.4) * 3.0, places=12)

    def test_sample_restarted_ab2_torch_cutoff_and_nfe_count(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        sigmas = torch.tensor(plan.pinned_tcfg_sigmas(15, 9, 0.701, 5.0), dtype=torch.float32)
        calls = []

        # Piecewise constant velocity with a huge jump at sigma <= 0.701:
        # guided (sigma > 0.701): v = 10.0; unguided (sigma <= 0.701): v = 1.0
        def fake_model(x, sigma, **_kw):
            s = float(sigma.flatten()[0])
            calls.append(s)
            v = 10.0 if s > 0.7011 else 1.0
            return x - sigma.view(-1, 1) * v

        x0 = torch.zeros((1, 4), dtype=torch.float32)
        out_restart = ab2.sample_restarted_ab2(
            fake_model, x0.clone(), sigmas, cfg_cutoff_sigma=0.701, ratio_cap=0.50
        )
        self.assertEqual(len(calls), 15)
        # Exact integral of piecewise constant v: 10.0 * (0.701 - 1.0) + 1.0 * (0.0 - 0.701) = -3.691
        expected = 10.0 * (0.701 - 1.0) + 1.0 * (0.0 - 0.701)
        self.assertAlmostEqual(float(out_restart[0, 0]), expected, places=4)

        # Without restart (cfg_cutoff_sigma=0.0), guided v=10 leaks across step 9 and causes huge error!
        out_norestart = ab2.sample_restarted_ab2(
            fake_model, x0.clone(), sigmas, cfg_cutoff_sigma=0.0, ratio_cap=0.50
        )
        self.assertGreater(abs(float(out_norestart[0, 0]) - expected), 0.25)

    def test_late_and_tail_caps_bound_only_their_own_steps(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        # Steps .02, .04, .08, .16 guided, then .35, .35: every uncapped ratio is 1.0 except the last, 0.5.
        sigmas = torch.tensor([1.0, 0.98, 0.94, 0.86, 0.70, 0.35, 0.0], dtype=torch.float64)
        slopes = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]

        def fake_model(x, sigma, **_kw):
            s = float(sigma.flatten()[0])
            v = slopes[min(range(6), key=lambda i: abs(float(sigmas[i]) - s))]
            return x - sigma.view(-1, 1) * v

        def run(**caps):
            x = torch.zeros((1, 1), dtype=torch.float64)
            return float(ab2.sample_restarted_ab2(fake_model, x, sigmas, cfg_cutoff_sigma=0.70, **caps))

        def by_hand(weights):
            steps = [0.02, 0.04, 0.08, 0.16, 0.35, 0.35]
            return -sum(h * (v + w * (v - p)) for h, v, p, w in zip(steps, slopes, [0.0, *slopes], weights))

        # Weights per step: none on the first and on the restart, .98 is early, .94 and .86 are late, .35 is the tail.
        self.assertAlmostEqual(run(ratio_cap=0.25), by_hand([0, 0.25, 0.25, 0.25, 0, 0.25]), places=9)
        self.assertAlmostEqual(run(ratio_cap=0.25, late_ratio_cap=1.0), by_hand([0, 0.25, 1, 1, 0, 0.25]), places=9)
        self.assertAlmostEqual(run(ratio_cap=0.25, late_ratio_cap=1.0, tail_ratio_cap=0.125),
                               by_hand([0, 0.25, 1, 1, 0, 0.125]), places=9)
        self.assertAlmostEqual(run(ratio_cap=0.25, tail_ratio_cap=0.0), by_hand([0, 0.25, 0.25, 0.25, 0, 0]), places=9)

    def test_make_tail_dense_sigmas_tensor_returns_float32_schedule(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        sigmas = ab2.make_tail_dense_sigmas_tensor(steps=10, shift=5.0, tail_power=1.4)
        self.assertEqual(sigmas.dtype, torch.float32)
        self.assertEqual(tuple(sigmas.shape), (11,))
        self.assertAlmostEqual(float(sigmas[0]), 1.0, places=6)
        self.assertAlmostEqual(float(sigmas[-2]), 0.17241379, places=6)
        self.assertEqual(float(sigmas[-1]), 0.0)

        sigmas6 = ab2.make_tail_dense_sigmas_tensor(steps=6, shift=5.0, tail_power=1.4, mode="nested_aligned")
        self.assertEqual(tuple(sigmas6.shape), (7,))
        self.assertAlmostEqual(float(sigmas6[0]), 1.0, places=6)
        self.assertAlmostEqual(float(sigmas6[-2]), 0.17241379, places=6)
        self.assertEqual(float(sigmas6[-1]), 0.0)

        sigmas4 = ab2.make_tail_dense_sigmas_tensor(steps=4, shift=5.0, tail_power=1.4, mode="nested_aligned")
        self.assertEqual(tuple(sigmas4.shape), (5,))
        self.assertAlmostEqual(float(sigmas4[-2]), 0.17241379, places=6)

        with self.assertRaises(ValueError):
            ab2.make_tail_dense_sigmas_tensor(steps=6, mode="bogus")


if __name__ == "__main__":
    unittest.main()
