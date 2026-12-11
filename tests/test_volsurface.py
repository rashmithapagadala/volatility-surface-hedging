import unittest

import numpy as np

from src.volsurface import (
    SVIParams,
    TRUE_SURFACE,
    bs_price_greeks,
    butterfly_g,
    calibrate_slice,
    simulate_delta_hedge,
    svi_implied_vol,
)


class TestBlackScholes(unittest.TestCase):
    def test_put_call_parity(self):
        S, K, T, r, sigma, q = 105.0, 100.0, 0.75, 0.03, 0.22, 0.01
        call = bs_price_greeks(S, K, T, r, sigma, q, "call")["price"]
        put = bs_price_greeks(S, K, T, r, sigma, q, "put")["price"]
        parity = S * np.exp(-q * T) - K * np.exp(-r * T)
        self.assertAlmostEqual(float(call - put), float(parity), places=10)

    def test_greeks_match_finite_differences(self):
        S, K, T, r, sigma = 100.0, 95.0, 0.5, 0.03, 0.20
        g = bs_price_greeks(S, K, T, r, sigma)
        h = 1e-4
        price = lambda s, sig=sigma: float(bs_price_greeks(s, K, T, r, sig)["price"])
        fd_delta = (price(S + h) - price(S - h)) / (2 * h)
        fd_gamma = (price(S + h) - 2 * price(S) + price(S - h)) / h**2
        fd_vega = (price(S, sigma + h) - price(S, sigma - h)) / (2 * h)
        self.assertAlmostEqual(float(g["delta"]), fd_delta, places=5)
        self.assertAlmostEqual(float(g["gamma"]), fd_gamma, places=5)
        self.assertAlmostEqual(float(g["vega"]), fd_vega, places=4)


class TestSVI(unittest.TestCase):
    def test_noiseless_slice_is_recovered(self):
        T = 1.0
        k = np.arange(-0.6, 0.6001, 0.05)
        vols = svi_implied_vol(k, T, TRUE_SURFACE[T])
        fitted = calibrate_slice(k, T, vols)
        fit_vols = svi_implied_vol(k, T, fitted)
        self.assertLess(float(np.max(np.abs(fit_vols - vols))), 1e-6)

    def test_butterfly_check_flags_bad_slice(self):
        bad = SVIParams(a=0.001, b=0.60, rho=-0.90, m=0.0, sigma=0.05)
        g = butterfly_g(np.linspace(-1.0, 1.0, 401), bad)
        self.assertLess(float(g.min()), 0.0)

    def test_true_surface_passes_butterfly_check(self):
        k = np.linspace(-1.0, 1.0, 401)
        for params in TRUE_SURFACE.values():
            self.assertGreaterEqual(float(butterfly_g(k, params).min()), 0.0)


class TestHedging(unittest.TestCase):
    def test_attribution_identity_and_matched_mean(self):
        out = simulate_delta_hedge(0.20, scenario="gbm_matched", n_paths=4_000, seed=3)
        self.assertLess(out["attribution_identity_max_abs_error"], 1e-8)
        # Matched-vol discrete hedging should lose roughly transaction costs:
        # mean P&L near zero relative to its standard deviation.
        self.assertLess(abs(out["pnl_mean"]), 0.25 * out["pnl_sd"])


if __name__ == "__main__":
    unittest.main()
