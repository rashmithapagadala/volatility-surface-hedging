"""SVI volatility-surface calibration, no-arbitrage diagnostics, and
delta-hedging P&L attribution.

All option quotes in this draft are SYNTHETIC: they are generated from a known
SVI surface plus seeded noise so calibration quality can be measured against
ground truth. No market data and no employer data are used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import norm

# --------------------------------------------------------------------------
# SVI total-variance slice:  w(k) = a + b * [rho*(k-m) + sqrt((k-m)^2+sigma^2)]
# k = log(K/F) is log-moneyness, w = implied_vol^2 * T is total variance.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def as_array(self) -> np.ndarray:
        return np.array([self.a, self.b, self.rho, self.m, self.sigma], dtype=float)


def svi_total_variance(k: np.ndarray | float, p: SVIParams) -> np.ndarray:
    k = np.asarray(k, dtype=float)
    return p.a + p.b * (p.rho * (k - p.m) + np.sqrt((k - p.m) ** 2 + p.sigma**2))


def svi_derivatives(k: np.ndarray, p: SVIParams) -> tuple[np.ndarray, np.ndarray]:
    """First and second derivatives of total variance w.r.t. k."""
    x = np.asarray(k, dtype=float) - p.m
    root = np.sqrt(x**2 + p.sigma**2)
    w_prime = p.b * (p.rho + x / root)
    w_second = p.b * p.sigma**2 / root**3
    return w_prime, w_second


def svi_implied_vol(k: np.ndarray | float, T: float, p: SVIParams) -> np.ndarray:
    w = np.maximum(svi_total_variance(k, p), 1e-12)
    return np.sqrt(w / T)


# Known "true" surface used only to generate synthetic quotes.
TRUE_SURFACE: dict[float, SVIParams] = {
    0.25: SVIParams(a=0.004, b=0.080, rho=-0.55, m=0.00, sigma=0.12),
    0.50: SVIParams(a=0.008, b=0.100, rho=-0.50, m=0.02, sigma=0.15),
    1.00: SVIParams(a=0.015, b=0.120, rho=-0.45, m=0.03, sigma=0.18),
    2.00: SVIParams(a=0.028, b=0.140, rho=-0.40, m=0.04, sigma=0.22),
}


def generate_synthetic_quotes(
    seed: int = 42,
    noise_vol: float = 0.0015,
    k_grid: np.ndarray | None = None,
) -> pd.DataFrame:
    """Synthetic implied-vol quotes = true SVI vol + seeded Gaussian noise.

    noise_vol is in volatility points (0.0015 = 15bp of vol).
    """
    if k_grid is None:
        k_grid = np.round(np.arange(-0.60, 0.6001, 0.05), 10)
    rng = np.random.default_rng(seed)
    rows = []
    for T, params in TRUE_SURFACE.items():
        true_vol = svi_implied_vol(k_grid, T, params)
        obs_vol = true_vol + rng.normal(0.0, noise_vol, size=len(k_grid))
        for k, tv, ov in zip(k_grid, true_vol, obs_vol):
            rows.append(
                {
                    "T": T,
                    "k": float(k),
                    "true_vol": float(tv),
                    "observed_vol": float(ov),
                    "observed_total_variance": float(ov**2 * T),
                }
            )
    return pd.DataFrame(rows)


def calibrate_slice(k: np.ndarray, T: float, observed_vol: np.ndarray) -> SVIParams:
    """Least-squares SVI fit to one maturity slice, residuals in vol points."""
    k = np.asarray(k, dtype=float)
    observed_vol = np.asarray(observed_vol, dtype=float)
    w_obs = observed_vol**2 * T
    x0 = np.array([max(w_obs.min() * 0.8, 1e-4), 0.10, -0.40, 0.0, 0.15])
    lower = np.array([0.0, 0.0, -0.99, -1.0, 1e-4])
    upper = np.array([0.20, 1.00, 0.99, 1.0, 1.00])

    def residuals(x: np.ndarray) -> np.ndarray:
        return svi_implied_vol(k, T, SVIParams(*x)) - observed_vol

    sol = least_squares(residuals, x0, bounds=(lower, upper), xtol=1e-14, ftol=1e-14)
    return SVIParams(*sol.x)


def calibrate_surface(quotes: pd.DataFrame) -> dict[float, SVIParams]:
    fitted = {}
    for T, group in quotes.groupby("T"):
        fitted[float(T)] = calibrate_slice(
            group["k"].to_numpy(), float(T), group["observed_vol"].to_numpy()
        )
    return fitted


# --------------------------------------------------------------------------
# No-arbitrage diagnostics
# --------------------------------------------------------------------------


def butterfly_g(k: np.ndarray, p: SVIParams) -> np.ndarray:
    """Durrleman's butterfly-arbitrage diagnostic g(k); need g(k) >= 0.

    g(k) = (1 - k w'/(2w))^2 - (w'/2)^2 * (1/w + 1/4) + w''/2
    where w is total variance. g(k) < 0 implies a negative risk-neutral
    density at that strike, i.e. butterfly arbitrage.
    """
    k = np.asarray(k, dtype=float)
    w = svi_total_variance(k, p)
    w_prime, w_second = svi_derivatives(k, p)
    return (1.0 - k * w_prime / (2.0 * w)) ** 2 - (w_prime / 2.0) ** 2 * (
        1.0 / w + 0.25
    ) + w_second / 2.0


def surface_diagnostics(
    fitted: dict[float, SVIParams],
    quotes: pd.DataFrame,
    k_check: np.ndarray | None = None,
) -> dict:
    if k_check is None:
        k_check = np.linspace(-1.0, 1.0, 401)
    maturities = sorted(fitted)
    per_slice = {}
    all_errors_bp = []
    for T in maturities:
        group = quotes[quotes["T"] == T]
        fit_vol = svi_implied_vol(group["k"].to_numpy(), T, fitted[T])
        err_bp = (fit_vol - group["observed_vol"].to_numpy()) * 10_000.0
        true_err_bp = (fit_vol - group["true_vol"].to_numpy()) * 10_000.0
        all_errors_bp.extend(err_bp.tolist())
        g = butterfly_g(k_check, fitted[T])
        per_slice[str(T)] = {
            "fitted_params": fitted[T].as_array().tolist(),
            "true_params": TRUE_SURFACE[T].as_array().tolist(),
            "vol_rmse_bp_vs_observed": float(np.sqrt(np.mean(err_bp**2))),
            "vol_rmse_bp_vs_true": float(np.sqrt(np.mean(true_err_bp**2))),
            "vol_max_abs_error_bp_vs_observed": float(np.max(np.abs(err_bp))),
            "butterfly_min_g": float(g.min()),
            "butterfly_violation_fraction": float(np.mean(g < 0)),
        }
    all_errors_bp = np.array(all_errors_bp)

    # Calendar arbitrage: total variance must be non-decreasing in T at fixed k.
    calendar_min_gap = np.inf
    calendar_violation_fraction = 0.0
    gaps = []
    for T_lo, T_hi in zip(maturities[:-1], maturities[1:]):
        gap = svi_total_variance(k_check, fitted[T_hi]) - svi_total_variance(
            k_check, fitted[T_lo]
        )
        gaps.append(gap)
        calendar_min_gap = min(calendar_min_gap, float(gap.min()))
    if gaps:
        calendar_violation_fraction = float(np.mean(np.concatenate(gaps) < 0))

    return {
        "per_slice": per_slice,
        "overall_vol_rmse_bp_vs_observed": float(np.sqrt(np.mean(all_errors_bp**2))),
        "overall_vol_mae_bp_vs_observed": float(np.mean(np.abs(all_errors_bp))),
        "calendar_min_total_variance_gap": float(calendar_min_gap),
        "calendar_violation_fraction": calendar_violation_fraction,
        "k_check_range": [float(k_check.min()), float(k_check.max())],
    }


def atm_implied_vol(fitted: dict[float, SVIParams], T: float) -> float:
    """ATM (k=0) implied vol, linearly interpolating total variance in T."""
    maturities = np.array(sorted(fitted), dtype=float)
    atm_w = np.array([float(svi_total_variance(0.0, fitted[t])) for t in maturities])
    w = float(np.interp(T, maturities, atm_w))
    return float(np.sqrt(w / T))


# --------------------------------------------------------------------------
# Black-Scholes price and Greeks (European, continuous dividend yield q)
# --------------------------------------------------------------------------


def bs_price_greeks(
    S: np.ndarray | float,
    K: float,
    T: float,
    r: float,
    sigma: np.ndarray | float,
    q: float = 0.0,
    option: str = "call",
) -> dict[str, np.ndarray]:
    S = np.asarray(S, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    if T <= 0:
        payoff = np.maximum(S - K, 0.0) if option == "call" else np.maximum(K - S, 0.0)
        delta = (S > K).astype(float) if option == "call" else -(S < K).astype(float)
        zeros = np.zeros_like(S, dtype=float)
        return {
            "price": payoff,
            "delta": delta,
            "gamma": zeros,
            "theta": zeros,
            "vega": zeros,
            "rho": zeros,
        }
    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    disc_r = np.exp(-r * T)
    disc_q = np.exp(-q * T)
    pdf_d1 = norm.pdf(d1)
    if option == "call":
        price = S * disc_q * norm.cdf(d1) - K * disc_r * norm.cdf(d2)
        delta = disc_q * norm.cdf(d1)
        theta = (
            -S * disc_q * pdf_d1 * sigma / (2 * sqrtT)
            - r * K * disc_r * norm.cdf(d2)
            + q * S * disc_q * norm.cdf(d1)
        )
        rho = K * T * disc_r * norm.cdf(d2)
    elif option == "put":
        price = K * disc_r * norm.cdf(-d2) - S * disc_q * norm.cdf(-d1)
        delta = -disc_q * norm.cdf(-d1)
        theta = (
            -S * disc_q * pdf_d1 * sigma / (2 * sqrtT)
            + r * K * disc_r * norm.cdf(-d2)
            - q * S * disc_q * norm.cdf(-d1)
        )
        rho = -K * T * disc_r * norm.cdf(-d2)
    else:
        raise ValueError("option must be 'call' or 'put'")
    gamma = disc_q * pdf_d1 / (S * sigma * sqrtT)
    vega = S * disc_q * pdf_d1 * sqrtT  # per 1.00 (100 vol points)
    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "theta": theta,  # per year
        "vega": vega,
        "rho": rho,
    }


# --------------------------------------------------------------------------
# Discrete delta hedging with P&L attribution
# --------------------------------------------------------------------------


def simulate_delta_hedge(
    sigma_imp: float,
    scenario: str = "gbm_matched",
    S0: float = 100.0,
    K: float = 100.0,
    T: float = 0.5,
    r: float = 0.03,
    q: float = 0.0,
    n_paths: int = 20_000,
    n_steps: int = 126,
    cost_bps: float = 1.0,
    seed: int = 7,
) -> dict:
    """Short one ATM call, delta-hedged discretely; self-financing cash account.

    Scenarios:
      gbm_matched          realized vol = implied vol, implied vol constant
      gbm_high_realized    realized vol = implied + 5 vol points
      gbm_vol_leverage     realized = implied, but implied vol falls as spot
                           rises (sigma_imp,t = sigma_imp - 0.8*log(S_t/S0))
      jump_merton          Merton jump-diffusion, downside jumps, diffusion
                           vol below implied; implied vol constant

    Attribution per step (Taylor decomposition of the hedged short-option
    portfolio, residual = actual - explained):
      theta_carry     -theta * dt
      gamma_convexity -0.5 * gamma * dS^2
      vega            -vega * d(sigma_imp)
      financing       r * cash * dt
      costs           -transaction costs
      residual        discrete-hedging / higher-order / jump remainder
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    if scenario == "gbm_matched":
        sigma_real, jump_lambda = sigma_imp, 0.0
    elif scenario == "gbm_high_realized":
        sigma_real, jump_lambda = sigma_imp + 0.05, 0.0
    elif scenario == "gbm_vol_leverage":
        sigma_real, jump_lambda = sigma_imp, 0.0
    elif scenario == "jump_merton":
        sigma_real, jump_lambda = max(sigma_imp - 0.03, 0.05), 4.0
    else:
        raise ValueError(f"unknown scenario {scenario}")
    jump_mu, jump_sigma = -0.05, 0.07
    kappa = np.exp(jump_mu + 0.5 * jump_sigma**2) - 1.0

    S = np.full(n_paths, S0)
    sigma_t = np.full(n_paths, sigma_imp)
    greeks = bs_price_greeks(S, K, T, r, sigma_t, q)
    premium = float(greeks["price"][0])
    delta = greeks["delta"].copy()
    cash = premium - delta * S  # receive premium, buy delta shares
    cost_rate = cost_bps / 10_000.0
    initial_cost = cost_rate * np.abs(delta * S)
    cash = cash - initial_cost

    components = {
        name: np.zeros(n_paths)
        for name in ["theta_carry", "gamma_convexity", "vega", "financing", "costs", "residual"]
    }
    components["costs"] -= initial_cost
    value = cash + delta * S - greeks["price"]

    for step in range(n_steps):
        tau = T - step * dt
        greeks = bs_price_greeks(S, K, tau, r, sigma_t, q)
        z = rng.standard_normal(n_paths)
        log_return = (r - q - 0.5 * sigma_real**2) * dt + sigma_real * np.sqrt(dt) * z
        if jump_lambda > 0:
            n_jumps = rng.poisson(jump_lambda * dt, size=n_paths)
            jump_part = n_jumps * jump_mu + np.sqrt(np.maximum(n_jumps, 0)) * jump_sigma * rng.standard_normal(n_paths)
            log_return = log_return - jump_lambda * kappa * dt + jump_part
        S_new = S * np.exp(log_return)
        if scenario == "gbm_vol_leverage":
            sigma_new = np.clip(sigma_imp - 0.8 * np.log(S_new / S0), 0.05, 0.80)
        else:
            sigma_new = np.full(n_paths, sigma_imp)
        tau_new = T - (step + 1) * dt
        new_greeks = bs_price_greeks(S_new, K, max(tau_new, 0.0), r, sigma_new, q)

        cash_grown = cash * np.exp(r * dt)
        value_before_rebalance = cash_grown + delta * S_new - new_greeks["price"]
        actual_step_pnl = value_before_rebalance - value

        dS = S_new - S
        explained = {
            "theta_carry": -greeks["theta"] * dt,
            "gamma_convexity": -0.5 * greeks["gamma"] * dS**2,
            "vega": -greeks["vega"] * (sigma_new - sigma_t),
            "financing": r * cash * dt,
            "costs": np.zeros(n_paths),
        }
        step_residual = actual_step_pnl - sum(explained.values())
        for name, vals in explained.items():
            components[name] += vals
        components["residual"] += step_residual

        # Rebalance to the new delta (except at expiry, where we just settle).
        cash = cash_grown
        value = value_before_rebalance
        if step < n_steps - 1:
            trade = new_greeks["delta"] - delta
            trade_cost = cost_rate * np.abs(trade * S_new)
            cash = cash - trade * S_new - trade_cost
            delta = new_greeks["delta"].copy()
            components["costs"] -= trade_cost
            value = cash + delta * S_new - new_greeks["price"]
        S, sigma_t = S_new, sigma_new

    payoff = np.maximum(S - K, 0.0)
    pnl = cash + delta * S - payoff
    explained_total = sum(components.values())
    # Attribution identity check: components were accumulated against step P&L
    # measured from the post-initial-cost value, so add back initial costs.
    identity_error = float(np.max(np.abs(explained_total - pnl)))

    return {
        "scenario": scenario,
        "sigma_imp": float(sigma_imp),
        "sigma_realized_diffusion": float(sigma_real),
        "jump_lambda_per_year": float(jump_lambda),
        "premium": premium,
        "pnl_mean": float(pnl.mean()),
        "pnl_sd": float(pnl.std(ddof=1)),
        "pnl_q05": float(np.quantile(pnl, 0.05)),
        "pnl_es05": float(pnl[pnl <= np.quantile(pnl, 0.05)].mean()),
        "pnl_min": float(pnl.min()),
        "attribution_mean": {k: float(v.mean()) for k, v in components.items()},
        "attribution_sd": {k: float(v.std(ddof=1)) for k, v in components.items()},
        "attribution_identity_max_abs_error": identity_error,
        "pnl": pnl,
    }
