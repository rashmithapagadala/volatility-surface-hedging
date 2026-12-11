"""Run the full draft: synthetic SVI calibration, no-arbitrage diagnostics,
and delta-hedging attribution. Writes results/summary.json and two charts."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.volsurface import (
    SVIParams,
    atm_implied_vol,
    butterfly_g,
    calibrate_surface,
    generate_synthetic_quotes,
    simulate_delta_hedge,
    surface_diagnostics,
    svi_implied_vol,
    svi_total_variance,
)

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

quotes = generate_synthetic_quotes(seed=42, noise_vol=0.0015)
fitted = calibrate_surface(quotes)
diagnostics = surface_diagnostics(fitted, quotes)

# Deliberately arbitrageable slice, to prove the butterfly check can fail:
# extreme wing slope b with strong skew produces negative implied density.
bad = SVIParams(a=0.001, b=0.60, rho=-0.90, m=0.0, sigma=0.05)
k_check = np.linspace(-1.0, 1.0, 401)
g_bad = butterfly_g(k_check, bad)
bad_slice_check = {
    "params": bad.as_array().tolist(),
    "butterfly_min_g": float(g_bad.min()),
    "butterfly_violation_fraction": float(np.mean(g_bad < 0)),
}

sigma_imp = atm_implied_vol(fitted, T=0.5)
scenarios = ["gbm_matched", "gbm_high_realized", "gbm_vol_leverage", "jump_merton"]
hedging = {}
pnl_by_scenario = {}
for scenario in scenarios:
    out = simulate_delta_hedge(sigma_imp, scenario=scenario)
    pnl_by_scenario[scenario] = out.pop("pnl")
    hedging[scenario] = out

summary = {
    "data": "SYNTHETIC implied-vol quotes from a known SVI surface + seeded noise (15bp vol); no market data",
    "quotes": int(len(quotes)),
    "maturities_years": sorted(fitted),
    "surface_diagnostics": diagnostics,
    "deliberately_bad_slice_check": bad_slice_check,
    "hedging_setup": {
        "position": "short 1 ATM European call, discretely delta-hedged",
        "S0": 100.0,
        "K": 100.0,
        "T_years": 0.5,
        "r": 0.03,
        "sigma_imp_atm_from_fitted_surface": sigma_imp,
        "paths": 20_000,
        "hedge_steps": 126,
        "cost_bps_of_traded_notional": 1.0,
    },
    "hedging": hedging,
}
(RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
quotes.to_csv(RESULTS / "synthetic_quotes.csv", index=False)
print(json.dumps(summary, indent=2))

# --- Chart 1: smiles, total variance (calendar), butterfly diagnostic ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
k_fine = np.linspace(-0.7, 0.7, 200)
for T in sorted(fitted):
    group = quotes[quotes["T"] == T]
    axes[0].plot(k_fine, svi_implied_vol(k_fine, T, fitted[T]) * 100, label=f"T={T:g}y fit")
    axes[0].scatter(group["k"], group["observed_vol"] * 100, s=14)
    axes[1].plot(k_fine, svi_total_variance(k_fine, fitted[T]), label=f"T={T:g}y")
    axes[2].plot(k_fine, butterfly_g(k_fine, fitted[T]), label=f"T={T:g}y")
axes[0].set(title="Synthetic quotes (dots) vs SVI fit", xlabel="k = log(K/F)", ylabel="Implied vol (%)")
axes[1].set(title="Total variance by maturity (calendar check)", xlabel="k", ylabel="w(k) = vol^2 * T")
axes[2].axhline(0, color="black", linewidth=0.8)
axes[2].set(title="Butterfly diagnostic g(k) >= 0", xlabel="k", ylabel="g(k)")
for ax in axes:
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS / "surface_diagnostics.png", dpi=160)
plt.close(fig)

# --- Chart 2: hedging P&L distributions + attribution means ---
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for scenario in scenarios:
    axes[0].hist(pnl_by_scenario[scenario], bins=60, alpha=0.45, label=scenario, density=True)
axes[0].axvline(0, color="black", linewidth=0.8)
axes[0].set(title="Delta-hedged short-call P&L by scenario", xlabel="P&L per option ($, S0=100)", ylabel="Density")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

components = ["theta_carry", "gamma_convexity", "vega", "financing", "costs", "residual"]
x = np.arange(len(components))
width = 0.8 / len(scenarios)
for i, scenario in enumerate(scenarios):
    means = [hedging[scenario]["attribution_mean"][c] for c in components]
    axes[1].bar(x + i * width, means, width=width, label=scenario)
axes[1].axhline(0, color="black", linewidth=0.8)
axes[1].set_xticks(x + width * (len(scenarios) - 1) / 2)
axes[1].set_xticklabels(components, rotation=25, ha="right", fontsize=8)
axes[1].set(title="Mean P&L attribution by component", ylabel="$ per option")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(RESULTS / "hedging_attribution.png", dpi=160)
plt.close(fig)
print("Wrote", RESULTS / "summary.json")
