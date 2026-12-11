# Arbitrage-Free Volatility Surface + Delta-Hedging Attribution

> It should only be presented as the author's work after she has reviewed,
> run, and can explain the code and results.

A derivatives-research project with two linked parts:

1. Calibrate an SVI implied-volatility surface slice by slice and verify it
   passes butterfly and calendar no-arbitrage diagnostics.
2. Use the fitted ATM volatility to price a short ATM call, delta-hedge it
   discretely under diffusion, volatility-leverage, and jump scenarios, and
   attribute the hedging P&L into theta carry, gamma convexity, vega,
   financing, transaction costs, and residual.

## Data: synthetic, on purpose

All option quotes are **synthetic**. They are generated from a known SVI
surface (maturities 0.25, 0.5, 1, and 2 years; log-moneyness
`k = log(K/F)` from -0.60 to 0.60) plus seeded Gaussian noise of 15bp of
volatility, giving 100 quotes. Using a known ground truth makes calibration
error measurable instead of assumed. No market data and no employer data are
used, and no result here is a claim about a real market.

## Method

### SVI slice calibration
Each maturity slice fits raw SVI total variance

```
w(k) = a + b * [rho*(k-m) + sqrt((k-m)^2 + sigma^2)],   w = implied_vol^2 * T
```

by bounded least squares (`scipy.optimize.least_squares`), with residuals in
volatility points. Parameter bounds keep `b >= 0`, `|rho| < 1`, and
`sigma > 0`.

### No-arbitrage diagnostics
- **Butterfly:** Durrleman's diagnostic
  `g(k) = (1 - k w'/(2w))^2 - (w'/2)^2 (1/w + 1/4) + w''/2` must be
  non-negative; `g(k) < 0` implies a negative risk-neutral density.
  Checked on `k` in [-1, 1] (401 points), wider than the quote range.
- **Calendar:** total variance `w(k)` must be non-decreasing in maturity at
  fixed `k`. Checked pairwise across adjacent maturities on the same grid.
- A deliberately arbitrageable slice (`a=0.001, b=0.60, rho=-0.90, m=0,
  sigma=0.05`) is also run through the butterfly check to prove the
  diagnostic can actually fail.

### Black-Scholes and delta hedging
European Black-Scholes price and Greeks (delta, gamma, theta, vega, rho),
validated by put-call parity and finite-difference tests. The hedging
experiment shorts one ATM call (`S0 = K = 100`, `T = 0.5y`, `r = 3%`) at the
fitted surface's ATM implied vol, holds delta shares financed through a
self-financing cash account, rebalances over 126 steps on 20,000 paths, and
charges 1bp of traded notional. Four scenarios:

- `gbm_matched` — realized vol equals implied vol.
- `gbm_high_realized` — realized vol is implied + 5 vol points.
- `gbm_vol_leverage` — realized equals implied, but implied vol moves
  against spot: `sigma_imp,t = sigma_imp - 0.8 * log(S_t/S0)`.
- `jump_merton` — Merton jump-diffusion: diffusion vol 3 points below
  implied, 4 jumps/year, mean log-jump -5%, jump vol 7%.

Per-step Taylor attribution of the hedged short-option portfolio:
theta carry `-theta*dt`, gamma convexity `-0.5*gamma*dS^2`, vega
`-vega*d(sigma_imp)`, financing `r*cash*dt`, minus transaction costs, plus a
residual (discrete-hedging, higher-order Greek, and jump remainder). The
components sum to realized P&L path by path; the maximum absolute identity
error in the run below was under `5e-13`.

## Results (run of Dec 11, 2026; seeded, reproducible)

### Surface calibration
| Maturity | Vol RMSE vs observed | Vol RMSE vs true surface | Min butterfly g(k) |
|---|---:|---:|---:|
| 0.25y | 11.35bp | 4.55bp | 0.239 |
| 0.50y | 9.84bp | 4.22bp | 0.259 |
| 1.00y | 11.64bp | 4.08bp | 0.272 |
| 2.00y | 7.79bp | 7.89bp | 0.290 |

- Overall fit RMSE **10.27bp** of vol vs the noisy quotes (MAE 8.14bp) —
  below the 15bp noise level, as expected when a 5-parameter slice smooths
  25 quotes; error vs the true surface is 4-8bp by slice.
- Butterfly violations: **0%** of the check grid on every fitted slice.
- Calendar check: minimum adjacent-maturity total-variance gap **0.00860**,
  violation fraction **0%**.
- The deliberately bad slice is flagged: min `g(k) = -1.604`, with **48.1%**
  of the check grid violating.

### Delta hedging (premium 6.909, ATM implied vol 21.94%)
| Scenario | Mean P&L | P&L sd | 5% quantile | ES(5%) |
|---|---:|---:|---:|---:|
| GBM matched | -0.042 | 0.485 | -0.840 | -1.161 |
| GBM realized +5pts | -1.459 | 0.850 | -3.057 | -3.615 |
| GBM vol leverage | -0.041 | 0.912 | -1.634 | -2.072 |
| Merton jumps | -0.947 | 2.118 | -5.118 | -7.220 |

Mean attribution, matched scenario: theta carry **+3.828**, gamma convexity
**-3.076**, financing **-0.754**, costs **-0.041**, residual **+0.001** —
theta and gamma nearly cancel when realized vol equals implied, leaving
roughly the transaction costs. When realized vol runs 5 points hot, gamma
convexity (**-4.168**) overwhelms theta carry (**+3.504**). Under jumps the
mean residual is small (-0.033) but its standard deviation is **1.122**, and
P&L sd rises to 2.118: jump risk shows up in the tail, not the mean
attribution. In the vol-leverage scenario, mean vega attribution is +0.023
but with sd 2.041, and the residual mean is -0.319 because a first-order
Taylor attribution omits vanna/volga cross-terms when vol moves with spot.

## Run

```bash
pip install -r requirements.txt
python run.py                              # writes results/summary.json + charts
python -m unittest discover -s tests -v    # 6 tests
```

Outputs: `results/summary.json`, `results/synthetic_quotes.csv`,
`results/surface_diagnostics.png`, `results/hedging_attribution.png`.

## Limitations

- Synthetic quotes from the same SVI family used for fitting flatter the
  calibration; real quotes have bid/ask spreads, stale strikes, dividends,
  borrow, and American exercise, none of which are modeled.
- Slices are fitted independently; calendar arbitrage is checked after the
  fact, not imposed as a constraint during calibration.
- Diagnostics are evaluated on a finite `k` grid, not proven for all `k`;
  SVI wing behavior outside the grid is extrapolated.
- Hedging assumes frictionless share trading apart from a flat 1bp cost, no
  margin or funding spread, constant rates, and Black-Scholes marking of the
  option even in the jump scenario (that mismatch is part of the point, and
  lands in the residual).
- Attribution is a Taylor decomposition, not an exact Greek-by-Greek
  accounting; cross-Greeks (vanna, volga, charm) sit in the residual.
- Monte Carlo means carry sampling error: with 20,000 paths, the standard
  error of mean P&L is roughly sd/sqrt(20000), e.g. about 0.003 in the
  matched scenario and 0.015 under jumps.
