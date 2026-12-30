# Economic Scenario Generator & Life ALM Risk Lab

[![CI](https://github.com/TurkeyKai/economic-scenario-risk-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/TurkeyKai/economic-scenario-risk-lab/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-orange.svg)](LICENSE)

A zero-dependency Python **Economic Scenario Generator (ESG)**, sovereign yield curve calibration toolkit, **Life Contingencies actuarial engine**, and **stochastic Asset-Liability Management (ALM)** solvency simulator.

Built by **Kai Teng** (Actuarial Science Specialist & Statistics/Math Minor, University of Toronto; SOA Affiliate Member).

---

## Key Capabilities

- **Nelson-Siegel-Svensson Yield Curve (`yield_curve.py`)**: Profile least-squares calibration of $(\beta_0, \beta_1, \beta_2, \beta_3, \tau_1, \tau_2)$ to sovereign spot yields, plus discount factor $P(0, t)$ and instantaneous forward rate $f(0, t)$ extraction.
- **Stochastic Short-Rate & Multi-Asset ESG (`short_rate.py`)**:
  - **Vasicek (1977)** closed-form zero-coupon bond pricing and exact Gaussian transition simulation.
  - **Cox-Ingersoll-Ross (1985)** analytical ZCB pricing, Feller condition verification ($2ab \ge \sigma^2$), and full-truncation simulation.
  - **Cholesky-Correlated Equity + Short-Rate Scenarios** over multi-decade horizons with percentile fan-chart analytics.
- **Life Actuarial Contingencies (`life_actuarial.py`)**:
  - **Gompertz-Makeham** continuous mortality law ($\mu_x = A + B c^x$).
  - Full **commutation table** ($l_x, d_x, D_x, N_x, C_x, M_x$) and net single/level premiums for whole life ($A_x, P_x$), $n$-year term ($A_{x:\overline{n}|}^1$), endowment ($A_{x:\overline{n}|}$), and life annuities ($\ddot{a}_x$).
  - **Stochastic ALM Solvency Stress Testing**: projects insurer surplus across 1,000+ correlated market scenarios to estimate **ruin probability, 95%/99.5% shortfall VaR, and TVaR**.
- **Standalone HTML Dashboard (`report.py`)**: Exports a zero-CDN interactive report featuring an SVG short-rate fan chart (5%/25%/50%/75%/95% bands) and NSS yield curve fit table (`docs/sample_report.html`).
- **Local LM Studio CRO ESG & ALM Brief (`lm_studio.py`)**: Calls a local LM Studio server (`http://localhost:1234/v1/chat/completions`) via zero-dependency `urllib.request` to draft an executive Chief Risk Officer solvency & duration-hedging memo, with automatic offline deterministic fallback (`--lm-studio`).

---

## Verified Output Snapshot

```bash
PYTHONPATH=src python3 -m esg_lab --scenarios 1000 --seed 42 --report docs/sample_report.html
```

```text
=== Nelson-Siegel-Svensson Yield Curve ===
RMSE = 0.71 bps | beta0=0.0396, beta1=+0.0049, tau1=2.45, tau2=9.55
10Y ZCB Prices    : Vasicek=0.658150 | CIR=0.658284 (Feller=True)
Life (Age 45, 4%) : A_45=0.21342 | a_ddot_45=20.4511 | P_45=0.01044
ALM (1000 sims)   : Mean Surplus=$40,808,728 | Ruin Prob=0.00% | 99.5% Shortfall VaR=$0
```

---

## Quick Start

```python
from esg_lab import (
    LifeActuarialModel,
    VasicekParams,
    calibrate_nss,
    simulate_alm_solvency,
    simulate_correlated_esg,
    vasicek_zcb_price,
)

# 1. Calibrate Nelson-Siegel-Svensson term structure
maturities = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0]
yields = [0.0435, 0.0430, 0.0418, 0.0405, 0.0410, 0.0438, 0.0462, 0.0458]
nss = calibrate_nss(maturities, yields)
print(f"NSS Fit RMSE: {nss.rmse_bps:.2f} bps")

# 2. Generate 1,000 correlated 20-year interest-rate & equity scenarios
vas = VasicekParams(r0=0.043, a=0.25, b=0.042, sigma=0.012)
esg = simulate_correlated_esg(vas, horizon_years=20, n_scenarios=1000, seed=42)

# 3. Life actuarial valuation & ALM solvency stress test
life = LifeActuarialModel(interest_rate=0.04)
alm = simulate_alm_solvency(esg, life, cohort_age=45, equity_weight=0.35)
print(f"Whole-life net level premium P_45 = {life.net_level_premium_whole_life(45):.5f}")
print(f"20Y ALM Ruin Probability = {alm.ruin_probability:.2%}")
```

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## References

- Nelson, C. R., & Siegel, A. F. (1987). *Parsimonious modeling of yield curves*. Journal of Business, 60(4), 473–489.
- Svensson, L. E. O. (1994). *Estimating and interpreting forward interest rates: Sweden 1992–1994*. NBER Working Paper 4871.
- Dickson, D. C. M., Hardy, M. R., & Waters, H. R. (2020). *Actuarial Mathematics for Life Contingent Risks* (3rd ed.). Cambridge University Press.


---

## Beginner-Friendly Step-by-Step Guide (EN + 中文详解)

> **New to Economic Scenario Generators (ESG) & Life ALM? / 经济情景生成器与寿险 ALM 入门**

1. **Step 1 — Fit Today's Yield Curve (`calibrate_nss`) (拟合今日收益率曲线)**  
   We use **Nelson-Siegel-Svensson (NSS)** to fit a smooth curve through discrete government bond maturities (3M to 30Y), giving us discount factors $P(0, t)$ at any horizon.
2. **Step 2 — Simulate Correlated Future Markets (`simulate_correlated_esg`) (模拟未来 20 年相关股债情景)**  
   Using **Vasicek / CIR** short-rate dynamics coupled with equity returns via Cholesky decomposition, we generate 1,000+ realistic economic paths.
3. **Step 3 — Stress-Test Life Insurance Solvency (`simulate_alm_solvency`) (寿险偿付能力压力测试)**  
   We value a cohort of life policies using **Gompertz-Makeham mortality**, then project assets vs. death claims across all 1,000 paths to measure **20-Year Ruin Probability** and **99.5% Tail Shortfall**.
   ```bash
   PYTHONPATH=src python3 -m esg_lab --scenarios 1000 --seed 42 --lm-studio --report docs/sample_report.html
   ```
4. **Step 4 — Generate a Local LM Studio CRO Brief (`--lm-studio`) (本地 LM Studio 首席风险官偿付能力简报)**  
   Start LM Studio's local server on `http://localhost:1234/v1` and pass `--lm-studio` to turn NSS fit errors, ruin probability, and 99.5% shortfall TVaR into an executive ALM board brief (with automatic offline fallback when LM Studio is stopped).
