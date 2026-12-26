"""Stochastic short-rate models (Vasicek, CIR) & correlated multi-asset ESG."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class VasicekParams:
    """Vasicek (1977) Ornstein-Uhlenbeck short-rate model: dr = a(b - r)dt + sigma dW."""

    r0: float
    a: float      # Mean-reversion speed (> 0)
    b: float      # Long-run mean short rate
    sigma: float  # Short-rate volatility (>= 0)


@dataclass(frozen=True)
class CIRParams:
    """Cox-Ingersoll-Ross (1985) square-root short-rate model: dr = a(b - r)dt + sigma*sqrt(r) dW."""

    r0: float
    a: float
    b: float
    sigma: float

    @property
    def feller_satisfied(self) -> bool:
        return 2.0 * self.a * self.b >= self.sigma ** 2


@dataclass
class ESGScenarios:
    """Correlated multi-year short-rate and equity total-return scenarios."""

    times: list[float]
    short_rates: list[list[float]]   # shape: [n_scenarios][n_steps + 1]
    equity_index: list[list[float]]  # shape: [n_scenarios][n_steps + 1]
    discount_factors: list[list[float]]

    def rate_percentiles(self, quantiles: tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95)) -> dict[float, list[float]]:
        n_t = len(self.times)
        out: dict[float, list[float]] = {q: [] for q in quantiles}
        for t_idx in range(n_t):
            col = sorted(path[t_idx] for path in self.short_rates)
            for q in quantiles:
                pos = q * (len(col) - 1)
                lo = int(math.floor(pos))
                hi = min(len(col) - 1, lo + 1)
                frac = pos - lo
                out[q].append(col[lo] * (1.0 - frac) + col[hi] * frac)
        return out


def vasicek_zcb_price(maturity: float, params: VasicekParams) -> float:
    """Closed-form Vasicek zero-coupon bond price P(0, T)."""
    if maturity <= 0:
        return 1.0
    a, b, s, r0 = params.a, params.b, params.sigma, params.r0
    b_t = (1.0 - math.exp(-a * maturity)) / a
    a_t = math.exp(
        (b_t - maturity) * (a * a * b - 0.5 * s * s) / (a * a)
        - (s * s * b_t * b_t) / (4.0 * a)
    )
    return a_t * math.exp(-b_t * r0)


def cir_zcb_price(maturity: float, params: CIRParams) -> float:
    """Closed-form CIR zero-coupon bond price P(0, T)."""
    if maturity <= 0:
        return 1.0
    a, b, s, r0 = params.a, params.b, params.sigma, params.r0
    h = math.sqrt(a * a + 2.0 * s * s)
    exp_ht = math.exp(h * maturity)
    denom = 2.0 * h + (a + h) * (exp_ht - 1.0)
    b_t = 2.0 * (exp_ht - 1.0) / denom
    a_t = (2.0 * h * math.exp(0.5 * (a + h) * maturity) / denom) ** (2.0 * a * b / (s * s))
    return a_t * math.exp(-b_t * r0)


def simulate_correlated_esg(
    rate_model: VasicekParams | CIRParams,
    equity_drift: float = 0.075,
    equity_vol: float = 0.16,
    correlation: float = -0.25,
    horizon_years: int = 20,
    steps_per_year: int = 4,
    n_scenarios: int = 1000,
    seed: int = 42,
) -> ESGScenarios:
    """Generate correlated short-rate and equity total-return paths via Cholesky."""
    if not (-1.0 < correlation < 1.0):
        raise ValueError("correlation must lie in (-1, 1).")

    rng = random.Random(seed)
    n_steps = horizon_years * steps_per_year
    dt = 1.0 / steps_per_year
    sqrt_dt = math.sqrt(dt)
    rho_perp = math.sqrt(1.0 - correlation * correlation)
    times = [k * dt for k in range(n_steps + 1)]

    is_vasicek = isinstance(rate_model, VasicekParams)
    if is_vasicek:
        exp_adt = math.exp(-rate_model.a * dt)
        vas_sd = rate_model.sigma * math.sqrt((1.0 - math.exp(-2.0 * rate_model.a * dt)) / (2.0 * rate_model.a))
    else:
        exp_adt = 0.0
        vas_sd = 0.0

    short_rates: list[list[float]] = []
    equity_index: list[list[float]] = []
    discount_factors: list[list[float]] = []

    for _ in range(n_scenarios):
        r = rate_model.r0
        eq = 1.0
        int_r = 0.0

        r_path = [r]
        eq_path = [eq]
        df_path = [1.0]

        for _ in range(n_steps):
            z1 = rng.gauss(0.0, 1.0)
            z2 = rng.gauss(0.0, 1.0)
            w_r = z1
            w_eq = correlation * z1 + rho_perp * z2

            r_prev = r
            if is_vasicek:
                assert isinstance(rate_model, VasicekParams)
                r = r * exp_adt + rate_model.b * (1.0 - exp_adt) + vas_sd * w_r
            else:
                assert isinstance(rate_model, CIRParams)
                r_pos = max(r, 0.0)
                r = (
                    r
                    + rate_model.a * (rate_model.b - r_pos) * dt
                    + rate_model.sigma * math.sqrt(r_pos) * sqrt_dt * w_r
                )
                r = max(r, 0.0)

            int_r += 0.5 * (r_prev + r) * dt
            eq *= math.exp((equity_drift - 0.5 * equity_vol * equity_vol) * dt + equity_vol * sqrt_dt * w_eq)

            r_path.append(r)
            eq_path.append(eq)
            df_path.append(math.exp(-int_r))

        short_rates.append(r_path)
        equity_index.append(eq_path)
        discount_factors.append(df_path)

    return ESGScenarios(
        times=times,
        short_rates=short_rates,
        equity_index=equity_index,
        discount_factors=discount_factors,
    )
