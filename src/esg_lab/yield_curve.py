"""Nelson-Siegel-Svensson (NSS) yield curve modeling and calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class NSSParams:
    """Parameters of the Nelson-Siegel-Svensson (1994) term structure model."""

    beta0: float  # Long-term level
    beta1: float  # Short-term slope
    beta2: float  # Medium-term curvature
    beta3: float  # Second curvature hump
    tau1: float   # Decay scale 1 (> 0)
    tau2: float   # Decay scale 2 (> 0)


@dataclass
class NSSCalibrationResult:
    """Result of fitting NSS parameters to observed sovereign spot yields."""

    params: NSSParams
    maturities: list[float]
    market_yields: list[float]
    fitted_yields: list[float]
    rmse_bps: float


def _loadings(t: float, tau1: float, tau2: float) -> tuple[float, float, float]:
    x1 = t / tau1
    x2 = t / tau2
    l1 = (1.0 - math.exp(-x1)) / x1 if x1 > 1e-8 else 1.0
    l2 = l1 - math.exp(-x1)
    l3 = ((1.0 - math.exp(-x2)) / x2 - math.exp(-x2)) if x2 > 1e-8 else 0.0
    return l1, l2, l3


def nss_spot_rate(maturity: float, params: NSSParams) -> float:
    """Continuously compounded zero-coupon spot yield y(t)."""
    if maturity <= 0:
        return params.beta0 + params.beta1
    l1, l2, l3 = _loadings(maturity, params.tau1, params.tau2)
    return params.beta0 + params.beta1 * l1 + params.beta2 * l2 + params.beta3 * l3


def nss_discount_factor(maturity: float, params: NSSParams) -> float:
    """Zero-coupon bond price P(0, t) = exp(-y(t) * t)."""
    return math.exp(-nss_spot_rate(maturity, params) * max(0.0, maturity))


def nss_forward_rate(maturity: float, params: NSSParams) -> float:
    """Instantaneous forward rate f(0, t)."""
    if maturity <= 0:
        return params.beta0 + params.beta1
    x1 = maturity / params.tau1
    x2 = maturity / params.tau2
    return (
        params.beta0
        + params.beta1 * math.exp(-x1)
        + params.beta2 * x1 * math.exp(-x1)
        + params.beta3 * x2 * math.exp(-x2)
    )


def _solve_4x4(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting for a 4x4 linear system."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-14:
            return [0.0] * n
        m[col], m[pivot] = m[pivot], m[col]
        div = m[col][col]
        for j in range(col, n + 1):
            m[col][j] /= div
        for r in range(n):
            if r == col:
                continue
            factor = m[r][col]
            for j in range(col, n + 1):
                m[r][j] -= factor * m[col][j]
    return [m[i][n] for i in range(n)]


def _ols_betas(
    maturities: Sequence[float],
    yields: Sequence[float],
    tau1: float,
    tau2: float,
    ridge: float = 1e-9,
) -> tuple[list[float], float]:
    """Closed-form linear least squares for (beta0, beta1, beta2, beta3) given (tau1, tau2)."""
    rows = []
    for t in maturities:
        l1, l2, l3 = _loadings(t, tau1, tau2)
        rows.append([1.0, l1, l2, l3])

    xtx = [[0.0] * 4 for _ in range(4)]
    xty = [0.0] * 4
    for r, y in zip(rows, yields):
        for i in range(4):
            xty[i] += r[i] * y
            for j in range(4):
                xtx[i][j] += r[i] * r[j]
    for i in range(4):
        xtx[i][i] += ridge

    betas = _solve_4x4(xtx, xty)
    sse = 0.0
    for r, y in zip(rows, yields):
        pred = sum(r[i] * betas[i] for i in range(4))
        sse += (pred - y) ** 2
    return betas, sse


def calibrate_nss(
    maturities: Sequence[float],
    market_yields: Sequence[float],
) -> NSSCalibrationResult:
    """Calibrate NSS model using profile least squares over (tau1, tau2)."""
    if len(maturities) != len(market_yields) or len(maturities) < 4:
        raise ValueError("Provide at least 4 (maturity, yield) points.")
    mats = [float(t) for t in maturities]
    ylds = [float(y) for y in market_yields]

    best_sse = float("inf")
    best_params = NSSParams(0.04, 0.0, 0.0, 0.0, 1.5, 5.0)

    tau1_grid = [0.4, 0.8, 1.2, 1.8, 2.5, 3.5, 5.0]
    tau2_grid = [1.0, 2.0, 3.5, 5.5, 8.0, 12.0]
    for t1 in tau1_grid:
        for t2 in tau2_grid:
            if abs(t1 - t2) < 0.35:
                continue
            betas, sse = _ols_betas(mats, ylds, t1, t2)
            if sse < best_sse:
                best_sse = sse
                best_params = NSSParams(betas[0], betas[1], betas[2], betas[3], t1, t2)

    # Local coordinate refinement around best (tau1, tau2)
    step = 0.4
    t1, t2 = best_params.tau1, best_params.tau2
    for _ in range(12):
        improved = False
        for dt1, dt2 in ((step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)):
            nt1, nt2 = max(0.15, t1 + dt1), max(0.25, t2 + dt2)
            if abs(nt1 - nt2) < 0.25:
                continue
            betas, sse = _ols_betas(mats, ylds, nt1, nt2)
            if sse < best_sse:
                best_sse = sse
                t1, t2 = nt1, nt2
                best_params = NSSParams(betas[0], betas[1], betas[2], betas[3], t1, t2)
                improved = True
        if not improved:
            step *= 0.5

    fitted = [nss_spot_rate(t, best_params) for t in mats]
    rmse_bps = math.sqrt(sum((f - m) ** 2 for f, m in zip(fitted, ylds)) / len(mats)) * 1e4
    return NSSCalibrationResult(
        params=best_params,
        maturities=mats,
        market_yields=ylds,
        fitted_yields=fitted,
        rmse_bps=rmse_bps,
    )
