"""Zero-dependency local LM Studio CRO ESG & Life ALM Solvency Brief generator."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from .life_actuarial import ALMResult
from .yield_curve import NSSCalibrationResult


@dataclass(frozen=True)
class CROESGReview:
    """Structured CRO ESG & ALM briefing from local LM Studio or offline fallback."""

    source: str
    model: str
    brief: str


def _offline_fallback(nss: NSSCalibrationResult, alm: ALMResult) -> str:
    slope_bps = (nss.params.beta1) * 10_000.0
    if alm.ruin_probability > 0.05:
        stance = "BREACH / REBALANCE EQUITY WEIGHT DOWNWARD"
    elif alm.var_995_shortfall > 0.0:
        stance = "MONITOR / ADD DURATION IMMUNIZATION & TAIL HEDGE"
    else:
        stance = "SOLVENT / WELL-CAPITALIZED ACROSS 99.5% TAIL"
    return (
        f"CRO ESG & ALM Solvency Brief (Deterministic Offline Fallback) — {stance}\n"
        f"- NSS Sovereign Curve Fit: RMSE={nss.rmse_bps:.2f} bps (beta0={nss.params.beta0:.4f}, beta1={nss.params.beta1:+.4f}, slope≈{slope_bps:+.0f} bps).\n"
        f"- Stochastic ALM ({alm.n_scenarios} paths, {alm.horizon_years}Y, equity={alm.equity_weight:.0%}): "
        f"Mean Terminal Surplus=${alm.mean_terminal_surplus:,.0f}, Ruin Prob={alm.ruin_probability:.2%}.\n"
        f"- Tail Capital (Solvency II / LICAT style): 95% Shortfall VaR=${alm.var_95_shortfall:,.0f}, "
        f"99.5% Shortfall VaR=${alm.var_995_shortfall:,.0f}, 99.5% TVaR=${alm.tvar_995_shortfall:,.0f}.\n"
        f"- Action: Match fixed-income duration to liability cash flows and stress-test equity weight under stagflation."
    )


def generate_cro_esg_brief(
    nss: NSSCalibrationResult,
    alm: ALMResult,
    base_url: str = "http://localhost:1234/v1",
    model: str = "local-model",
    timeout: float = 15.0,
) -> CROESGReview:
    """Call local LM Studio OpenAI-compatible API for a CRO ALM memo, with offline fallback."""
    url = base_url.rstrip("/") + "/chat/completions"
    prompt = (
        "You are a Chief Risk Officer & Appointed Actuary reviewing an Economic Scenario Generator (ESG) "
        "and 20-year Life ALM solvency run. Give a concise 4-bullet solvency & hedging memo.\n"
        f"NSS Yield Curve RMSE: {nss.rmse_bps:.2f} bps (beta0={nss.params.beta0:.4f}, beta1={nss.params.beta1:+.4f})\n"
        f"Scenarios: {alm.n_scenarios}, Horizon: {alm.horizon_years}Y, Equity Weight: {alm.equity_weight:.1%}\n"
        f"Mean Terminal Surplus: ${alm.mean_terminal_surplus:,.0f}, Ruin Probability: {alm.ruin_probability:.2%}\n"
        f"99.5% Shortfall VaR: ${alm.var_995_shortfall:,.0f}, 99.5% TVaR: ${alm.tvar_995_shortfall:,.0f}"
    )
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a senior Life ALM Appointed Actuary & CRO."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 350,
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"].strip()
        return CROESGReview(source="lm_studio", model=data.get("model", model), brief=content)
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, OSError):
        return CROESGReview(source="offline_fallback", model="deterministic-actuary", brief=_offline_fallback(nss, alm))
