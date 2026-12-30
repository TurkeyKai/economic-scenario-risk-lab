"""CLI entrypoint for Economic Scenario Generator & Life ALM Lab."""

from __future__ import annotations

import argparse
from typing import Sequence

from .life_actuarial import LifeActuarialModel, simulate_alm_solvency
from .lm_studio import generate_cro_esg_brief
from .report import generate_html_report
from .short_rate import CIRParams, VasicekParams, cir_zcb_price, simulate_correlated_esg, vasicek_zcb_price
from .yield_curve import calibrate_nss


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="esg-lab",
        description="Economic Scenario Generator (ESG), Yield Curve & Life ALM Solvency CLI.",
    )
    parser.add_argument("--scenarios", type=int, default=1000)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--equity-weight", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", type=str, default=None)
    parser.add_argument("--lm-studio", action="store_true", help="Generate CRO ALM brief via local LM Studio")
    parser.add_argument("--lm-studio-url", default="http://localhost:1234/v1")
    parser.add_argument("--model", default="local-model")
    args = parser.parse_args(argv)

    # Illustrative sovereign spot yield curve (0.25y to 30y)
    maturities = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0]
    market_yields = [0.0435, 0.0430, 0.0418, 0.0405, 0.0402, 0.0410, 0.0422, 0.0438, 0.0462, 0.0458]
    nss = calibrate_nss(maturities, market_yields)

    vas = VasicekParams(r0=0.043, a=0.25, b=0.042, sigma=0.012)
    cir = CIRParams(r0=0.043, a=0.25, b=0.042, sigma=0.06)
    esg = simulate_correlated_esg(
        vas,
        equity_drift=0.075,
        equity_vol=0.16,
        correlation=-0.25,
        horizon_years=args.horizon,
        steps_per_year=4,
        n_scenarios=args.scenarios,
        seed=args.seed,
    )

    life = LifeActuarialModel(interest_rate=0.04)
    alm = simulate_alm_solvency(esg, life, cohort_age=45, equity_weight=args.equity_weight)

    print("=== Nelson-Siegel-Svensson Yield Curve ===")
    print(f"RMSE = {nss.rmse_bps:.2f} bps | beta0={nss.params.beta0:.4f}, beta1={nss.params.beta1:+.4f}, tau1={nss.params.tau1:.2f}, tau2={nss.params.tau2:.2f}")
    print(f"10Y ZCB Prices    : Vasicek={vasicek_zcb_price(10.0, vas):.6f} | CIR={cir_zcb_price(10.0, cir):.6f} (Feller={cir.feller_satisfied})")
    print(f"Life (Age 45, 4%) : A_45={life.whole_life_insurance(45):.5f} | a_ddot_45={life.life_annuity_due(45):.4f} | P_45={life.net_level_premium_whole_life(45):.5f}")
    print(
        f"ALM ({args.scenarios} sims) : Mean Surplus=${alm.mean_terminal_surplus:,.0f} | "
        f"Ruin Prob={alm.ruin_probability:.2%} | 99.5% Shortfall VaR=${alm.var_995_shortfall:,.0f}"
    )

    if args.lm_studio:
        review = generate_cro_esg_brief(nss, alm, base_url=args.lm_studio_url, model=args.model)
        print(f"\n[{review.source} | {review.model}]\n{review.brief}")

    if args.report:
        generate_html_report(nss, esg, alm, output_path=args.report)
        print(f"Saved HTML report to {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
