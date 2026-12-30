"""Unit tests for Economic Scenario Generator & Life ALM Lab."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from esg_lab import (
    CIRParams,
    LifeActuarialModel,
    VasicekParams,
    calibrate_nss,
    cir_zcb_price,
    generate_cro_esg_brief,
    generate_html_report,
    nss_discount_factor,
    simulate_alm_solvency,
    simulate_correlated_esg,
    vasicek_zcb_price,
)
from esg_lab.cli import main as cli_main


class TestESGLab(unittest.TestCase):
    def test_nss_yield_curve_fit(self) -> None:
        maturities = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0]
        market = [0.0435, 0.0430, 0.0418, 0.0405, 0.0402, 0.0410, 0.0422, 0.0438, 0.0462, 0.0458]
        cal = calibrate_nss(maturities, market)
        self.assertLess(cal.rmse_bps, 5.0)
        self.assertLess(nss_discount_factor(10.0, cal.params), nss_discount_factor(1.0, cal.params))

    def test_vasicek_zcb_vs_monte_carlo(self) -> None:
        vas = VasicekParams(r0=0.04, a=0.3, b=0.045, sigma=0.01)
        exact = vasicek_zcb_price(5.0, vas)
        esg = simulate_correlated_esg(vas, horizon_years=5, steps_per_year=12, n_scenarios=1500, seed=99)
        mc_dfs = [path[-1] for path in esg.discount_factors]
        mc_mean = sum(mc_dfs) / len(mc_dfs)
        mc_se = math.sqrt(sum((x - mc_mean) ** 2 for x in mc_dfs) / (len(mc_dfs) * (len(mc_dfs) - 1)))
        self.assertLess(abs(exact - mc_mean), 3.0 * mc_se + 1e-3)

    def test_cir_feller_and_monotonicity(self) -> None:
        cir = CIRParams(r0=0.04, a=0.3, b=0.04, sigma=0.05)
        self.assertTrue(cir.feller_satisfied)
        p1 = cir_zcb_price(1.0, cir)
        p10 = cir_zcb_price(10.0, cir)
        self.assertGreater(p1, p10)
        self.assertGreater(p10, 0.0)

    def test_life_actuarial_fundamental_identities(self) -> None:
        life = LifeActuarialModel(interest_rate=0.045)
        for age in (25, 45, 65):
            a_x = life.whole_life_insurance(age)
            a_ddot_x = life.life_annuity_due(age)
            # Fundamental actuarial identity: A_x = 1 - d * a_ddot_x
            self.assertAlmostEqual(a_x, 1.0 - life.d * a_ddot_x, places=10)

            # Endowment decomposition: A_{x:n} = A^1_{x:n} + _n E_x
            endow = life.endowment_insurance(age, 20)
            term = life.term_insurance(age, 20)
            pure = life.pure_endowment(age, 20)
            self.assertAlmostEqual(endow, term + pure, places=12)

    def test_alm_simulation_and_html_report(self) -> None:
        maturities = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
        market = [0.043, 0.042, 0.041, 0.041, 0.044, 0.046]
        nss = calibrate_nss(maturities, market)
        vas = VasicekParams(r0=0.043, a=0.25, b=0.042, sigma=0.012)
        esg = simulate_correlated_esg(vas, horizon_years=10, steps_per_year=4, n_scenarios=300, seed=11)
        life = LifeActuarialModel(interest_rate=0.04)
        alm = simulate_alm_solvency(esg, life, cohort_age=45, equity_weight=0.35)

        self.assertEqual(alm.n_scenarios, 300)
        self.assertGreaterEqual(alm.ruin_probability, 0.0)
        self.assertLessEqual(alm.ruin_probability, 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "esg_report.html"
            html_doc = generate_html_report(nss, esg, alm, output_path=out)
            self.assertTrue(out.exists())
            self.assertIn("<svg", html_doc)

    def test_zcb_maturity_boundaries_and_annuity_monotonicity(self) -> None:
        vas = VasicekParams(r0=0.04, a=0.3, b=0.045, sigma=0.01)
        cir = CIRParams(r0=0.04, a=0.3, b=0.045, sigma=0.05)
        self.assertAlmostEqual(vasicek_zcb_price(0.0, vas), 1.0, places=10)
        self.assertAlmostEqual(cir_zcb_price(0.0, cir), 1.0, places=10)

        life_low_i = LifeActuarialModel(interest_rate=0.03)
        life_high_i = LifeActuarialModel(interest_rate=0.06)
        self.assertGreater(life_low_i.life_annuity_due(40), life_high_i.life_annuity_due(40))
        self.assertGreater(life_low_i.life_annuity_due(30), life_low_i.life_annuity_due(60))

    def test_lm_studio_cro_brief_live_mock(self) -> None:
        nss = calibrate_nss([0.5, 1.0, 2.0, 5.0, 10.0, 20.0], [0.043, 0.042, 0.041, 0.041, 0.044, 0.046])
        esg = simulate_correlated_esg(VasicekParams(r0=0.043, a=0.25, b=0.042, sigma=0.012), horizon_years=5, steps_per_year=4, n_scenarios=100, seed=7)
        alm = simulate_alm_solvency(esg, LifeActuarialModel(interest_rate=0.04), cohort_age=45)
        fake_resp = MagicMock()
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.read.return_value = json.dumps(
            {"model": "qwen2.5-14b-instruct", "choices": [{"message": {"content": "CRO ALM memo: maintain duration match."}}]}
        ).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=fake_resp):
            review = generate_cro_esg_brief(nss, alm, base_url="http://localhost:1234/v1")
        self.assertEqual(review.source, "lm_studio")
        self.assertIn("duration match", review.brief)

    def test_lm_studio_cro_brief_offline_fallback(self) -> None:
        nss = calibrate_nss([0.5, 1.0, 2.0, 5.0, 10.0, 20.0], [0.043, 0.042, 0.041, 0.041, 0.044, 0.046])
        esg = simulate_correlated_esg(VasicekParams(r0=0.043, a=0.25, b=0.042, sigma=0.012), horizon_years=5, steps_per_year=4, n_scenarios=100, seed=7)
        alm = simulate_alm_solvency(esg, LifeActuarialModel(interest_rate=0.04), cohort_age=45)
        with patch("urllib.request.urlopen", side_effect=OSError("offline")):
            review = generate_cro_esg_brief(nss, alm, base_url="http://127.0.0.1:9/v1")
        self.assertEqual(review.source, "offline_fallback")
        self.assertIn("CRO ESG & ALM Solvency Brief", review.brief)

    def test_cli_with_lm_studio_flag(self) -> None:
        with patch("urllib.request.urlopen", side_effect=OSError("offline")):
            rc = cli_main(["--scenarios", "120", "--horizon", "5", "--lm-studio"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
