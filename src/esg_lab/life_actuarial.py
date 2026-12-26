"""Life actuarial contingencies (Gompertz-Makeham) and stochastic ALM solvency testing."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .short_rate import ESGScenarios


@dataclass(frozen=True)
class GompertzMakehamParams:
    """Gompertz-Makeham force of mortality: mu(x) = A + B * c^x."""

    a: float = 0.00022
    b: float = 2.7e-6
    c: float = 1.124
    omega: int = 115


class LifeActuarialModel:
    """Actuarial life table, commutation functions, and net premium calculator."""

    def __init__(
        self,
        mortality: GompertzMakehamParams | None = None,
        interest_rate: float = 0.04,
    ) -> None:
        self.mortality = mortality or GompertzMakehamParams()
        self.i = interest_rate
        self.v = 1.0 / (1.0 + interest_rate)
        self.d = interest_rate / (1.0 + interest_rate)

        omega = self.mortality.omega
        self.lx: list[float] = [0.0] * (omega + 1)
        self.lx[0] = 100_000.0
        for x in range(omega):
            px = self.survival_prob(x, 1.0)
            self.lx[x + 1] = self.lx[x] * px
        self.lx[omega] = 0.0

        self.dx: list[float] = [self.lx[x] - self.lx[x + 1] for x in range(omega)]
        self.D: list[float] = [self.lx[x] * (self.v ** x) for x in range(omega + 1)]
        self.C: list[float] = [self.dx[x] * (self.v ** (x + 1)) for x in range(omega)]

        self.N: list[float] = [0.0] * (omega + 1)
        self.M: list[float] = [0.0] * (omega + 1)
        acc_n = 0.0
        acc_m = 0.0
        for x in range(omega - 1, -1, -1):
            acc_n += self.D[x]
            acc_m += self.C[x]
            self.N[x] = acc_n
            self.M[x] = acc_m

    def survival_prob(self, age: int, t: float) -> float:
        """Exact survival probability _t p_x under Gompertz-Makeham."""
        a, b, c = self.mortality.a, self.mortality.b, self.mortality.c
        ln_c = math.log(c)
        cum_haz = a * t + (b / ln_c) * (c ** age) * ((c ** t) - 1.0)
        return math.exp(-cum_haz)

    def whole_life_insurance(self, age: int) -> float:
        """Net single premium A_x for $1 whole life insurance payable at end of year of death."""
        return self.M[age] / self.D[age]

    def term_insurance(self, age: int, term: int) -> float:
        """Net single premium A^1_{x:n} for $1 n-year term insurance."""
        end = min(age + term, self.mortality.omega)
        return (self.M[age] - self.M[end]) / self.D[age]

    def pure_endowment(self, age: int, term: int) -> float:
        """Pure endowment _n E_x = v^n * _n p_x."""
        end = min(age + term, self.mortality.omega)
        return self.D[end] / self.D[age]

    def endowment_insurance(self, age: int, term: int) -> float:
        """Net single premium A_{x:n} = A^1_{x:n} + _n E_x."""
        return self.term_insurance(age, term) + self.pure_endowment(age, term)

    def life_annuity_due(self, age: int, term: int | None = None) -> float:
        """Actuarial present value of $1/year life annuity-due (whole life or temporary)."""
        if term is None:
            return self.N[age] / self.D[age]
        end = min(age + term, self.mortality.omega)
        return (self.N[age] - self.N[end]) / self.D[age]

    def net_level_premium_whole_life(self, age: int) -> float:
        """Annual net level premium P_x = A_x / a_ddot_x."""
        return self.whole_life_insurance(age) / self.life_annuity_due(age)


@dataclass
class ALMResult:
    """Stochastic Asset-Liability Management (ALM) solvency stress-test summary."""

    n_scenarios: int
    horizon_years: int
    initial_assets: float
    equity_weight: float
    mean_terminal_surplus: float
    ruin_probability: float
    var_95_shortfall: float
    var_995_shortfall: float
    tvar_995_shortfall: float
    terminal_surpluses: list[float]


def simulate_alm_solvency(
    esg: ESGScenarios,
    life_model: LifeActuarialModel,
    cohort_age: int = 45,
    n_policies: int = 1000,
    face_amount: float = 100_000.0,
    initial_surplus_ratio: float = 0.15,
    equity_weight: float = 0.35,
) -> ALMResult:
    """Simulate a life insurer's asset-liability surplus over ESG scenarios."""
    horizon = int(round(esg.times[-1]))
    steps_per_year = (len(esg.times) - 1) // horizon

    # Initial reserve = PV of future benefits - PV of future premiums (at issue = 0, so seed with reserve + surplus)
    ann_premium = life_model.net_level_premium_whole_life(cohort_age) * face_amount
    single_prem_ref = life_model.term_insurance(cohort_age, horizon) * face_amount * n_policies
    initial_assets = single_prem_ref * (1.0 + initial_surplus_ratio)

    # Expected annual cohort survival and death cash flows
    alive_start = [
        n_policies * (life_model.lx[cohort_age + y] / life_model.lx[cohort_age])
        for y in range(horizon + 1)
    ]
    expected_deaths = [alive_start[y] - alive_start[y + 1] for y in range(horizon)]

    terminal_surpluses: list[float] = []
    ruined_count = 0

    for s_idx in range(len(esg.short_rates)):
        assets = initial_assets
        r_path = esg.short_rates[s_idx]
        eq_path = esg.equity_index[s_idx]
        ruined = False

        for y in range(horizon):
            t0 = y * steps_per_year
            t1 = (y + 1) * steps_per_year
            # Collect beginning-of-year premiums
            assets += alive_start[y] * ann_premium

            # Portfolio return: (1 - w) in short-rate bonds + w in equity index
            avg_r = 0.5 * (r_path[t0] + r_path[t1])
            bond_ret = math.exp(avg_r) - 1.0
            eq_ret = (eq_path[t1] / eq_path[t0]) - 1.0
            port_ret = (1.0 - equity_weight) * bond_ret + equity_weight * eq_ret
            assets *= 1.0 + port_ret

            # Pay end-of-year death claims
            assets -= expected_deaths[y] * face_amount
            if assets < 0.0:
                ruined = True

        if ruined:
            ruined_count += 1
        terminal_surpluses.append(assets)

    # Shortfall = max(0, -surplus) or negative surplus distribution for capital sizing
    losses = sorted(-x for x in terminal_surpluses)

    def _q(arr: list[float], q: float) -> float:
        pos = q * (len(arr) - 1)
        lo = int(math.floor(pos))
        hi = min(len(arr) - 1, lo + 1)
        return arr[lo] * (1.0 - (pos - lo)) + arr[hi] * (pos - lo)

    idx_995 = min(len(losses) - 1, int(math.floor(0.995 * len(losses))))
    tvar_995 = sum(losses[idx_995:]) / len(losses[idx_995:])

    return ALMResult(
        n_scenarios=len(terminal_surpluses),
        horizon_years=horizon,
        initial_assets=initial_assets,
        equity_weight=equity_weight,
        mean_terminal_surplus=sum(terminal_surpluses) / len(terminal_surpluses),
        ruin_probability=ruined_count / len(terminal_surpluses),
        var_95_shortfall=max(0.0, _q(losses, 0.95)),
        var_995_shortfall=max(0.0, _q(losses, 0.995)),
        tvar_995_shortfall=max(0.0, tvar_995),
        terminal_surpluses=terminal_surpluses,
    )
