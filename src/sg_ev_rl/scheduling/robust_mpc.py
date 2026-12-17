"""Spike-robust rolling MPC (reports/11_robust_mpc): leave margin for USEP spikes instead of forecasting them.

Both controllers re-plan every 30 minutes for the EVs plugged in now and apply only the first step, through the same
aggregate interface as scheduling/mpc.py and scheduling/scenario_mpc.py (whose LP they extend).

    CVaRMPC     K price scenarios from the quantile forecast, with historical spike events overlaid
                (forecast/spike_scenarios.py), and the objective (1 - lam) E[C] + lam CVaR_alpha[C].
                lam = 0 and rate_scale = 0 is ScenarioMPC.
    BudgetMPC   the quantile median as nominal USEP, each later price allowed to rise by delta_t = q_hi_t - median_t,
                with at most `gamma` half-hours at the full rise (Bertsimas-Sim budget; one LP, no scenarios).
                gamma = 0 is the qr_median MPC.

The step-0 prices are the known ones in every scenario / the nominal path. Later prices use only data up to `now`
(the quantile model is fitted before the evaluation period; the spike pool before `fit_end`).
"""
import numpy as np

from sg_ev_rl.forecast.quantile import TAUS, QuantileForecast
from sg_ev_rl.forecast.spike_scenarios import WEEK, SpikePool
from sg_ev_rl.scenarios.episodes import Episode
from sg_ev_rl.sim.fleet_env import FleetCore

from .scenario_mpc import ScenarioMPC

Q_HI = {"q90": TAUS.index(0.9), "q98": TAUS.index(0.98)}


class CVaRMPC(ScenarioMPC):
    def __init__(self, forecast: QuantileForecast, pool: SpikePool | None, n_scenarios: int = 8, lam: float = 0.5,
                 alpha: float = 0.75, rate_scale: float = 1.0, seed: int = 0):
        super().__init__(forecast, n_scenarios, seed)
        if rate_scale > 0 and pool is None:
            raise ValueError("a spike pool is needed when rate_scale > 0")
        self.pool, self.lam, self.alpha, self.rate_scale = pool, lam, alpha, rate_scale
        self.name = f"B5_cvar_{cvar_tag(lam, alpha, rate_scale)}_aggregate"

    def _scenarios(self, core: FleetCore, sub: Episode):
        usep, conres, _ = super()._scenarios(core, sub)
        if self.rate_scale > 0:
            steps = sub.timestamps
            n0 = int(self.forecast._pos([steps[0]])[0])
            level = float(np.median(self.forecast.y["usep_price"][max(n0 - WEEK + 1, 0):n0 + 1]))
            slots = np.asarray(steps.hour * 2 + steps.minute // 30)
            rng = np.random.default_rng([self.seed, 1, int(steps[0].value % 2**31)])
            usep = self.pool.overlay(usep, slots, level, rng, self.rate_scale)
        return usep, conres, ({"cvar": (self.lam, self.alpha)} if self.lam > 0 else {})


class BudgetMPC(ScenarioMPC):
    def __init__(self, forecast: QuantileForecast, gamma: float = 4.0, q_hi: str = "q98", seed: int = 0):
        super().__init__(forecast, 1, seed)
        if q_hi not in Q_HI:
            raise ValueError(f"q_hi must be one of {sorted(Q_HI)}")
        self.gamma, self.q_hi = gamma, q_hi
        self.name = f"B5_budget_{budget_tag(gamma, q_hi)}_aggregate"

    def _scenarios(self, core: FleetCore, sub: Episode):
        steps = sub.timestamps
        q = self.forecast.quantiles("usep_price", steps[0], steps)
        delta = np.maximum(q[:, Q_HI[self.q_hi]] - sub.usep, 0.0)
        delta[0] = 0.0
        # sub.usep / sub.contingency_reserve_price are the qr_median forecasts with the known first step
        return (sub.usep[None, :].copy(), sub.contingency_reserve_price[None, :].copy(),
                {"budget": (self.gamma, delta)} if self.gamma > 0 else {})


def cvar_tag(lam: float, alpha: float, rate_scale: float) -> str:
    return f"lam{lam:g}_a{alpha:g}_sp{rate_scale:g}"


def budget_tag(gamma: float, q_hi: str) -> str:
    return f"g{gamma:g}_{q_hi}"
