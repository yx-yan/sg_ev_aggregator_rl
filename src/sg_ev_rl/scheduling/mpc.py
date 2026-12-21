"""B4: rolling MPC for smart charging plus interruptible load (charge only).

At every 30-minute step the MPC re-solves the service LP (scheduling/service_lp.py, IL on) for the EVs
plugged in now, from their current state to their departures, with forecast prices
(forecast/prices.py), and applies only the first step. Information set, the same as the RL agent's:

    known      current step's USEP and contingency reserve price; each connected EV's remaining need,
               power limit and departure (the safety layer of the environment uses the same)
    forecast   all later prices
    unknown    future arrivals: the plan covers only EVs plugged in now

Two ways to apply the plan:

    aggregate  the plan's fleet energy for this step goes through FleetCore.step_energy, i.e. projection
               onto [E_min, E_max] and the least-laxity-first split, with all backable IL offered;
               the same action interface as the RL agent, so this is its direct optimisation rival
    per_ev     the plan's per-EV charge and IL offers are applied as they are (FleetCore.step_schedule)

V2G scenario (v2g=True, per_ev only, since the aggregate action is charge only): the LP may also discharge
V2G-capable EVs, with the degradation cost, efficiency and SoC bounds of the EnvConfig; V2G EVs whose
need is already met stay in the plan, since they can still trade.

The LP has no coupling between EVs (no fleet import cap), so with perfect prices the per-EV MPC
reproduces the perfect-foresight LP exactly (Bellman); tests/sim/test_mpc.py checks this.
With forecasts, future prices come from the market table, so episodes whose prices were rescaled
(episodes.scale_prices) are only consistent with the perfect method.
"""
import time
from dataclasses import dataclass, replace

import numpy as np

from sg_ev_rl.forecast.prices import PriceForecast
from sg_ev_rl.scenarios.episodes import DT_H, Episode
from sg_ev_rl.sim.fleet_env import TOL, EnvConfig, FleetCore

from .service_lp import ServiceConfig, solve_service_lp

CONTROLS = ("aggregate", "per_ev")


@dataclass
class LastPlan:
    """The most recent LP solve, kept so that a caller can read the whole plan, not only the applied first step."""

    idx: np.ndarray  # EV indices in the episode that were in the plan
    episode: Episode  # sub-episode that was solved (forecast prices in .usep and .contingency_reserve_price)
    charge: np.ndarray  # (len(idx), steps) planned grid energy, kWh


@dataclass
class MPCStats:
    solves: int = 0
    solve_s: float = 0.0
    max_evs: int = 0
    max_steps: int = 0


class RollingMPC:
    def __init__(self, forecast: PriceForecast, control: str = "aggregate", v2g: bool = False):
        if control not in CONTROLS:
            raise ValueError(f"unknown control {control!r}, expected one of {CONTROLS}")
        if v2g and control != "per_ev":
            raise ValueError("V2G needs per_ev control: the aggregate action is charge only")
        self.forecast, self.control, self.v2g = forecast, control, v2g
        self.name = f"B4_mpc_{forecast.method}_{control}" + ("_v2g" if v2g else "")
        self.stats = MPCStats()
        self.last_plan: LastPlan | None = None  # None until the first non-empty solve

    def plan(self, core: FleetCore) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-EV grid energy (kWh), IL offer (kW) and V2G discharge (kWh, grid side) for the current step."""
        ep, cfg = core.ep, core.cfg
        n = len(ep.sessions)
        x, q, d = np.zeros(n), np.zeros(n), np.zeros(n)
        active = core.remaining > TOL
        if self.v2g:
            active |= core.p_dis > 0
        idx = np.flatnonzero(core.connected() & active)
        if not len(idx):
            return x, q, d
        sub = self._sub_episode(core, idx)
        t0 = time.perf_counter()
        res = solve_service_lp(sub, ServiceConfig(
            interruptible_load=True, v2g=self.v2g, eta_charge=cfg.eta_charge, eta_discharge=cfg.eta_discharge,
            deg_cost_sgd_per_kwh=cfg.deg_cost_sgd_per_kwh, soc_min=cfg.soc_min, soc_max=cfg.soc_max,
            il_activation_h=cfg.il_activation_h))
        self.last_plan = LastPlan(idx, sub, res.charge)
        st = self.stats
        st.solves += 1
        st.solve_s += time.perf_counter() - t0
        st.max_evs, st.max_steps = max(st.max_evs, len(idx)), max(st.max_steps, sub.n_steps)
        x[idx], q[idx], d[idx] = res.charge[:, 0], res.il_kw[:, 0], res.discharge[:, 0]
        return x, q, d

    def _sub_episode(self, core: FleetCore, idx: np.ndarray) -> Episode:
        """The connected EVs from their current state to the last (believed) departure, with forecast prices."""
        ep, t, eta = core.ep, core.t, core.cfg.eta_charge
        avail = planning_avail(core, idx)
        end = t + avail.shape[1]
        cap = ep.p_max[idx] * avail.sum(axis=1) * DT_H
        remaining = np.clip(core.remaining[idx], 0, None)
        if self.v2g:
            # a V2G EV may be above its target now; the plan must still end at the target, not here
            remaining = core.remaining[idx]
        need = np.minimum(remaining, eta * cap * (1 - 1e-9))  # rounding must not make the target infeasible
        s = ep.sessions.iloc[idx].copy()
        if ep.avail_after_plan is not None:
            s = s.drop(columns=["departure_ts", "truncated"], errors="ignore")
        batt = s["battery_kwh"].to_numpy(float)
        level = core.target[idx] - core.remaining[idx]
        if "soc_floor" not in s:
            s["soc_floor"] = s["soc_arrival"]
        s["soc_arrival"] = level / batt
        s["need_kwh"] = need
        steps = ep.timestamps[t:end]
        if self.forecast.method == "perfect":
            usep, conres = ep.usep[t:end], ep.contingency_reserve_price[t:end]
        else:
            usep = self.forecast.predict("usep_price", steps[0], steps)
            conres = self.forecast.predict("reserve_price_CONRESA", steps[0], steps)
            usep[0], conres[0] = ep.usep[t], ep.contingency_reserve_price[t]
        return replace(ep, sessions=s.reset_index(drop=True), avail=avail, avail_after_plan=None,
                       n_steps=end - t, usep=usep,
                       contingency_reserve_price=conres, timestamps=steps,
                       regulation_price=ep.regulation_price[t:end], demand_gross_mw=ep.demand_gross_mw[t:end],
                       usep_pct_7d=ep.usep_pct_7d[t:end])


def planning_avail(core: FleetCore, idx: np.ndarray) -> np.ndarray:
    """Availability of EVs `idx` from now to their last departure, as the controller sees it.

    With actual departures (Episode.avail_after_plan None) this is the episode's availability. Otherwise the
    current step runs from the observed arrival (or step start) to the step end. Lay out the believed time
    left after it (FleetCore.avail_after) as full steps followed by one partial step.
    """
    t, T = core.t, core.ep.n_steps
    if core.ep.avail_after_plan is None:
        return core.avail[idx, t:int(core.last[idx].max()) + 1]
    after = np.clip(core.avail_after[idx, t], 0, T - 1 - t)
    width = 1 + int(np.ceil(after.max() - 1e-9))
    k = np.arange(width - 1)[None, :]
    rows = np.clip(after[:, None] - k, 0.0, 1.0)
    return np.concatenate([core.avail_now[idx, t][:, None], rows], axis=1)


def run_mpc(ep: Episode, mpc: RollingMPC, cfg: EnvConfig = EnvConfig(), seed: int | None = None) -> FleetCore:
    core = FleetCore(ep, cfg, seed)
    while not core.done:
        x, q, d = mpc.plan(core)
        if mpc.control == "per_ev":
            core.step_schedule(x, q, d if mpc.v2g else None)
        else:
            core.step_energy(float(x.sum()), il_share=1.0)
    return core
