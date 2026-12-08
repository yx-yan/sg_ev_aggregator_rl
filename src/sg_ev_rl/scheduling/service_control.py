"""Benchmarks for the full-service environment (sim/service_env.py): rules, rolling MPC, perfect-foresight LP.

    B1_uncontrolled   charge at full power on arrival, no services (the peak tariff still applies)
    B2_rules          price-threshold charging (p = 0.9, as in the main results), V2G discharge when USEP is in
                      the top 5 % of its trailing week, full IL and regulation offers, minimum charging during
                      DR events; through the M2 safety layer
    MPC               per-EV rolling LP (scheduling/service_lp.py with every service) re-solved each step for the
                      EVs plugged in now, with forecast prices and the DECLARED departures; DR events of the
                      current day are known (announced day-ahead); IL calls and the regulation signal are not
    LP_perfect        one LP over the whole episode with realised prices, ACTUAL departures and the DR events;
                      it still does not know the IL calls or the regulation signal (expected deployment 0), so
                      its replay is an upper-bound reference, not a strict bound

Information set of the MPC = that of the RL agent, except that the MPC sees each EV's state while the agent sees
fleet aggregates.
"""
import time
from dataclasses import dataclass, replace

import numpy as np

from sg_ev_rl.forecast.prices import PriceForecast
from sg_ev_rl.scenarios.episodes import DT_H, STEPS_PER_DAY, Episode
from sg_ev_rl.sim.service_env import ServiceCore, ServiceEnvConfig, uncontrolled_profile

from .service_lp import ServiceConfig, solve_service_lp

FORECAST_COLS = ("usep_price", "reserve_price_CONRESA", "regulation_price")


def lp_config(cfg: ServiceEnvConfig, n_ports: int) -> ServiceConfig:
    return ServiceConfig(
        v2g=cfg.v2g, regulation=cfg.regulation, interruptible_load=cfg.il, eta_charge=cfg.eta_charge,
        eta_discharge=cfg.eta_discharge, deg_cost_sgd_per_kwh=cfg.deg_cost_sgd_per_kwh, soc_min=cfg.soc_min,
        soc_max=cfg.soc_max, activation_ratio=cfg.reg_energy_ratio, il_activation_h=cfg.il_activation_h,
        reg_makeup=True, il_reg_shared=True,
        peak_cap_kwh=cfg.peak_cap_kw_per_port * n_ports * DT_H if cfg.peak else None,
        peak_exceed_price_sgd_per_kwh=cfg.peak_price_sgd_per_kwh if cfg.peak else 0.0,
        dr_price_sgd_per_kwh=cfg.dr_price_sgd_per_kwh, dr_penalty_sgd_per_kwh=cfg.dr_penalty_sgd_per_kwh)


def uncontrolled_config(cfg: ServiceEnvConfig) -> ServiceEnvConfig:
    return replace(cfg, method="M2", v2g=False, il=False, regulation=False, dr=False)


def run_actions(ep: Episode, cfg: ServiceEnvConfig, policy) -> ServiceCore:
    core = ServiceCore(ep, cfg)
    while not core.done:
        core.step(*policy(core))
    return core


def b1_uncontrolled(ep: Episode, cfg: ServiceEnvConfig) -> ServiceCore:
    return run_actions(ep, uncontrolled_config(cfg), lambda core: (1.0, -1.0, -1.0, -1.0))


def b2_rules(ep: Episode, cfg: ServiceEnvConfig, p_charge: float = 0.9, p_v2g: float = 0.95) -> ServiceCore:
    def policy(core: ServiceCore):
        pct = core.ep.usep_pct_7d[core.t]
        cheap = np.isnan(pct) or pct <= p_charge
        dear = (not np.isnan(pct)) and pct >= p_v2g
        dr = core.dr_req[core.t] > 0
        return (1.0 if cheap and not dr else -1.0, 1.0 if (dear or dr) else -1.0, 1.0, 1.0)
    return run_actions(ep, replace(cfg, method="M2"), policy)


def lp_perfect(ep: Episode, cfg: ServiceEnvConfig) -> tuple[ServiceCore, object]:
    core = ServiceCore(ep, replace(cfg, method="M2"))
    # an early leaver can only get what fits in its actual stay; the rest stays unmet in the replay
    s = ep.sessions.copy()
    cap = ep.p_max * ep.avail.sum(axis=1) * DT_H
    s["need_kwh"] = np.minimum(s["need_kwh"].to_numpy(float), cfg.eta_charge * cap * (1 - 1e-9))
    if not cfg.v2g:
        s["v2g_capable"] = False
    res = solve_service_lp(replace(ep, sessions=s), lp_config(cfg, ep.n_ports), dr_base=core.base if cfg.dr else None,
                           dr_req=core.dr_req if cfg.dr else None)
    while not core.done:
        t = core.t
        core.step_plan(res.charge[:, t], res.discharge[:, t], res.il_kw[:, t], res.regulation_kw[:, t])
    return core, res


@dataclass
class MPCStats:
    solves: int = 0
    solve_s: float = 0.0
    max_evs: int = 0


class ServiceMPC:
    def __init__(self, forecast: PriceForecast, cfg: ServiceEnvConfig):
        self.forecast, self.cfg = forecast, replace(cfg, method="M2")
        self.name = f"MPC_{forecast.method}"
        self.stats = MPCStats()

    def plan(self, core: ServiceCore):
        ep, t, cfg = core.ep, core.t, self.cfg
        n = len(ep.sessions)
        x, d, q, r = (np.zeros(n) for _ in range(4))
        con = core.avail[:, t] > 0
        idx = np.flatnonzero(con & ((core.remaining > 1e-6) | (core.p_dis > 0)))
        if not len(idx):
            return x, d, q, r
        decl = ep.avail_declared if ep.avail_declared is not None else ep.avail
        last_decl = ep.n_steps - 1 - np.argmax(decl[idx, ::-1] > 0, axis=1)
        end = int(max(last_decl.max(), t)) + 1
        sub, base, req = self._sub_episode(core, idx, end, decl)
        lpc = lp_config(cfg, ep.n_ports)
        t0 = time.perf_counter()
        res = solve_service_lp(sub, lpc, dr_base=base if cfg.dr else None, dr_req=req if cfg.dr else None)
        self.stats.solves += 1
        self.stats.solve_s += time.perf_counter() - t0
        self.stats.max_evs = max(self.stats.max_evs, len(idx))
        x[idx], d[idx], q[idx], r[idx] = (res.charge[:, 0], res.discharge[:, 0], res.il_kw[:, 0],
                                          res.regulation_kw[:, 0])
        return x, d, q, r

    def _sub_episode(self, core: ServiceCore, idx, end, decl):
        ep, t, cfg = core.ep, core.t, self.cfg
        avail = decl[idx, t:end].copy()
        avail[:, 0] = core.avail[idx, t]  # plugged in now (the actual state)
        cap = ep.p_max[idx] * avail.sum(axis=1) * DT_H
        rem = core.remaining[idx]
        rem = np.where(core.p_dis[idx] > 0, rem, np.clip(rem, 0, None))
        need = np.minimum(rem, cfg.eta_charge * cap * (1 - 1e-9))  # an early leaver may have no way to finish
        # a V2G EV pushed above its target (regulation) keeps what it cannot discharge before leaving
        dcap = ep.sessions["p_discharge_max_kw"].to_numpy(float)[idx] * avail.sum(axis=1) * DT_H
        need = np.maximum(need, -dcap / cfg.eta_discharge * (1 - 1e-9))
        s = ep.sessions.iloc[idx].copy()
        batt = s["battery_kwh"].to_numpy(float)
        s["soc_floor"] = s["soc_arrival"]
        s["soc_arrival"] = core.level[idx] / batt
        s["need_kwh"] = need
        if not cfg.v2g:
            s["v2g_capable"] = False
        steps = ep.timestamps[t:end]
        prices = {}
        for col, real in (("usep_price", ep.usep), ("reserve_price_CONRESA", ep.contingency_reserve_price),
                          ("regulation_price", ep.regulation_price)):
            if self.forecast.method == "perfect":
                prices[col] = real[t:end]
            else:
                prices[col] = self.forecast.predict(col, steps[0], steps)
                prices[col][0] = real[t]
        sub = replace(ep, sessions=s.reset_index(drop=True), avail=avail, avail_declared=None, n_steps=end - t,
                      usep=prices["usep_price"], contingency_reserve_price=prices["reserve_price_CONRESA"],
                      regulation_price=prices["regulation_price"], timestamps=steps,
                      demand_gross_mw=ep.demand_gross_mw[t:end], usep_pct_7d=ep.usep_pct_7d[t:end])
        # DR: today's events are known; the baseline ahead is the sub-fleet's own uncontrolled load,
        # the current step uses the true baseline and request
        base = uncontrolled_profile(sub, cfg.eta_charge)
        day_end = min((t // STEPS_PER_DAY + 1) * STEPS_PER_DAY, end) - t
        known = np.zeros(end - t, bool)
        known[:day_end] = core.dr_event[t:t + day_end]
        req = np.where(known, cfg.dr_depth * base, 0.0)
        base[0], req[0] = core.base[t], core.dr_req[t]
        return sub, base, req


def run_mpc(ep: Episode, mpc: ServiceMPC) -> ServiceCore:
    core = ServiceCore(ep, mpc.cfg)
    while not core.done:
        core.step_plan(*mpc.plan(core))
    return core
