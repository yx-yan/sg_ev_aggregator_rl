"""Scenario MPC: rolling re-plan on the expected cost over K sampled USEP / reserve price scenarios.

At every 30-minute step the plan for the EVs plugged in now is the solution of a two-stage stochastic LP
(charge only + interruptible load, like scheduling/mpc.py):

    min  (1/K) sum_k [ sum_it usep_kt/1000 c_ikt - conres_kt/1000 dt q_ikt ]
    s.t. the constraints of scheduling/service_lp.py (battery balance, bounds, IL make-up) in every scenario,
         c_ik0 = c_i0 and q_ik0 = q_i0 for all k           (the first step is shared: it is what is applied)

Prices from step 1 on come from a probabilistic forecast (forecast/quantile.py); step 0 is the known price.
After the first step every scenario may re-plan freely, i.e. it knows its own prices (recourse). So the
plan is optimistic about how well later decisions can adapt, which is the usual two-stage approximation;
the MPC re-solves at the next step with the next price known. With one scenario, or K identical ones,
the LP is the deterministic one of mpc.py (tests/sim/test_scenario_mpc.py checks this).

Information set, ways of applying the plan and V2G: as in scheduling/mpc.py (aggregate action only).
"""
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from sg_ev_rl.forecast.quantile import QuantileForecast
from sg_ev_rl.scenarios.episodes import DT_H, Episode
from sg_ev_rl.sim.fleet_env import TOL, FleetCore

from .mpc import RollingMPC
from .service_lp import ServiceConfig


@dataclass
class ScenarioPlan:
    charge0: np.ndarray  # (n_sessions,) kWh in step 0, shared by all scenarios
    il0: np.ndarray  # (n_sessions,) kW
    expected_cost: float
    n_vars: int


def solve_scenario_lp(ep: Episode, usep: np.ndarray, conres: np.ndarray, cfg: ServiceConfig) -> ScenarioPlan:
    """Expected-cost LP over K scenarios, first-step charge and IL offer shared. `ep` is a sub-episode in which
    every session is plugged in at step 0; usep, conres are (K, n_steps) in S$/MWh."""
    K = usep.shape[0]
    s = ep.sessions
    i_idx, t_idx = np.nonzero(ep.avail > 0)
    n = len(i_idx)
    a = ep.avail[i_idx, t_idx]
    batt = s["battery_kwh"].to_numpy(float)
    l0 = s["soc_arrival"].to_numpy(float) * batt
    target = l0 + ep.need_kwh
    floor = s["soc_floor"].to_numpy(float) * batt if "soc_floor" in s else l0
    pref = s["soc_min_pref"].to_numpy(float) if "soc_min_pref" in s else np.full(len(s), cfg.soc_min)
    lmin = np.minimum(pref * batt, floor)[i_idx]
    lmax = np.maximum(cfg.soc_max * batt, target)[i_idx]
    first = np.r_[True, i_idx[1:] != i_idx[:-1]]
    last = np.r_[i_idx[1:] != i_idx[:-1], True]
    p_max = ep.p_max[i_idx]
    step0 = t_idx == 0
    if step0.sum() != len(s):
        raise ValueError("every session must be plugged in at the first step of the sub-episode")

    avail_after = np.cumsum(ep.avail[:, ::-1], axis=1)[:, ::-1] - ep.avail
    cap_after = p_max * avail_after[i_idx, t_idx] * DT_H

    # columns: block k = [c (n), q (n), l (n)]; the step-0 c and q of scenarios k > 0 are the columns of scenario 0
    j = np.arange(n)
    colmap = np.arange(3 * n * K)
    for k in range(1, K):
        colmap[k * 3 * n + j[step0]] = j[step0]
        colmap[k * 3 * n + n + j[step0]] = n + j[step0]
    nv = 3 * n * K

    cost = np.zeros(nv)
    ub = np.full(nv, np.inf)
    lb = np.zeros(nv)
    rows, cols, vals, rhs_ub, rows_e, cols_e, vals_e, rhs_e = [], [], [], [], [], [], [], []
    n_ub = n_eq = 0
    prev = np.flatnonzero(~first)
    for k in range(K):
        off = k * 3 * n
        c, q, lcol = off + j, off + n + j, off + 2 * n + j
        np.add.at(cost, colmap[c], usep[k, t_idx] / 1000 / K)
        np.add.at(cost, colmap[q], -conres[k, t_idx] / 1000 * DT_H / K)
        ub[colmap[c]] = p_max * a * DT_H
        lb[lcol], ub[lcol] = lmin, lmax
        end = lcol[last]
        lb[end], ub[end] = target[i_idx[last]], target[i_idx[last]]
        # balance: l_t - l_{t-1} - eta c = l0 on the first step, 0 after
        rows_e += [n_eq + j, n_eq + j, n_eq + prev, ]
        cols_e += [lcol, c, lcol[prev] - 1]
        vals_e += [np.ones(n), np.full(n, -cfg.eta_charge), -np.ones(len(prev))]
        rhs_e.append(np.where(first, l0[i_idx], 0.0))
        n_eq += n
        # IL: q dt <= c ;  -l / eta + T_act q <= cap_after - target / eta
        rows += [n_ub + j, n_ub + j, n_ub + n + j, n_ub + n + j]
        cols += [q, c, lcol, q]
        vals += [np.full(n, DT_H), -np.ones(n), np.full(n, -1 / cfg.eta_charge), np.full(n, cfg.il_activation_h)]
        rhs_ub += [np.zeros(n), cap_after - target[i_idx] / cfg.eta_charge]
        n_ub += 2 * n
    # orphan columns (shared step-0 copies) are fixed at 0 so that the solver ignores them
    used = np.zeros(nv, bool)
    used[colmap] = True
    lb[~used], ub[~used] = 0.0, 0.0

    def mat(r, c_, v, n_rows):
        c_ = colmap[np.concatenate(c_)]
        return coo_matrix((np.concatenate(v), (np.concatenate(r), c_)), shape=(n_rows, nv)).tocsr()

    res = linprog(cost, A_ub=mat(rows, cols, vals, n_ub), b_ub=np.concatenate(rhs_ub),
                  A_eq=mat(rows_e, cols_e, vals_e, n_eq), b_eq=np.concatenate(rhs_e),
                  bounds=np.column_stack([lb, ub]), method="highs")
    if res.status != 0:
        raise RuntimeError(f"scenario LP failed: {res.message}")
    x = res.x
    order = i_idx[step0]  # sessions in the order of the step-0 entries (row-major: ascending)
    charge0, il0 = np.zeros(len(s)), np.zeros(len(s))
    charge0[order] = x[j[step0]]
    il0[order] = x[n + j[step0]]
    return ScenarioPlan(charge0, il0, float(res.fun), nv)


class ScenarioMPC(RollingMPC):
    """Rolling MPC on the expected cost over `n_scenarios` price scenarios (aggregate action)."""

    def __init__(self, forecast: QuantileForecast, n_scenarios: int = 8, seed: int = 0):
        super().__init__(forecast, "aggregate")
        self.n_scenarios, self.seed = n_scenarios, seed
        self.name = f"B4_mpc_scen{n_scenarios}_aggregate"

    def plan(self, core: FleetCore):
        ep, t, cfg = core.ep, core.t, core.cfg
        n = len(ep.sessions)
        x, q, d = np.zeros(n), np.zeros(n), np.zeros(n)
        idx = np.flatnonzero((core.avail[:, t] > 0) & (core.remaining > TOL))
        if not len(idx):
            return x, q, d
        end = int(core.last[idx].max()) + 1
        sub = self._sub_episode(core, idx, end)
        steps = sub.timestamps
        rng = np.random.default_rng([self.seed, int(steps[0].value % 2**31)])
        scen = self.forecast.sample(steps[0], steps, self.n_scenarios, rng)
        usep, conres = scen["usep_price"], scen["reserve_price_CONRESA"]
        usep[:, 0], conres[:, 0] = ep.usep[t], ep.contingency_reserve_price[t]
        t0 = time.perf_counter()
        res = solve_scenario_lp(sub, usep, conres, ServiceConfig(
            interruptible_load=True, eta_charge=cfg.eta_charge, il_activation_h=cfg.il_activation_h,
            soc_min=cfg.soc_min, soc_max=cfg.soc_max))
        st = self.stats
        st.solves += 1
        st.solve_s += time.perf_counter() - t0
        st.max_evs, st.max_steps = max(st.max_evs, len(idx)), max(st.max_steps, end - t)
        x[idx], q[idx] = res.charge0, res.il0
        return x, q, d
