"""Copper-plate fleet environment on the half-hourly market grid (charge only, V2G for per-EV schedules).

FleetCore holds the physics and settlement; every controller goes through it:
rule baselines and LP replay call `step_energy` / `step_schedule` directly, the RL agent
uses the Gymnasium wrapper FleetEnv. One step = one 30-minute settlement period.

Physics per EV: battery need e_i decreases by eta * x_i, where x_i is grid energy drawn in
the step, 0 <= x_i <= p_max_i * avail_i,t * dt. Unmet energy is counted when an EV leaves
(its last step with availability). Energy cost = USEP * sum_i x_i.

Interruptible load (IL, contingency reserve; see reports/2_env_services/2026-11-11_sg_service_eligibility.md):
after dispatch, each EV can offer up to

    q_max_i = min(x_i / dt, (cap_after_i - e_after_i / eta) / T_act)

kW, i.e. no more than it is drawing, and only what it could make up before departure after an
activation of T_act hours (the same bound as in scheduling/service_lp.py). The fleet offers a share
of sum q_max_i and is paid CONRESA * offer * dt. Activations are rare and not in the data; they are
drawn with an assumed probability per step (0 by default) and cut each EV's charging by its offer.

V2G (scenario, scheduled controllers only): `step_schedule` also takes a per-EV discharge d_i (grid side,
kWh), 0 <= d_i <= p_dis_i * avail_i,t * dt for V2G-capable EVs. The battery level
l_i = l_arrival_i + need_i - e_i then moves by eta_c x_i - d_i / eta_d and must stay inside
[min(soc_min B, l_arrival), max(soc_max B, target)], the same bounds as scheduling/service_lp.py.
Energy cost = USEP * sum_i (x_i - d_i). Battery degradation is charged on the energy taken out of the
battery for V2G, deg_cost * d_i / eta_d (a throughput cost; charging the driver's own need is not counted).
The Gym wrapper (RL agent) stays charge only.
"""
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
import pandas as pd

from sg_ev_rl.dispatch.llf import Envelope, dispatch, envelope
from sg_ev_rl.scenarios.episodes import DT_H, Episode

LAXITY_BINS_H = np.array([0, 1, 2, 4, 8, np.inf])
TOL = 1e-6
OBS_CLIP = 10.0  # observations are scaled to O(1); USEP spikes are clipped here


@dataclass(frozen=True)
class EnvConfig:
    eta_charge: float = 0.92  # must not exceed the generator's eta_charge, or targets may be infeasible
    unmet_penalty_sgd_per_kwh: float = 1.0  # ASSUMPTION; reward only, not part of energy cost
    reward_scale_sgd: float = 10.0  # rewards are divided by this to stay near unit range
    safety_layer: bool = True  # project setpoints onto [E_min, E_max] (method M2); False = penalty only (M1)
    dispatch_priority: str = "llf"  # or "ratio", see dispatch.llf
    il_activation_h: float = 0.5  # IL activation an EV must be able to make up (EMA plans 30 min)
    il_activation_prob: float = 0.0  # ASSUMPTION: chance that an IL offer is activated in a step
    action_mode: str = "absolute"  # "absolute": P = u * fleet_kw; "envelope": u spans [E_min, E_max] of the step
    relative_prices: bool = False  # add scale-free price features (Episode.conres_pct_7d ...) to obs
    # V2G scenario (step_schedule with a discharge only); defaults match scheduling/service_lp.ServiceConfig
    eta_discharge: float = 0.92  # ASSUMPTION
    deg_cost_sgd_per_kwh: float = 0.06  # ASSUMPTION: per kWh taken out of the battery for V2G
    soc_min: float = 0.2  # ASSUMPTION: floor kept for the driver
    soc_max: float = 0.95


@dataclass
class StepLog:
    energy_kwh: list = field(default_factory=list)  # net grid energy per step (import - V2G export)
    discharge_kwh: list = field(default_factory=list)  # V2G export, grid side
    deg_cost_sgd: list = field(default_factory=list)
    cost_sgd: list = field(default_factory=list)
    unmet_kwh: list = field(default_factory=list)  # counted at departure
    e_min: list = field(default_factory=list)
    e_max: list = field(default_factory=list)
    setpoint_kwh: list = field(default_factory=list)  # requested before projection
    il_kw: list = field(default_factory=list)  # IL offered (scheduled contingency reserve)
    il_revenue_sgd: list = field(default_factory=list)
    il_activated: list = field(default_factory=list)


class FleetCore:
    def __init__(self, episode: Episode, cfg: EnvConfig = EnvConfig(), seed: int | None = None):
        self.ep, self.cfg = episode, cfg
        self.rng = np.random.default_rng(seed)
        self.p_max = episode.p_max
        self.avail = episode.avail
        # availability summed over the steps after t, per EV, as the controller believes it: the actual one, or
        # the declared / estimated one of Episode.avail_after_plan. Charging limits and unmet energy always use
        # the actual availability, so a car that leaves before its believed departure can leave unmet energy.
        if episode.avail_after_plan is None:
            self.avail_now = self.avail
            self.avail_after = np.cumsum(self.avail[:, ::-1], axis=1)[:, ::-1] - self.avail
        else:
            self.avail_after = episode.avail_after_plan
            # With an uncertain departure, only presence and arrival are observable. Request charging
            # until the step ends (or the need is met). An unplug can truncate delivery in _apply.
            arrival = ((episode.sessions["arrival_ts"] - episode.timestamps[0])
                       / pd.Timedelta(hours=DT_H)).to_numpy(float)
            until_end = 1 + np.arange(episode.n_steps) - arrival[:, None]
            self.avail_now = np.where(self.avail > 0, np.clip(until_end, 0, 1), 0)
        self.last = episode.last_step
        self.remaining = episode.need_kwh.copy()
        s = episode.sessions
        self.batt = s["battery_kwh"].to_numpy(float)
        self.l_arrival = s["soc_arrival"].to_numpy(float) * self.batt
        self.target = self.l_arrival + episode.need_kwh
        self.l_min = np.minimum(cfg.soc_min * self.batt, self.l_arrival)
        self.l_max = np.maximum(cfg.soc_max * self.batt, self.target)
        v2g = s["v2g_capable"].to_numpy(bool) if "v2g_capable" in s else np.zeros(len(s), bool)
        self.p_dis = np.where(v2g, s["p_discharge_max_kw"].to_numpy(float), 0.0) if v2g.any() else np.zeros(len(s))
        self.discharge = np.zeros_like(self.avail)  # V2G export per EV and step, grid side
        self.t = 0
        self.log = StepLog()
        self.schedule = np.zeros_like(self.avail)  # grid energy per EV and step

    @property
    def done(self) -> bool:
        return self.t >= self.ep.n_steps

    def connected(self) -> np.ndarray:
        return self.avail_now[:, self.t] > 0

    def envelope(self) -> Envelope:
        return envelope(self.remaining, self.p_max, self.avail_now[:, self.t], self.avail_after[:, self.t],
                        self.cfg.eta_charge, DT_H, self.cfg.dispatch_priority)

    def step_energy(self, energy_kwh: float, il_share: float = 0.0) -> dict:
        """Apply a fleet energy setpoint for this step, split in dispatch-priority order, and offer
        `il_share` of the IL the dispatched load can back."""
        env = self.envelope()
        if not self.cfg.safety_layer:
            env = Envelope(np.zeros_like(env.must), env.upper, env.laxity_h, env.priority)
        x = dispatch(env, energy_kwh)
        q = float(np.clip(il_share, 0, 1)) * self.il_max(x)
        return self._apply(x, env, energy_kwh, q)

    def step_schedule(self, x: np.ndarray, il_kw: np.ndarray | None = None,
                      discharge: np.ndarray | None = None) -> dict:
        """Apply a per-EV grid-energy schedule (and IL offer, V2G discharge) for this step (LP replay, per-EV
        MPC); limits are checked. Without a discharge, charging is capped at the remaining need (charge only);
        with one, at the battery ceiling instead, so a V2G EV may charge to discharge later."""
        env = self.envelope()
        cap_now = self.p_max * self.avail_now[:, self.t] * DT_H
        upper = env.upper
        d = np.zeros_like(x)
        if discharge is not None:
            d = np.asarray(discharge, float)
            if (d < -TOL).any() or (d > self.p_dis * self.avail[:, self.t] * DT_H + TOL).any():
                raise ValueError(f"discharge violates V2G limits at step {self.t}")
            d = np.clip(d, 0, None)
            level = self.target - self.remaining
            upper = np.clip(np.minimum(cap_now, (self.l_max - level + d / self.cfg.eta_discharge)
                                       / self.cfg.eta_charge), 0, None)
        if (x < -TOL).any() or (x > cap_now + TOL).any() or (x > upper + TOL).any():
            raise ValueError(f"schedule violates EV limits at step {self.t}")
        x = np.clip(x, 0, upper)
        if discharge is not None:
            after = self.target - self.remaining + self.cfg.eta_charge * x - d / self.cfg.eta_discharge
            if (after < self.l_min - 1e-5).any():
                raise ValueError(f"discharge takes a battery below its floor at step {self.t}")
        q = np.zeros_like(x) if il_kw is None else np.asarray(il_kw, float)
        if (q < -TOL).any() or (q > self.il_max(x, d) + 1e-5).any():
            raise ValueError(f"IL offer exceeds what the load can back at step {self.t}")
        return self._apply(x, env, float(x.sum() - d.sum()), np.clip(q, 0, None), d)

    def il_max(self, x: np.ndarray, d: np.ndarray | None = None) -> np.ndarray:
        """Largest IL offer per EV (kW) given this step's dispatch x (and V2G discharge d)."""
        cap_after = self.p_max * self.avail_after[:, self.t] * DT_H
        after = self.remaining - self.cfg.eta_charge * x
        if d is None:
            after = np.clip(after, 0, None)
        else:
            # a V2G EV may sit above its target (charged to discharge later); that headroom also backs IL
            after = after + d / self.cfg.eta_discharge
        makeup = (cap_after - after / self.cfg.eta_charge) / self.cfg.il_activation_h
        return np.clip(np.minimum(x / DT_H, makeup), 0, None)

    def _apply(self, x: np.ndarray, env: Envelope, setpoint: float, q: np.ndarray,
               d: np.ndarray | None = None) -> dict:
        t = self.t
        if self.ep.avail_after_plan is not None:
            # No redistribution using hindsight. Credit IL only on the load actually drawn.
            cap = self.p_max * self.avail[:, t] * DT_H
            x = np.minimum(x, cap)
            q = np.minimum(q, self.il_max(x, d))
        d = np.zeros_like(x) if d is None else d
        activated = bool(q.sum() > 0 and self.rng.random() < self.cfg.il_activation_prob)
        if activated:
            x = x - q * min(self.cfg.il_activation_h, DT_H)
        il_rev = float(q.sum() * self.ep.contingency_reserve_price[t] / 1000 * DT_H)
        self.log.il_kw.append(float(q.sum()))
        self.log.il_revenue_sgd.append(il_rev)
        self.log.il_activated.append(activated)
        self.remaining = self.remaining - self.cfg.eta_charge * x + d / self.cfg.eta_discharge
        self.schedule[:, t] = x
        self.discharge[:, t] = d
        leaving = self.last == t
        unmet = float(np.clip(self.remaining[leaving], 0, None).sum())
        e = float(x.sum() - d.sum())
        cost = self.ep.usep[t] * e / 1000
        dis = float(d.sum())
        deg = dis / self.cfg.eta_discharge * self.cfg.deg_cost_sgd_per_kwh
        for k, v in (("energy_kwh", e), ("cost_sgd", cost), ("unmet_kwh", unmet), ("e_min", env.e_min),
                     ("e_max", env.e_max), ("setpoint_kwh", setpoint), ("discharge_kwh", dis),
                     ("deg_cost_sgd", deg)):
            getattr(self.log, k).append(v)
        self.t += 1
        return {"energy_kwh": e, "cost_sgd": cost, "unmet_kwh": unmet, "e_min": env.e_min, "e_max": env.e_max,
                "il_kw": float(q.sum()), "il_revenue_sgd": il_rev, "il_activated": activated,
                "discharge_kwh": dis, "deg_cost_sgd": deg}


class FleetEnv(gym.Env):
    """Aggregate action a = (u, v) in [-1, 1]^2; b = (v + 1) / 2 is the share of the backable interruptible
    load offered (symmetric bounds, as Stable-Baselines3 recommends; v = 0 offers half).

    action_mode "absolute": fleet setpoint P = u * fleet_kw, projected onto the envelope (charge only, so
    u < 0 means "as little as allowed"). "envelope": E = E_min + (u + 1) / 2 * (E_max - E_min), so the whole
    action range is feasible; used for RL because the feasible band is a few percent of fleet_kw.
    """

    metadata = {"render_modes": []}

    def __init__(self, episodes, cfg: EnvConfig = EnvConfig()):
        """`episodes`: a list of Episode, or a callable rng -> Episode."""
        self.episodes, self.cfg = episodes, cfg
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = gym.spaces.Box(-OBS_CLIP, OBS_CLIP, (obs_dim(cfg),), np.float32)
        self.core: FleetCore | None = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "episode" in options:
            ep = options["episode"]
        elif callable(self.episodes):
            ep = self.episodes(self.np_random)
        else:
            ep = self.episodes[int(self.np_random.integers(len(self.episodes)))]
        self.core = FleetCore(ep, self.cfg, seed=int(self.np_random.integers(2**63)))
        return observe(self.core), {}

    def step(self, action):
        core = self.core
        u = float(np.clip(action[0], -1, 1))
        if self.cfg.action_mode == "envelope":
            env = core.envelope()
            energy = env.e_min + (u + 1) / 2 * (env.e_max - env.e_min)
        elif self.cfg.action_mode == "absolute":
            energy = max(u, 0.0) * core.ep.fleet_kw * DT_H
        else:
            raise ValueError(f"unknown action_mode {self.cfg.action_mode!r}")
        info = core.step_energy(energy, (float(np.clip(action[1], -1, 1)) + 1) / 2)
        penalty = self.cfg.unmet_penalty_sgd_per_kwh * info["unmet_kwh"]
        reward = -(info["cost_sgd"] - info["il_revenue_sgd"] + penalty) / self.cfg.reward_scale_sgd
        terminated = core.done
        obs = np.zeros(obs_dim(self.cfg), np.float32) if terminated else observe(core)
        return obs, float(reward), terminated, False, info


OBS_DIM = 6 + 8 + 4 + (len(LAXITY_BINS_H) - 1)
N_RELATIVE = 5


def obs_dim(cfg: EnvConfig) -> int:
    return OBS_DIM + N_RELATIVE * cfg.relative_prices


def _nan_to(x: float, fill: float) -> float:
    return fill if not np.isfinite(x) else float(x)


def observe(core: FleetCore) -> np.ndarray:
    ep, t = core.ep, core.t
    ts = ep.timestamps[t]
    hh = (ts.hour * 2 + ts.minute // 30) / 48 * 2 * np.pi
    dow = ts.day_of_week / 7 * 2 * np.pi
    time = [np.sin(hh), np.cos(hh), np.sin(dow), np.cos(dow), float(ts.day_of_week >= 5), 1 - t / ep.n_steps]
    lags = [ep.usep[max(t - k, 0)] / 1000 for k in range(5)]
    pct = ep.usep_pct_7d[t]
    market = [*lags, 0.5 if np.isnan(pct) else pct, ep.regulation_price[t] / 100,
              ep.contingency_reserve_price[t] / 100]
    con = core.connected()
    env = core.envelope()
    scale = ep.fleet_kw * DT_H
    fleet = [con.sum() / ep.n_ports, np.clip(core.remaining[con], 0, None).sum() / scale,
             env.e_min / scale, env.e_max / scale]
    lax = env.laxity_h[con & np.isfinite(env.laxity_h)]
    hist = np.histogram(lax, LAXITY_BINS_H)[0] / max(con.sum(), 1)
    rel = []
    if core.cfg.relative_prices:
        # scale-free: tells the policy whether a price is high for the recent regime, not in absolute terms
        rel = [_nan_to(ep.conres_pct_7d[t], 0.5), *(_nan_to(x[t], 1.0) for x in (
            ep.conres_ratio_7d, ep.conres_fc_ratio, ep.usep_ratio_7d, ep.usep_fc_ratio))]
    return np.clip(np.asarray([*time, *market, *fleet, *hist, *rel], np.float32), -OBS_CLIP, OBS_CLIP)
