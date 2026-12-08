"""Full-service fleet environment: smart charging, V2G, interruptible load (IL), regulation, demand response (DR)
and peak shaving, with three ways of handling constraints. Copper plate, half-hourly steps.

SCENARIO STUDY: only smart charging, IL and DR are open to EV aggregations in Singapore today; V2G, regulation
and the peak tariff are future scenarios, and every service request is drawn from assumed processes
(scenarios/requests.py). The charge-only + IL environment of the main results stays in sim/fleet_env.py.

Per EV i and step t (grid-side kWh unless noted; l = battery level, battery side):

    l <- l + eta_c x - d / eta_d,          0 <= x <= p_max a dt,   0 <= d <= p_dis a dt (V2G EVs only)
    l_min <= l <= l_max,                   l_min = min(soc_min_pref B, l_arrival), l_max = max(soc_max B, target)

Controllers plan with the DECLARED availability (Episode.avail_declared); the EV unplugs at its ACTUAL departure
(Episode.avail), and any energy still missing then is unmet. Each step:

 1. offers   charge x, discharge d, IL offer q (kW, only load that is drawn can be cut), symmetric regulation
             offer r (kW); either per EV (step_plan: LP, MPC) or from the aggregate action (step: RL, rules)
 2. requests IL call: x is cut by q * min(T_il, dt); regulation: s_t r dt more (s > 0) or less (s < 0) energy,
             taken from charging first, then discharge; whatever physics cannot deliver is a shortfall
 3. settle   energy USEP (x - d) + degradation deg d / eta_d + peak tariff on net import above the cap
             - IL CONRESA q dt (pro rata to delivery when called) - regulation price r dt * performance
             - DR value + non-delivery charge on IL/regulation shortfalls
             + lost sales: the retail charging price on energy still missing when an EV leaves (otherwise a
               controller that charges late would gain from early departures by selling less)
             DR (enrolled controllers only, event steps): reduction y = min(R, base - net), R = depth * base,
             base = the fleet's uncontrolled load (charge at full power on arrival; a counterfactual that depends
             only on the sessions so far); value = (dr_price + dr_penalty) y - dr_penalty R, i.e. paid for the
             reduction up to R and charged for any shortfall (linear, so the LP can use it exactly)

Constraint handling (aggregate action only; physics limits always hold):

    M2  safety layer: the charge setpoint is projected onto [E_min, E_max] (must-charge first, as in
        dispatch/llf.py), discharge may not make the declared target unreachable, and IL / regulation offers are
        capped at what can be delivered and made up before the declared departure. Departure energy is then
        guaranteed for drivers who leave on time.
    M1  penalty only: no projection; offers are shares of the connected nameplate power; unmet energy and
        service shortfalls are priced in the reward with fixed weights.
    M3  Lagrangian: the M1 interface, with penalty weights set by dual ascent during training
        (rl/train_service.py), so that on-time unmet energy and shortfalls stay under a budget.
"""
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from sg_ev_rl.dispatch.llf import Envelope, dispatch
from sg_ev_rl.scenarios.episodes import DT_H, STEPS_PER_DAY, Episode

LAXITY_BINS_H = np.array([0, 1, 2, 4, 8, np.inf])
TOL = 1e-9
OBS_CLIP = 10.0
METHODS = ("M1", "M2", "M3")


@dataclass(frozen=True)
class ServiceEnvConfig:
    method: str = "M2"
    v2g: bool = True
    il: bool = True
    regulation: bool = True
    dr: bool = True  # enrolled in DR
    peak: bool = True  # peak tariff applies (to every controller, enrolled or not)
    eta_charge: float = 0.92
    eta_discharge: float = 0.92  # ASSUMPTION
    deg_cost_sgd_per_kwh: float = 0.06  # ASSUMPTION: per kWh taken out of the battery
    soc_min: float = 0.2  # floor when a session has no soc_min_pref
    soc_max: float = 0.95
    il_activation_h: float = 0.5  # IL activation an EV must be able to make up (EMA plans 30 min)
    reg_energy_ratio: float = 1.0  # makeup room kept per kWh of regulation offer (r dt); 1 covers |s| <= 1
    dr_depth: float = 0.3  # ASSUMPTION: requested reduction, share of the baseline
    dr_price_sgd_per_kwh: float = 0.5  # ASSUMPTION: payment per kWh reduced
    dr_penalty_sgd_per_kwh: float = 0.5  # ASSUMPTION: charge per kWh short of the request
    peak_cap_kw_per_port: float = 2.5  # ASSUMPTION: connection cap; 750 kW for 300 ports
    peak_price_sgd_per_kwh: float = 0.3  # ASSUMPTION: tariff on net import above the cap
    nondelivery_sgd_per_kwh: float = 1.0  # ASSUMPTION: charge per kWh of IL / regulation not delivered
    lost_sales_sgd_per_kwh: float = 0.6  # ASSUMPTION: retail public charging price, lost on energy not delivered
    unmet_penalty_sgd_per_kwh: float = 1.0  # reward only
    shortfall_penalty_sgd_per_kwh: float = 0.0  # reward only, on top of the non-delivery charge
    reward_scale_sgd: float = 20.0

    @property
    def safe(self) -> bool:
        return self.method == "M2"


def uncontrolled_profile(ep: Episode, eta: float) -> np.ndarray:
    """Fleet grid energy per step if every EV charged at full power from arrival (actual availability)."""
    rem = np.clip(ep.need_kwh, 0, None) / eta
    out = np.zeros(ep.n_steps)
    cap = ep.p_max[:, None] * ep.avail * DT_H
    for t in range(ep.n_steps):
        x = np.minimum(cap[:, t], rem)
        rem = rem - x
        out[t] = x.sum()
    return out


@dataclass
class ChargeEnvelope:
    must: np.ndarray
    up_need: np.ndarray  # charging that serves the driver's need
    upper: np.ndarray  # incl. charging above the target for V2G EVs (to discharge later)
    laxity_h: np.ndarray
    cap_now: np.ndarray
    cap_future: np.ndarray  # declared

    @property
    def e_min(self) -> float:
        return float(self.must.sum())

    @property
    def e_max(self) -> float:
        return float(self.upper.sum())


class ServiceCore:
    def __init__(self, episode: Episode, cfg: ServiceEnvConfig = ServiceEnvConfig()):
        if cfg.method not in METHODS:
            raise ValueError(f"unknown method {cfg.method!r}")
        ep = self.ep = episode
        self.cfg = cfg
        n, T = ep.avail.shape
        s = ep.sessions
        self.p_max = ep.p_max
        self.avail = ep.avail
        decl = ep.avail_declared if ep.avail_declared is not None else ep.avail
        self.avail_after = np.cumsum(decl[:, ::-1], axis=1)[:, ::-1] - decl  # declared, steps after t
        self.last = ep.last_step  # actual
        self.batt = s["battery_kwh"].to_numpy(float)
        self.level = s["soc_arrival"].to_numpy(float) * self.batt
        self.target = self.level + ep.need_kwh
        pref = s["soc_min_pref"].to_numpy(float) if "soc_min_pref" in s else np.full(n, cfg.soc_min)
        self.l_min = np.minimum(pref * self.batt, self.level)
        self.l_max = np.maximum(cfg.soc_max * self.batt, self.target)
        v2g = s["v2g_capable"].to_numpy(bool) if "v2g_capable" in s else np.zeros(n, bool)
        self.p_dis = np.where(v2g & cfg.v2g, s["p_discharge_max_kw"].to_numpy(float) if v2g.any() else 0.0, 0.0)
        self.early = s["early_departure"].to_numpy(bool) if "early_departure" in s else np.zeros(n, bool)
        self.il_call = ep.il_call if ep.il_call is not None else np.zeros(T, bool)
        self.reg_signal = ep.reg_signal if ep.reg_signal is not None else np.zeros(T)
        self.dr_event = ep.dr_event if ep.dr_event is not None else np.zeros(T, bool)
        self.base = uncontrolled_profile(ep, cfg.eta_charge)
        self.dr_req = np.where(self.dr_event, cfg.dr_depth * self.base, 0.0) if cfg.dr else np.zeros(T)
        self.cap_kwh = cfg.peak_cap_kw_per_port * ep.n_ports * DT_H
        self.schedule = np.zeros((n, T))
        self.discharge = np.zeros((n, T))
        self.t = 0
        self.log: dict[str, list] = {}

    # ---------------------------------------------------------------- bounds
    @property
    def done(self) -> bool:
        return self.t >= self.ep.n_steps

    @property
    def remaining(self) -> np.ndarray:
        return self.target - self.level

    def envelope(self) -> ChargeEnvelope:
        t, eta = self.t, self.cfg.eta_charge
        cap_now = self.p_max * self.avail[:, t] * DT_H
        cap_fut = self.p_max * self.avail_after[:, t] * DT_H
        need_g = np.clip(self.remaining, 0, None) / eta
        up_need = np.minimum(cap_now, need_g)
        must = np.clip(need_g - cap_fut, 0, cap_now) if self.cfg.safe else np.zeros_like(cap_now)
        must = np.minimum(must, up_need)
        room = np.clip((self.l_max - self.level) / eta, 0, None)
        upper = np.where(self.p_dis > 0, np.maximum(up_need, np.minimum(cap_now, room)), up_need)
        with np.errstate(divide="ignore", invalid="ignore"):
            lax = np.where(up_need > 0, (cap_now + cap_fut - need_g) / self.p_max, np.inf)
        return ChargeEnvelope(must, up_need, upper, lax, cap_now, cap_fut)

    def dispatch_charge(self, env: ChargeEnvelope, energy: float) -> np.ndarray:
        """Must-charge first, then the drivers' needs least-laxity first, then V2G headroom pro rata."""
        e = min(max(energy, env.e_min), env.e_max)
        x = dispatch(Envelope(env.must, env.up_need, env.laxity_h, env.laxity_h), e)
        rest = e - x.sum()
        extra = env.upper - env.up_need
        if rest > TOL and extra.sum() > TOL:
            x = x + extra * min(rest / extra.sum(), 1.0)
        return x

    def discharge_max(self, x: np.ndarray, env: ChargeEnvelope) -> np.ndarray:
        """V2G discharge per EV (grid side) for EVs not charging this step."""
        if not (self.p_dis > 0).any():
            return np.zeros_like(x)
        cfg = self.cfg
        dcap = self.p_dis * self.avail[:, self.t] * DT_H
        floor = (self.level - self.l_min) * cfg.eta_discharge
        d = np.minimum(dcap, floor)
        if cfg.safe:  # after discharging, the declared target must still be reachable
            d = np.minimum(d, cfg.eta_discharge * (self.level - self.target + cfg.eta_charge * env.cap_future))
        return np.where(x <= TOL, np.clip(d, 0, None), 0.0)

    def _makeup(self, x: np.ndarray, d: np.ndarray, env: ChargeEnvelope) -> np.ndarray:
        """Grid energy each EV could still take after this step beyond what its declared target needs."""
        after = self.remaining - self.cfg.eta_charge * x + d / self.cfg.eta_discharge
        return env.cap_future - np.where(self.p_dis > 0, after, np.clip(after, 0, None)) / self.cfg.eta_charge

    def il_max(self, x: np.ndarray, d: np.ndarray, env: ChargeEnvelope) -> np.ndarray:
        """Largest IL offer per EV, kW."""
        if not self.cfg.il:
            return np.zeros_like(x)
        if not self.cfg.safe:
            return self.p_max * self.avail[:, self.t]
        return np.clip(np.minimum(x / DT_H, self._makeup(x, d, env) / self.cfg.il_activation_h), 0, None)

    def reg_max(self, x: np.ndarray, d: np.ndarray, q: np.ndarray, env: ChargeEnvelope) -> np.ndarray:
        """Largest symmetric regulation offer per EV, kW, after the IL offer q."""
        if not self.cfg.regulation:
            return np.zeros_like(x)
        if not self.cfg.safe:
            return self.p_max * self.avail[:, self.t]
        # the same limits as the regulation rows of scheduling/service_lp.py (power, battery room, makeup)
        cfg = self.cfg
        k = cfg.reg_energy_ratio * DT_H
        dcap = self.p_dis * self.avail[:, self.t] * DT_H
        after = self.level + cfg.eta_charge * x - d / cfg.eta_discharge
        up = np.minimum((env.cap_now - x + d) / DT_H, (self.l_max - after) / (cfg.eta_charge * k))
        down = np.minimum((x - q * DT_H + dcap - d) / DT_H, (after - self.l_min) * cfg.eta_discharge / k)
        makeup = (self._makeup(x, d, env) - q * cfg.il_activation_h) / k
        return np.clip(np.minimum(np.minimum(up, down), makeup), 0, None)

    # ---------------------------------------------------------------- steps
    def step(self, u: float, w: float, v: float, g: float) -> dict:
        """Aggregate action in [-1, 1]^4: charge position in [E_min, E_max], discharge share max(w, 0) of the
        V2G envelope, IL share (v + 1) / 2 and regulation share (g + 1) / 2 of the offer bounds."""
        env = self.envelope()
        lo = env.e_min
        x = self.dispatch_charge(env, lo + (np.clip(u, -1, 1) + 1) / 2 * (env.e_max - lo))
        d = max(float(w), 0.0) * self.discharge_max(x, env)
        q = (np.clip(v, -1, 1) + 1) / 2 * self.il_max(x, d, env)
        r = (np.clip(g, -1, 1) + 1) / 2 * self.reg_max(x, d, q, env)
        return self._apply(x, d, q, r, env)

    def step_plan(self, x: np.ndarray, d=None, q=None, r=None) -> dict:
        """Per-EV plan (LP replay, MPC); clipped to the physical limits of this step."""
        env = self.envelope()
        zero = np.zeros_like(x)
        d = zero if d is None or not self.cfg.v2g else np.clip(d, 0, self.p_dis * self.avail[:, self.t] * DT_H)
        x = np.clip(x, 0, env.cap_now)
        x = np.minimum(x, np.clip((self.l_max - self.level + d / self.cfg.eta_discharge) / self.cfg.eta_charge,
                                  0, None))
        d = np.minimum(d, np.clip((self.level + self.cfg.eta_charge * x - self.l_min) * self.cfg.eta_discharge,
                                  0, None))
        q = zero if q is None or not self.cfg.il else np.clip(q, 0, x / DT_H)
        r = zero if r is None or not self.cfg.regulation else np.clip(r, 0, None)
        if self.cfg.safe:  # a plan made before this step's requests is corrected like the RL action
            cfg = self.cfg
            x = np.maximum(x, env.must)
            reach = cfg.eta_discharge * (self.level + cfg.eta_charge * x - self.target
                                         + cfg.eta_charge * env.cap_future)
            d = np.minimum(d, np.clip(reach, 0, None))
            q = np.minimum(q, self.il_max(x, d, env))
            r = np.minimum(r, self.reg_max(x, d, q, env))
        return self._apply(x, d, q, r, env)

    def _apply(self, x, d, q, r, env: ChargeEnvelope) -> dict:
        cfg, ep, t = self.cfg, self.ep, self.t
        eta_c, eta_d = cfg.eta_charge, cfg.eta_discharge
        x, d = x.copy(), d.copy()
        cap_now = env.cap_now
        dcap = self.p_dis * self.avail[:, t] * DT_H
        offered_flex_kw = float((env.e_max - env.e_min) / DT_H + self.discharge_max(np.zeros_like(x), env).sum() / DT_H)

        # IL call
        il_req = q * min(cfg.il_activation_h, DT_H) if self.il_call[t] else np.zeros_like(q)
        cut = np.minimum(il_req, x)
        x -= cut
        il_short = float((il_req - cut).sum())

        # regulation deployment
        s = float(self.reg_signal[t])
        req = abs(s) * r * DT_H
        if s > 0:  # consume more: stop discharging, then charge more
            dd = np.minimum(d, req)
            d -= dd
            room = np.clip(np.minimum(cap_now - x, (self.l_max - self.level + d / eta_d) / eta_c - x), 0, None)
            dx = np.minimum(req - dd, room)
            x += dx
            got = dd + dx
        elif s < 0:  # consume less: stop charging, then discharge
            dx = np.minimum(x, req)
            x -= dx
            room = np.clip(np.minimum(dcap - d, (self.level + eta_c * x - self.l_min) * eta_d - d), 0, None)
            dd = np.minimum(req - dx, room)
            d += dd
            got = dx + dd
        else:
            got = np.zeros_like(req)
        reg_req = float(req.sum())
        reg_short = float((req - got).sum())

        # physics and settlement
        self.level = self.level + eta_c * x - d / eta_d
        self.schedule[:, t], self.discharge[:, t] = x, d
        e = float(x.sum() - d.sum())
        energy_cost = ep.usep[t] * e / 1000
        deg = float(d.sum()) / eta_d * cfg.deg_cost_sgd_per_kwh
        peak = cfg.peak_price_sgd_per_kwh * max(e - self.cap_kwh, 0.0) if cfg.peak else 0.0
        il_full = float(q.sum()) * ep.contingency_reserve_price[t] / 1000 * DT_H
        il_req_sum = float(il_req.sum())
        il_rev = il_full * (1 - il_short / il_req_sum) if il_req_sum > TOL else il_full
        reg_perf = 1 - reg_short / reg_req if reg_req > TOL else 1.0
        reg_rev = float(r.sum()) * ep.regulation_price[t] / 1000 * DT_H * reg_perf
        R = float(self.dr_req[t])
        y = min(R, self.base[t] - e) if R > 0 else 0.0
        dr_value = (cfg.dr_price_sgd_per_kwh + cfg.dr_penalty_sgd_per_kwh) * y - cfg.dr_penalty_sgd_per_kwh * R
        nondeliv = cfg.nondelivery_sgd_per_kwh * (il_short + reg_short)
        leaving = self.last == t
        miss = np.clip(self.remaining, 0, None) * leaving
        unmet = float(miss.sum())
        unmet_early = float(miss[self.early].sum())
        lost = cfg.lost_sales_sgd_per_kwh * unmet
        net = energy_cost + deg + peak + nondeliv + lost - il_rev - reg_rev - dr_value
        info = {"energy_kwh": e, "import_kwh": float(x.sum()), "discharge_kwh": float(d.sum()),
                "energy_cost_sgd": energy_cost, "deg_cost_sgd": deg, "peak_cost_sgd": peak,
                "il_kw": float(q.sum()), "il_revenue_sgd": il_rev, "il_req_kwh": il_req_sum, "il_short_kwh": il_short,
                "reg_kw": float(r.sum()), "reg_revenue_sgd": reg_rev, "reg_req_kwh": reg_req,
                "reg_short_kwh": reg_short, "dr_req_kwh": R, "dr_reduction_kwh": y, "dr_value_sgd": dr_value,
                "nondelivery_sgd": nondeliv, "lost_sales_sgd": lost, "net_cost_sgd": net, "unmet_kwh": unmet,
                "unmet_early_kwh": unmet_early, "unmet_ontime_kwh": unmet - unmet_early,
                "shortfall_kwh": il_short + reg_short, "flex_kw": offered_flex_kw,
                "e_min": env.e_min, "e_max": env.e_max}
        for k, v in info.items():
            self.log.setdefault(k, []).append(v)
        self.t += 1
        return info


# -------------------------------------------------------------------- Gym wrapper
N_OBS = 6 + 8 + 5 + 7 + (len(LAXITY_BINS_H) - 1) + 6


def _nz(x, fill):
    return fill if x is None or not np.isfinite(x) else float(x)


def observe(core: ServiceCore) -> np.ndarray:
    ep, t = core.ep, core.t
    ts = ep.timestamps[t]
    hh = (ts.hour * 2 + ts.minute // 30) / 48 * 2 * np.pi
    dow = ts.day_of_week / 7 * 2 * np.pi
    time = [np.sin(hh), np.cos(hh), np.sin(dow), np.cos(dow), float(ts.day_of_week >= 5), 1 - t / ep.n_steps]
    market = [*(ep.usep[max(t - k, 0)] / 1000 for k in range(5)), _nz(ep.usep_pct_7d[t], 0.5),
              ep.regulation_price[t] / 100, ep.contingency_reserve_price[t] / 100]
    rel = [_nz(None if a is None else a[t], f) for a, f in (
        (ep.conres_pct_7d, 0.5), (ep.conres_ratio_7d, 1.0), (ep.conres_fc_ratio, 1.0),
        (ep.usep_ratio_7d, 1.0), (ep.usep_fc_ratio, 1.0))]
    con = core.avail[:, t] > 0
    env = core.envelope()
    scale = ep.fleet_kw * DT_H
    dmax = core.discharge_max(np.zeros(len(con)), env).sum()
    v2g = con & (core.p_dis > 0)
    fleet = [con.sum() / ep.n_ports, np.clip(core.remaining[con], 0, None).sum() / scale, env.e_min / scale,
             env.e_max / scale, dmax / scale, v2g.sum() / max(con.sum(), 1),
             (core.level[v2g] - core.l_min[v2g]).sum() / scale / 10]
    lax = env.laxity_h[con & np.isfinite(env.laxity_h)]
    hist = np.histogram(lax, LAXITY_BINS_H)[0] / max(con.sum(), 1)
    day_end = (t // STEPS_PER_DAY + 1) * STEPS_PER_DAY
    ahead = core.dr_req[t:day_end] > 0  # DR is announced day-ahead
    nxt = np.flatnonzero(ahead)
    svc = [float(core.dr_req[t] > 0), (nxt[0] if len(nxt) else STEPS_PER_DAY) / STEPS_PER_DAY,
           core.dr_req[t] / scale, float(core.reg_signal[t - 1]) if t else 0.0,
           core.base[t] / max(core.cap_kwh, 1e-9), (core.log["energy_kwh"][-1] if t else 0.0) / max(core.cap_kwh, 1e-9)]
    obs = np.asarray([*time, *market, *rel, *fleet, *hist, *svc], np.float32)
    return np.clip(np.nan_to_num(obs), -OBS_CLIP, OBS_CLIP)


class ServiceEnv(gym.Env):
    """Action a = (u, w, v, g) in [-1, 1]^4, see ServiceCore.step. Reward = -(net cost + lambda_u * on-time unmet
    energy + lambda_s * service shortfall) / reward_scale; lambdas are the config's penalty weights, changed during
    training by set_penalties (M3)."""

    metadata = {"render_modes": []}

    def __init__(self, episodes, cfg: ServiceEnvConfig = ServiceEnvConfig()):
        self.episodes, self.cfg = episodes, cfg
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.observation_space = gym.spaces.Box(-OBS_CLIP, OBS_CLIP, (N_OBS,), np.float32)
        self.lam_unmet = cfg.unmet_penalty_sgd_per_kwh
        self.lam_short = cfg.shortfall_penalty_sgd_per_kwh
        self.core: ServiceCore | None = None

    def set_penalties(self, unmet: float, shortfall: float):
        self.lam_unmet, self.lam_short = float(unmet), float(shortfall)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "episode" in options:
            ep = options["episode"]
        elif callable(self.episodes):
            ep = self.episodes(self.np_random)
        else:
            ep = self.episodes[int(self.np_random.integers(len(self.episodes)))]
        self.core = ServiceCore(ep, self.cfg)
        return observe(self.core), {}

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        info = self.core.step(*a)
        pen = self.lam_unmet * info["unmet_ontime_kwh"] + self.lam_short * info["shortfall_kwh"]
        reward = -(info["net_cost_sgd"] + pen) / self.cfg.reward_scale_sgd
        done = self.core.done
        obs = np.zeros(N_OBS, np.float32) if done else observe(self.core)
        return obs, float(reward), done, False, info


# -------------------------------------------------------------------- KPIs
def settle_service(core: ServiceCore) -> dict:
    """Episode KPIs grouped as in the project brief: cost, service reliability, flexibility, battery use, drivers."""
    lg, ep, cfg = {k: np.asarray(v, float) for k, v in core.log.items()}, core.ep, core.cfg
    days = ep.n_steps / STEPS_PER_DAY
    per = ep.n_ports * days

    def ratio(a, b):
        return float(a / b) if b > TOL else np.nan

    out_batt = core.discharge.sum(axis=1) / cfg.eta_discharge
    n_v2g = int((core.p_dis > 0).sum())
    dr_req = lg["dr_req_kwh"].sum()
    dr_got = np.clip(lg["dr_reduction_kwh"], 0, lg["dr_req_kwh"]).sum()
    left = core.last < ep.n_steps  # sessions that end inside the episode
    met = (np.clip(core.remaining, 0, None) <= 1e-3)
    net = lg["net_cost_sgd"].sum()
    return {
        # cost
        "net_cost_per_port_day_sgd": net / per,
        "energy_cost_per_port_day_sgd": lg["energy_cost_sgd"].sum() / per,
        "il_revenue_per_port_day_sgd": lg["il_revenue_sgd"].sum() / per,
        "reg_revenue_per_port_day_sgd": lg["reg_revenue_sgd"].sum() / per,
        "dr_value_per_port_day_sgd": lg["dr_value_sgd"].sum() / per,
        "peak_cost_per_port_day_sgd": lg["peak_cost_sgd"].sum() / per,
        "deg_cost_per_port_day_sgd": lg["deg_cost_sgd"].sum() / per,
        "nondelivery_per_port_day_sgd": lg["nondelivery_sgd"].sum() / per,
        "lost_sales_per_port_day_sgd": lg["lost_sales_sgd"].sum() / per,
        # service reliability (delivered / requested)
        "il_reliability": 1 - ratio(lg["il_short_kwh"].sum(), lg["il_req_kwh"].sum()),
        "reg_reliability": 1 - ratio(lg["reg_short_kwh"].sum(), lg["reg_req_kwh"].sum()),
        "dr_reliability": ratio(dr_got, dr_req),
        "il_calls": int((lg["il_req_kwh"] > TOL).sum()),
        "dr_event_steps": int((lg["dr_req_kwh"] > 0).sum()),
        # flexibility
        "flex_kw": float(lg["flex_kw"].mean()),
        "il_mw": float(lg["il_kw"].mean()) / 1000,
        "reg_mw": float(lg["reg_kw"].mean()) / 1000,
        "peak_kw": float(lg["energy_kwh"].max()) / DT_H,
        "cap_exceed_kwh_per_day": float(np.clip(lg["energy_kwh"] - core.cap_kwh, 0, None).sum()) / days,
        # battery use
        "v2g_export_per_port_day_kwh": lg["discharge_kwh"].sum() / per,
        "v2g_efc_per_v2g_session": float((out_batt / core.batt).sum()) / n_v2g if n_v2g else 0.0,
        # drivers
        "unmet_kwh": float(lg["unmet_kwh"].sum()),
        "unmet_ontime_kwh": float(lg["unmet_ontime_kwh"].sum()),
        "unmet_early_kwh": float(lg["unmet_early_kwh"].sum()),
        "unmet_share": float(lg["unmet_kwh"].sum()) / max(float(ep.need_kwh.sum()), 1e-9),
        "sessions_met_share": float(met[left].mean()) if left.any() else np.nan,
        "sessions": len(ep.sessions),
    }
