"""Shadow replay engine: `RollingMPC` (per_ev) over estimated sessions, settled against no control.

Decisions are made every 30-minute market step and applied to the 5-minute occupancy frames until the
next decision. Both arms run on the same estimated sessions, the same observed occupancy and the same
realised prices, settled frame by frame (energy only flows while the port is seen occupied):

    uncontrolled   max_kw from the first confirmed frame until the estimated need is met
    MPC            the first step of the rolling plan; a session that arrives between two decisions
                   charges at max_kw until the next decision plans it (nobody waits for the optimiser)

At every decision the MPC sees: the realised price of the current step, the `profile7` forecast for later
steps (inside `RollingMPC`), the estimated remaining need of each confirmed session and its *expected*
departure (from the calibrated durations, not the observed one). The plan is cut at the end of the replay
window, the same terminal convention as the simulator's episodes.

Departure is uncertain, so the plan then goes through the safety layer the design doc asks for, built from
`FleetCore.envelope`: with every car leaving at a conservative (low-quantile) departure instead, each EV must
still be able to get its remaining need, so its charge this step is raised to the envelope's `must` and
the IL offer is limited to what that conservative view can make up. Without it a plan that defers charging to the
cheap hours loses service whenever a car leaves earlier than expected.
Both arms start charging at max_kw from the first occupied frame (the default behaviour of a charger);
when a session is confirmed after MIN_DURATION_MIN the frames already elapsed are credited to both arms.

Unmet energy follows the simulator's definition of need: when a session ends, the need implied by its
*observed* stay is `assign_energy`'s min(SoC headroom, eta * max_kw * stay), and each arm's unmet is what that
need exceeds the energy the arm delivered. The controller never sees it, it plans with the estimated need.
Sessions still plugged at the end of the window have no observed stay: they are not counted as unmet
(`n_open_at_end`), and the plan is cut at the window end so MPC cannot defer past it. Unmet is charged at the
environment's `unmet_penalty_sgd_per_kwh` in the headline saving; the components are always reported
separately. The executor is a no-op by construction: plans are recorded, never sent anywhere.
"""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from sg_ev_rl.market.loader import TZ
from sg_ev_rl.scenarios.episodes import DT_H, Episode, portfolio_of_size
from sg_ev_rl.scenarios.public_charging import ZONES
from sg_ev_rl.scheduling.mpc import RollingMPC
from sg_ev_rl.sim.fleet_env import TOL, EnvConfig, FleetCore

from .prices import FORECAST_LABEL, SOURCE_LABEL, ReplayPrices
from .state import EstimatedSession, PortInfo, SessionTracker

STEP = pd.Timedelta(hours=DT_H)
FRAME = pd.Timedelta(minutes=5)
FRAME_H = FRAME / pd.Timedelta(hours=1)
MAX_HORIZON_STEPS = 96  # 48 h cap on the LP horizon


@dataclass
class Arm:
    sess: EstimatedSession
    rem_mpc: float  # battery-side kWh still needed under MPC
    rem_u: float  # battery-side kWh still needed uncontrolled


@dataclass
class Ledger:
    cost_mpc: float = 0.0
    cost_u: float = 0.0
    il_revenue: float = 0.0
    unmet_mpc_kwh: float = 0.0
    unmet_u_kwh: float = 0.0
    energy_mpc_kwh: float = 0.0
    energy_u_kwh: float = 0.0
    n_sessions: int = 0

    def saving_sgd(self, unmet_penalty: float) -> float:
        return (self.cost_u - self.cost_mpc) + self.il_revenue - unmet_penalty * (self.unmet_mpc_kwh - self.unmet_u_kwh)


def select_ports(ports: pd.DataFrame, n_ports: int = 300, seed: int = 20261216,
                 alive_from: pd.Timestamp | None = None, alive_to: pd.Timestamp | None = None) -> dict[str, PortInfo]:
    """Stratified fixed-seed sample of public ports, proportional to the zone x AC/DC counts.

    Only ports with a nameplate rating that were on the register for the whole window (naive SGT bounds).
    """
    ok = ports["zone"].isin(ZONES) & ports["power_kw"].notna() & (ports["power_kw"] > 0)
    if alive_from is not None:
        ok &= ports["first_seen"] <= alive_from
    if alive_to is not None:
        ok &= ports["last_seen"] >= alive_to
    alive = ports[ok]
    rng = np.random.default_rng(seed)
    picked: list[PortInfo] = []
    for (zone, current), n in sorted(portfolio_of_size(alive, n_ports).items()):
        pool = alive[(alive["zone"] == zone) & (alive["current"] == current)].sort_values("ev_cp_id")
        chosen = rng.choice(pool["ev_cp_id"].to_numpy(), size=min(n, len(pool)), replace=False)
        by_id = pool.set_index("ev_cp_id")
        picked += [PortInfo(str(pid), str(zone), str(current), float(by_id.loc[pid, "power_kw"])) for pid in chosen]
    return {p.ev_cp_id: p for p in sorted(picked, key=lambda p: (p.zone, p.current, p.ev_cp_id))}


def _avail_frac(now: pd.Timestamp, departure: pd.Timestamp, n_steps: int) -> np.ndarray:
    """Share of each of `n_steps` market steps from `now` that a car leaving at `departure` is plugged in."""
    starts = now.value + STEP.value * np.arange(n_steps)
    plugged = np.minimum(starts + STEP.value, departure.value) - starts
    return np.clip(plugged / STEP.value, 0.0, 1.0)


class ShadowEngine:
    def __init__(self, ports: dict[str, PortInfo], tracker: SessionTracker, prices: ReplayPrices, mpc: RollingMPC,
                 cfg: EnvConfig | None = None, max_horizon_steps: int = MAX_HORIZON_STEPS):
        if mpc.control != "per_ev":
            raise ValueError("shadow mode applies per-EV plans, use RollingMPC(control='per_ev')")
        self.ports, self.tracker, self.prices, self.mpc = ports, tracker, prices, mpc
        self.cfg = cfg or EnvConfig()
        self.max_horizon_steps = max_horizon_steps
        self.fleet_kw = float(sum(p.power_kw for p in ports.values()))

    def plan_step(self, now: pd.Timestamp, live: dict[str, Arm], steps_left: int
                  ) -> tuple[dict[str, float], dict[str, float], dict]:
        """One MPC decision at a half-hour boundary: (kW per port, IL kW per port, plan record for the page).

        Builds the episode the controller believes in (confirmed sessions, estimated need, expected departure)
        and hands it to `RollingMPC.plan` unchanged.
        """
        pids = [pid for pid, a in live.items() if a.rem_mpc > TOL]
        record: dict = {"t": now.isoformat(), "n_evs": 0, "solve_s": 0.0, "plan_kw": [], "fc_usep": []}
        if not pids:
            return {}, {}, record
        arms = [live[pid] for pid in pids]
        deps = [self.tracker.expected_departure(a.sess, now) for a in arms]
        horizon = int(np.ceil(max((d - now) / STEP for d in deps)))
        horizon = max(1, min(horizon, self.max_horizon_steps, steps_left))
        steps = pd.date_range(now, periods=horizon, freq="30min")
        avail = np.stack([_avail_frac(now, d, horizon) for d in deps])
        avail_safe = np.stack([_avail_frac(now, self.tracker.expected_departure(a.sess, now, safe=True), horizon)
                               for a in arms])
        batt = np.array([a.sess.battery_kwh for a in arms])
        rem = np.array([a.rem_mpc for a in arms])
        sessions = pd.DataFrame({
            "battery_kwh": batt,
            "soc_arrival": (np.array([a.sess.target_kwh for a in arms]) - rem) / batt,  # current level
            "need_kwh": rem,
            "p_charge_max_kw": [a.sess.max_kw for a in arms],
            "v2g_capable": False,
            "p_discharge_max_kw": 0.0,
        })
        usep_now, conres_now = self.prices.at(now)
        zeros = np.zeros(horizon)
        ep = Episode(
            scenario_id="shadow", start=now.date(), n_steps=horizon, sessions=sessions, avail=avail,
            usep=np.full(horizon, usep_now),  # only step 0 is read: later prices are forecast inside RollingMPC
            regulation_price=zeros, demand_gross_mw=zeros, usep_pct_7d=zeros, timestamps=steps,
            n_ports=len(self.ports), fleet_kw=self.fleet_kw, contingency_reserve_price=np.full(horizon, conres_now))
        core = FleetCore(ep, self.cfg)
        solves, solve_s = self.mpc.stats.solves, self.mpc.stats.solve_s
        x, q, _ = self.mpc.plan(core)
        if self.mpc.stats.solves == solves:  # nothing to plan
            return {}, {}, record
        # safety layer: the same envelope and IL bound as FleetCore, on the conservative departure view
        safe = FleetCore(replace(ep, avail=avail_safe), self.cfg)
        env = safe.envelope()
        x = np.clip(np.maximum(x, env.must), 0.0, env.upper)
        q = np.clip(q, 0.0, safe.il_max(x))
        plan = self.mpc.last_plan
        sub = plan.episode
        record.update(
            n_evs=len(pids), solve_s=self.mpc.stats.solve_s - solve_s,
            plan_kw=(plan.charge.sum(axis=0) / DT_H).round(1).tolist(),
            fc_usep=np.asarray(sub.usep).round(1).tolist())
        return ({pid: float(x[i] / DT_H) for i, pid in enumerate(pids)},
                {pid: float(q[i]) for i, pid in enumerate(pids)}, record)

    def _credit_early_frames(self, arm: Arm, now: pd.Timestamp, week_start: pd.Timestamp, led: Ledger) -> Arm:
        """Charge the frames between arrival and confirmation at max_kw in both arms (no plan existed yet)."""
        eta, sess = self.cfg.eta_charge, arm.sess
        for j in range(int(round((now - sess.arrival_ts) / FRAME))):
            e = max(min(sess.max_kw * FRAME_H, arm.rem_u / eta), 0.0)
            arm.rem_u = max(arm.rem_u - eta * e, 0.0)
            frame_ts = sess.arrival_ts + j * FRAME
            if frame_ts >= week_start:
                usep, _ = self.prices.at(frame_ts)
                led.cost_u += usep * e / 1000.0
                led.cost_mpc += usep * e / 1000.0
                led.energy_u_kwh += e
                led.energy_mpc_kwh += e
        arm.rem_mpc = arm.rem_u
        return arm

    def run(self, occupied: np.ndarray, grid: pd.DatetimeIndex, week_start: pd.Timestamp) -> dict:
        """Replay over `occupied` (ports x 5-minute grid, tz-aware SGT). Frames before `week_start` are warm-up:
        sessions are tracked and charge uncontrolled in both arms, nothing is counted or recorded."""
        if grid.tz is None or week_start.tz is None:
            raise ValueError("grid and week_start must be tz-aware SGT")
        eta, penalty = self.cfg.eta_charge, self.cfg.unmet_penalty_sgd_per_kwh
        port_ids = list(self.ports)
        index_of = {pid: i for i, pid in enumerate(port_ids)}
        week_end = grid[-1] + FRAME
        arms: dict[str, Arm] = {}
        led = Ledger()
        frames: list[dict] = []
        plans: list[dict] = []
        held_kw: dict[str, float] = {}
        held_il: dict[str, float] = {}
        held_for: dict[str, pd.Timestamp] = {}  # port -> arrival of the session the held plan was made for

        for k, ts in enumerate(grid):
            ended = self.tracker.update(ts, {pid: bool(occupied[i, k]) for i, pid in enumerate(port_ids)})
            counting = ts >= week_start
            for sess in ended:
                arm = arms.pop(sess.port.ev_cp_id)
                if counting:
                    stay_min = (sess.departure_ts - sess.arrival_ts) / pd.Timedelta(minutes=1)
                    need = self.tracker.vehicle.estimate_need(sess.port.current, sess.max_kw, stay_min)
                    led.n_sessions += 1
                    led.unmet_mpc_kwh += max(need - (sess.need_kwh - arm.rem_mpc), 0.0)
                    led.unmet_u_kwh += max(need - (sess.need_kwh - arm.rem_u), 0.0)
            for pid, sess in self.tracker.active.items():
                if sess.confirmed and pid not in arms:
                    arms[pid] = self._credit_early_frames(Arm(sess, sess.need_kwh, sess.need_kwh), ts, week_start, led)

            if not counting:  # warm-up: both arms uncontrolled, identical state
                for arm in arms.values():
                    e = max(min(arm.sess.max_kw * FRAME_H, arm.rem_u / eta), 0.0)
                    arm.rem_u = max(arm.rem_u - eta * e, 0.0)
                    arm.rem_mpc = arm.rem_u
                continue

            usep, conres = self.prices.at(ts)
            if (ts - week_start) % STEP == pd.Timedelta(0):
                held_kw, held_il, rec = self.plan_step(ts, arms, int((week_end - ts) / STEP))
                held_for = {pid: arms[pid].sess.arrival_ts for pid in held_kw}
                plans.append(rec)

            agg_mpc = agg_u = il_kw = 0.0
            occ: list[list] = []
            for pid, sess in self.tracker.active.items():
                arm = arms.get(pid)
                if arm is None:  # plugged but not yet confirmed
                    occ.append([index_of[pid], 0.0, round(sess.need_kwh, 2), 0])
                    continue
                e_u = max(min(sess.max_kw * FRAME_H, arm.rem_u / eta), 0.0)
                # a plan belongs to the session it was made for: a car that took the port after the last
                # decision charges at max_kw with no IL offer until the next decision plans it
                own = held_for.get(pid) == sess.arrival_ts
                kw = held_kw[pid] if own else sess.max_kw
                e_m = max(min(kw * FRAME_H, arm.rem_mpc / eta), 0.0)
                q_kw = min(held_il.get(pid, 0.0), e_m / FRAME_H) if own else 0.0
                arm.rem_u = max(arm.rem_u - eta * e_u, 0.0)
                arm.rem_mpc = max(arm.rem_mpc - eta * e_m, 0.0)
                led.cost_u += usep * e_u / 1000.0
                led.cost_mpc += usep * e_m / 1000.0
                led.energy_u_kwh += e_u
                led.energy_mpc_kwh += e_m
                led.il_revenue += conres * q_kw * FRAME_H / 1000.0
                agg_u += e_u / FRAME_H
                agg_mpc += e_m / FRAME_H
                il_kw += q_kw
                occ.append([index_of[pid], round(e_m / FRAME_H, 2), round(arm.rem_mpc, 2), 1])
            frames.append({
                "t": ts.isoformat(), "k": len(plans) - 1, "occ": occ,
                "kw": round(agg_mpc, 1), "kw_u": round(agg_u, 1), "il_kw": round(il_kw, 1),
                "usep": round(usep, 1), "conres": round(conres, 1),
                # energy cost MPC, energy cost uncontrolled, IL offer revenue, net saving (S$), extra unmet (kWh)
                "cum": [round(led.cost_mpc, 2), round(led.cost_u, 2), round(led.il_revenue, 2),
                        round(led.saving_sgd(penalty), 2), round(led.unmet_mpc_kwh - led.unmet_u_kwh, 1)],
            })

        n_open = len(arms)  # still plugged at the end: stay unobserved, not counted as unmet
        solve = [r["solve_s"] for r in plans if r["n_evs"]]
        summary = {
            "n_ports": len(self.ports), "fleet_nameplate_kw": round(self.fleet_kw, 1),
            "n_sessions": led.n_sessions, "n_open_at_end": n_open, "n_flicker": self.tracker.n_flicker,
            "n_decisions": len(plans),
            "saving_sgd": round(led.saving_sgd(penalty), 2),
            "energy_saving_sgd": round(led.cost_u - led.cost_mpc, 2),
            "il_revenue_sgd": round(led.il_revenue, 2),
            "cost_mpc_sgd": round(led.cost_mpc, 2), "cost_uncontrolled_sgd": round(led.cost_u, 2),
            "unmet_mpc_kwh": round(led.unmet_mpc_kwh, 2), "unmet_u_kwh": round(led.unmet_u_kwh, 2),
            "energy_mpc_kwh": round(led.energy_mpc_kwh, 1), "energy_u_kwh": round(led.energy_u_kwh, 1),
            "unmet_penalty_sgd_per_kwh": penalty,
            "mean_solve_s": round(float(np.mean(solve)), 4) if solve else 0.0,
            "max_solve_s": round(float(np.max(solve)), 4) if solve else 0.0,
            "mean_il_kw": round(float(np.mean([f["il_kw"] for f in frames])), 2) if frames else 0.0,
            "max_il_kw": round(float(max((f["il_kw"] for f in frames), default=0.0)), 2),
            "departure_quantile": self.tracker.durations.departure_quantile,
            "safety_quantile": self.tracker.durations.safety_quantile,
            "price_source": SOURCE_LABEL, "forecast_source": FORECAST_LABEL,
            "forecast_method": self.mpc.forecast.method,
            "timezone": TZ,
        }
        return {"summary": summary, "frames": frames, "plans": plans}
