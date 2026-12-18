"""MPC + RL residual (method line 2; docs/2026-12-18_mpc_rl_residual_design.md, sections 1-2).

At every 30-minute step the rolling MPC with the quantile-regression median forecast (qr_median, reports/8) plans
for the EVs plugged in now; its fleet energy for this step is E_mpc. The agent's action a in [-1, 1] moves it by at
most rho times the feasible band of the step:

    E = clip(E_mpc + rho * a * (E_max - E_min), E_min, E_max)

and E goes through FleetCore.step_energy(E, il_share=1) exactly like the aggregate MPC: projection onto
[E_min, E_max] (must-charge keeps every declared departure target reachable), least-laxity-first split, and all
backable interruptible load offered (il_max: no more than the EV draws, and only what it can make up before it
leaves). No constraint is added or relaxed, so a = 0 is the pure MPC (tests/rl/test_residual_env.py).

Reward per step (S$, divided by reward_scale_sgd):

    r_t = -[(c_t - c_t^MPC) + lambda_u unmet_t + beta a_t^2]

c_t = energy cost - IL revenue of the step; c_t^MPC the same for the pure MPC on the same episode (cached, see
rl/residual_data.py). c^MPC does not depend on the agent's actions, so subtracting it leaves the best policy
unchanged and only removes the week-to-week price level from the return. Without a cache the baseline is 0.

Observation: the fleet environment's observation (sim/fleet_env.observe, with relative price features when the
EnvConfig asks for them), then

    MPC plan     position of E_mpc in the band (-1..1); mean planned fleet energy 0.5-4 h and 4-12 h ahead
                 (share of the fleet rating per step)
    forecast     mean USEP median forecast over the next 6 h, and mean (q90 - q50) over them, both / trailing 7-day
                 mean USEP
    errors       log(USEP_t / forecast of t made at t-1) of the last step; mean |.| over the last 6 and 48 steps
                 (inside the episode)
    regime       the three detector signals (forecast/regime.py) over their 2025 q99 thresholds; 0 without a detector

Everything uses prices at or before `now` only.

Fallback (design section 3.3): with ResidualConfig.gate = "q95" or "q99" and a task that carries the detector's
output, the action is replaced by 0 (pure MPC) at every step where that gate is on. The observation does not include
the gate, so one trained policy serves every gate level (the level is chosen on the validation weeks).
"""
from collections.abc import Callable
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
import pandas as pd

from sg_ev_rl.forecast.quantile import TAUS, QuantilePoint
from sg_ev_rl.scenarios.episodes import DT_H, Episode
from sg_ev_rl.scheduling.mpc import RollingMPC
from sg_ev_rl.sim.fleet_env import OBS_CLIP, EnvConfig, FleetCore, obs_dim, observe

PLAN_BINS = ((1, 9), (9, 25))  # steps ahead: 0.5-4 h and 4-12 h
FC_STEPS = 12  # forecast features over the next 6 h
WEEK = 336
MID, HI = TAUS.index(0.5), TAUS.index(0.9)
REGIME_OBS = ("cusum_rel", "spike_count_rel", "level_ratio_rel")
N_EXTRA = 1 + len(PLAN_BINS) + 2 + 3 + len(REGIME_OBS)
BAND_TOL = 1e-9


@dataclass(frozen=True)
class ResidualConfig:
    rho: float = 0.25  # largest move, share of the step's feasible band
    action_penalty_sgd: float = 0.001  # beta: S$ per unit a^2 per step, so that "no idea" means a = 0
    reward_scale_sgd: float = 2.0
    gate: str | None = None  # "q95" / "q99": fall back to the pure MPC while the detector's gate is on


@dataclass
class ResidualTask:
    """One episode with the forecast the MPC uses on it (QuantileForecast or CrossFitForecast) and, for training,
    the pure MPC's net cost per step on the same episode."""

    episode: Episode
    forecast: object
    mpc_cost: np.ndarray | None = None
    meta: dict = field(default_factory=dict)
    regime: pd.DataFrame | None = None  # RegimeDetector.evaluate rows for the episode's steps


def residual_setpoint(e_mpc: float, e_min: float, e_max: float, rho: float, a: float) -> float:
    band = max(e_max - e_min, 0.0)
    return float(np.clip(e_mpc + rho * float(np.clip(a, -1.0, 1.0)) * band, e_min, e_max))


def step_net_cost(info: dict) -> float:
    return info["cost_sgd"] - info["il_revenue_sgd"] + info["deg_cost_sgd"]


class ResidualRunner:
    """FleetCore + rolling qr_median MPC; `step(a)` applies the residual setpoint and re-plans."""

    def __init__(self, task: ResidualTask, env_cfg: EnvConfig = EnvConfig(), cfg: ResidualConfig = ResidualConfig(),
                 seed: int | None = None):
        self.task, self.cfg = task, cfg
        self.core = FleetCore(task.episode, env_cfg, seed)
        self.mpc = RollingMPC(QuantilePoint(task.forecast))
        self.fc = task.forecast
        self.log_err: list[float] = []
        self.prev_fc: float | None = None  # forecast of the current step's USEP made one step earlier
        self.setpoints: list[tuple[float, float, float, float]] = []  # (E_mpc, E_min, E_max, E) per step
        self.gated: list[bool] = []
        if cfg.gate is not None and task.regime is None:
            raise ValueError("a gate needs a task with the detector's output (ResidualTask.regime)")
        if task.regime is not None and len(task.regime) != task.episode.n_steps:
            raise ValueError("ResidualTask.regime must have one row per episode step")
        self._advance()

    def _advance(self):
        """Plan for the current step and compute the observation features (once per step)."""
        core = self.core
        if core.done:
            return
        t, ep = core.t, core.ep
        solves = self.mpc.stats.solves
        x, _, _ = self.mpc.plan(core)
        self.e_mpc = float(x.sum())
        self.env = core.envelope()
        fresh = self.mpc.stats.solves > solves
        scale = ep.fleet_kw * DT_H
        band = self.env.e_max - self.env.e_min
        pos = 2 * (self.e_mpc - self.env.e_min) / band - 1 if band > BAND_TOL else 0.0
        plan = []
        tot = self.mpc.last_plan.charge.sum(axis=0) if fresh else np.zeros(0)
        for lo, hi in PLAN_BINS:
            seg = tot[lo:hi]
            plan.append(float(seg.sum()) / (hi - lo) / scale)
        now = ep.timestamps[t]
        q = self.fc.quantiles("usep_price", now, pd.date_range(now, periods=FC_STEPS + 1, freq="30min"))[1:]
        level = max(float(np.mean(self.fc.history("usep_price", now, WEEK))), 1.0)
        fc = [float(q[:, MID].mean()) / level, float((q[:, HI] - q[:, MID]).mean()) / level]
        if self.prev_fc is not None:
            self.log_err.append(float(np.log(max(ep.usep[t], 1.0) / max(self.prev_fc, 1.0))))
        self.prev_fc = float(q[0, MID])
        e = np.asarray(self.log_err)
        err = [e[-1] if len(e) else 0.0, float(np.abs(e[-6:]).mean()) if len(e) else 0.0,
               float(np.abs(e[-48:]).mean()) if len(e) else 0.0]
        reg = [0.0] * len(REGIME_OBS)
        if self.task.regime is not None:
            reg = [float(np.nan_to_num(self.task.regime[c].iloc[t])) for c in REGIME_OBS]
        self.extra = np.asarray([pos, *plan, *fc, *err, *reg], np.float32)

    def gate_on(self) -> bool:
        g = self.cfg.gate
        return g is not None and bool(self.task.regime[f"gate_{g}"].iloc[self.core.t])

    def observation(self) -> np.ndarray:
        obs = np.concatenate([observe(self.core), self.extra])
        return np.clip(np.nan_to_num(obs), -OBS_CLIP, OBS_CLIP).astype(np.float32)

    def step(self, a: float) -> dict:
        env = self.env
        gated = self.gate_on()
        self.gated.append(gated)
        if gated:
            a = 0.0
        e = residual_setpoint(self.e_mpc, env.e_min, env.e_max, self.cfg.rho, a)
        self.setpoints.append((self.e_mpc, env.e_min, env.e_max, e))
        info = self.core.step_energy(e, il_share=1.0)
        self._advance()
        return info


class ResidualMPCEnv(gym.Env):
    """Action a in [-1, 1]^1 (see module docstring). `tasks`: a list of ResidualTask or a callable rng -> task."""

    metadata = {"render_modes": []}

    def __init__(self, tasks: list[ResidualTask] | Callable, env_cfg: EnvConfig = EnvConfig(),
                 cfg: ResidualConfig = ResidualConfig()):
        self.tasks, self.env_cfg, self.cfg = tasks, env_cfg, cfg
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.n_obs = obs_dim(env_cfg) + N_EXTRA
        self.observation_space = gym.spaces.Box(-OBS_CLIP, OBS_CLIP, (self.n_obs,), np.float32)
        self.runner: ResidualRunner | None = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "task" in options:
            task = options["task"]
        elif callable(self.tasks):
            task = self.tasks(self.np_random)
        else:
            task = self.tasks[int(self.np_random.integers(len(self.tasks)))]
        self.runner = ResidualRunner(task, self.env_cfg, self.cfg, seed=int(self.np_random.integers(2**63)))
        return self.runner.observation(), {}

    def step(self, action):
        r = self.runner
        a = float(np.clip(np.asarray(action, float).reshape(-1)[0], -1, 1))
        t = r.core.t
        info = r.step(a)
        c = step_net_cost(info)
        base = 0.0 if r.task.mpc_cost is None else float(r.task.mpc_cost[t])
        cost = (c - base) + self.env_cfg.unmet_penalty_sgd_per_kwh * info["unmet_kwh"] \
            + self.cfg.action_penalty_sgd * a * a
        info = {**info, "net_cost_sgd": c, "mpc_net_cost_sgd": base, "action": a, "gated": r.gated[-1]}
        done = r.core.done
        obs = np.zeros(self.n_obs, np.float32) if done else r.observation()
        return obs, float(-cost / self.cfg.reward_scale_sgd), done, False, info


def run_residual(task: ResidualTask, policy: Callable[[np.ndarray], float], env_cfg: EnvConfig = EnvConfig(),
                 cfg: ResidualConfig = ResidualConfig(), seed: int | None = None) -> ResidualRunner:
    """Roll out `policy(obs) -> a` on one task; the finished runner holds the FleetCore and the setpoints."""
    r = ResidualRunner(task, env_cfg, cfg, seed)
    while not r.core.done:
        r.step(policy(r.observation()))
    return r


def mpc_step_costs(task: ResidualTask, env_cfg: EnvConfig = EnvConfig()) -> np.ndarray:
    """Net cost per step of the pure MPC (a = 0) on the task: the reward baseline c^MPC."""
    core = run_residual(task, lambda obs: 0.0, env_cfg).core
    log = core.log
    return np.asarray(log.cost_sgd) - np.asarray(log.il_revenue_sgd) + np.asarray(log.deg_cost_sgd)
