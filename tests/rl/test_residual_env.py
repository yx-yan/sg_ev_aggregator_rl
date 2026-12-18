"""Design note 5.4 step 1: a = 0 is the pure MPC; any action keeps departure energy and IL within limits."""
from dataclasses import replace

import numpy as np
import pytest
from conftest import make_task

from sg_ev_rl.forecast.quantile import QuantilePoint
from sg_ev_rl.rl.residual_env import (
    ResidualConfig,
    ResidualMPCEnv,
    mpc_step_costs,
    residual_setpoint,
    run_residual,
)
from sg_ev_rl.scenarios.episodes import DT_H
from sg_ev_rl.scheduling.mpc import RollingMPC, run_mpc
from sg_ev_rl.sim.fleet_env import EnvConfig, FleetCore


def test_setpoint_stays_in_band_and_within_rho():
    assert residual_setpoint(5.0, 2.0, 10.0, 0.25, 0.0) == 5.0
    assert residual_setpoint(5.0, 2.0, 10.0, 0.25, 1.0) == 7.0
    assert residual_setpoint(5.0, 2.0, 10.0, 0.25, -3.0) == 3.0  # action clipped to -1
    assert residual_setpoint(9.5, 2.0, 10.0, 0.25, 1.0) == 10.0  # band edge
    assert residual_setpoint(4.0, 4.0, 4.0, 0.5, 1.0) == 4.0  # no band, no effect


def test_zero_action_reproduces_rolling_mpc_exactly(task):
    cfg = EnvConfig()
    ref = run_mpc(task.episode, RollingMPC(QuantilePoint(task.forecast)), cfg)
    core = run_residual(task, lambda obs: 0.0, cfg).core
    for k in ("energy_kwh", "cost_sgd", "il_kw", "il_revenue_sgd", "unmet_kwh"):
        np.testing.assert_array_equal(getattr(core.log, k), getattr(ref.log, k), err_msg=k)
    np.testing.assert_array_equal(core.schedule, ref.schedule)


def test_baseline_makes_zero_action_rewards_zero(task):
    task.mpc_cost = mpc_step_costs(task)
    env = ResidualMPCEnv([task], EnvConfig())
    env.reset(seed=0, options={"task": task})
    done, rewards = False, []
    while not done:
        _, r, done, _, info = env.step(np.zeros(1, np.float32))
        rewards.append(r)
        assert info["net_cost_sgd"] == info["mpc_net_cost_sgd"]
    assert len(rewards) == task.episode.n_steps
    assert np.abs(rewards).max() < 1e-12  # only float dust from the unmet term


@pytest.mark.parametrize("il_prob", [0.0, 1.0])
def test_random_actions_keep_departure_energy_and_il_limits(market, qf, monkeypatch, il_prob):
    checks = []
    orig = FleetCore._apply

    def spy(self, x, env, setpoint, q, d=None):
        checks.append((q.copy(), self.il_max(x), x.copy(), env.e_min, env.e_max, float(x.sum())))
        return orig(self, x, env, setpoint, q, d)

    monkeypatch.setattr(FleetCore, "_apply", spy)
    cfg = EnvConfig(il_activation_prob=il_prob)
    for seed in range(3):
        task = make_task(market, qf, seed=10 + seed)
        rng = np.random.default_rng(seed)
        r = run_residual(task, lambda obs, rng=rng: float(rng.choice([-1.0, 1.0, rng.uniform(-1, 1)])), cfg,
                         ResidualConfig(rho=1.0), seed=seed)
        core = r.core
        assert sum(core.log.unmet_kwh) < 1e-6  # every session leaves on time here: the target must be met
        assert np.clip(core.remaining, 0, None).max() < 1e-6
        for e_mpc, lo, hi, e in r.setpoints:
            assert lo - 1e-9 <= e <= hi + 1e-9
            assert abs(e - e_mpc) <= 1.0 * (hi - lo) + 1e-9 or e_mpc < lo or e_mpc > hi
        if il_prob == 1.0:
            assert any(core.log.il_activated)
    for q, qmax, x, lo, hi, tot in checks:
        assert (q <= qmax + 1e-9).all() and (q <= x / DT_H + 1e-9).all()
        assert lo - 1e-6 <= tot <= hi + 1e-6


def test_residual_moves_energy_but_not_out_of_band(task):
    up = run_residual(task, lambda obs: 1.0, EnvConfig(), ResidualConfig(rho=0.5))
    zero = run_residual(task, lambda obs: 0.0, EnvConfig())
    assert sum(up.core.log.energy_kwh[:10]) > sum(zero.core.log.energy_kwh[:10])  # charges earlier
    assert sum(up.core.log.unmet_kwh) < 1e-6


def test_observation_shape_and_values(market, qf):
    cfg = EnvConfig(relative_prices=True)
    task = make_task(market, qf)
    env = ResidualMPCEnv(lambda rng: task, cfg)
    obs, _ = env.reset(seed=1)
    assert obs.shape == env.observation_space.shape and obs.dtype == np.float32
    for _ in range(60):
        obs, _, done, _, _ = env.step(env.action_space.sample())
        assert np.isfinite(obs).all() and env.observation_space.contains(obs)
    extra = env.runner.extra
    assert -1 - 1e-6 <= extra[0] <= 1 + 1e-6  # position of E_mpc in the band
    assert extra[3] > 0  # median forecast / trailing mean


def test_without_cache_the_reward_is_minus_cost(task):
    env = ResidualMPCEnv([replace(task, mpc_cost=None)], EnvConfig(), ResidualConfig(action_penalty_sgd=0.0))
    env.reset(seed=0)
    _, r, _, _, info = env.step(np.zeros(1, np.float32))
    assert r == pytest.approx(-info["net_cost_sgd"] / 2.0)


def _task_with_regime(market, qf, gate_steps):
    from sg_ev_rl.forecast.regime import RegimeDetector, one_step_forecast
    from sg_ev_rl.rl.residual_data import regime_rows

    task = make_task(market, qf)
    y = market["usep_price"].to_numpy()
    det = RegimeDetector.fit(y, one_step_forecast(qf), np.ones(len(y), bool))
    t0 = market.index[market["interval_start"] == task.episode.timestamps[0]][0]
    win = market.iloc[:t0 + task.episode.n_steps]
    task.regime = regime_rows(det, win, qf, task.episode.n_steps)
    for level in ("q95", "q99"):
        task.regime[f"gate_{level}"] = False
        task.regime.loc[list(gate_steps), f"gate_{level}"] = True
    return task


def test_gate_forces_the_pure_mpc_while_on(market, qf):
    gate_steps = range(10, 40)
    task = _task_with_regime(market, qf, gate_steps)
    r = run_residual(task, lambda obs: 1.0, EnvConfig(), ResidualConfig(rho=0.5, gate="q99"))
    for t, (e_mpc, lo, hi, e) in enumerate(r.setpoints):
        if t in gate_steps:
            assert r.gated[t] and e == pytest.approx(float(np.clip(e_mpc, lo, hi)))
        else:
            assert not r.gated[t]
    assert any(e != pytest.approx(float(np.clip(m, lo, hi))) for m, lo, hi, e in r.setpoints[:10])
    # without a gate the same task is not held back, and the regime signals are in the observation
    r2 = run_residual(task, lambda obs: 1.0, EnvConfig(), ResidualConfig(rho=0.5))
    assert not any(r2.gated)
    assert np.isfinite(r2.extra).all() and (r2.extra[-3:] != 0).any()


def test_gate_needs_the_detector_output(task):
    with pytest.raises(ValueError, match="detector"):
        run_residual(task, lambda obs: 0.0, EnvConfig(), ResidualConfig(gate="q99"))
