from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from test_fleet_env import START, make_sessions
from test_mpc import market_with_history

from sg_ev_rl.experiments.departure_info import add_savings, diagnose, grid, summarise
from sg_ev_rl.forecast.prices import PriceForecast
from sg_ev_rl.rl.common import rl_env_config
from sg_ev_rl.scenarios.departure_info import (
    DepartureInfo,
    believed_after,
    declarations,
    remaining_quantile,
    with_departure_info,
)
from sg_ev_rl.scenarios.episodes import DT_H, availability, episode_from_sessions
from sg_ev_rl.scheduling import fleet_rules as R
from sg_ev_rl.scheduling.mpc import RollingMPC, planning_avail, run_mpc
from sg_ev_rl.settlement.report import settle_episode
from sg_ev_rl.shadow.state import MIN_TAIL_SAMPLES
from sg_ev_rl.sim.fleet_env import FleetCore


def episode(rows):
    return episode_from_sessions(make_sessions(rows), market_with_history(), START, 1, len(rows), 50, "test")


def durations(minutes):
    return {("AC", "weekday"): np.full(MIN_TAIL_SAMPLES, minutes)}


def test_full_correct_information_is_identical_to_baseline():
    ep = episode([(0.25, 1.75, 10, 12), (0, 2, 10, 4), (23.5, 25, 7, 8)])
    known = with_departure_info(ep, {}, DepartureInfo(), seed=42)
    assert known.avail_after_plan is None
    fc = PriceForecast(market_with_history(), "profile7")
    for policy in (lambda e: R.run(e, R.Uncontrolled(), il_share=1),
                   lambda e: run_mpc(e, RollingMPC(fc, "aggregate"), rl_env_config())):
        a, b = policy(ep), policy(known)
        np.testing.assert_array_equal(a.schedule, b.schedule)
        assert settle_episode(a) == settle_episode(b)


def test_remaining_quantile_strict_survival_sparse_tail_and_no_floor():
    d = np.arange(40, 0, -1)
    for elapsed in (0, 9.75, 10, 20, 21, 40, 90):
        tail = np.sort(d[d > elapsed])
        if len(tail) < MIN_TAIL_SAMPLES:
            tail = np.sort(d)[-MIN_TAIL_SAMPLES:]
        for q in (0, 0.05, 0.25, 1):
            assert remaining_quantile(d, elapsed, q) == pytest.approx(max(0, np.quantile(tail - elapsed, q)))
    assert remaining_quantile(np.array([10, 20]), 5, 0.5) == 10
    with pytest.raises(ValueError):
        remaining_quantile(np.array([]), 0, 0.05)


def test_reestimate_uses_exact_elapsed_time():
    # At :30 the cohort that stays 30 minutes is still possible for a :01 arrival.
    samples = {("AC", "weekday"): np.repeat([30, 90], MIN_TAIL_SAMPLES)}
    ep = episode([(1 / 60, 1.5, 10, 6), (0, 1.5, 10, 6)])
    plan = with_departure_info(ep, samples, DepartureInfo(0), 0).avail_after_plan
    np.testing.assert_allclose(plan[:, 1], [0, 1])


def test_believed_after_excludes_prearrival_and_current_step():
    steps = episode([(0, 1, 10, 4)]).timestamps[:4]
    arrival = steps[1] + pd.Timedelta(minutes=15)
    np.testing.assert_allclose(believed_after(arrival, steps[3], steps), [1.5, 1, 0, 0])
    np.testing.assert_allclose(believed_after(arrival, arrival + pd.Timedelta(minutes=20), steps),
                               [2 / 3, 1 / 6, 0, 0])
    assert not believed_after(arrival, steps[0], steps).any()


def test_arrival_fraction_future_layout_and_episode_end():
    ep = episode([(0.25, 1, 10, 4), (0, 0.25, 10, 2), (23.75, 26, 10, 4)])
    ep = with_departure_info(ep, durations(85), DepartureInfo(0), 0)
    core = FleetCore(ep)
    # An arrival at :15 leaves 15 minutes in this step and 70 in the next three.
    np.testing.assert_allclose(planning_avail(core, np.array([0, 1])),
                               [[0.5, 1, 1, 1 / 3], [1, 1, 5 / 6, 0]])
    core.t = ep.n_steps - 1
    np.testing.assert_allclose(planning_avail(core, np.array([2])), [[0.5]])
    assert core.avail_after[2, -1] == 0
    assert core.step_energy(np.inf, il_share=1)["il_kw"] == 0


def test_estimated_mpc_cannot_see_unplug_even_in_current_step():
    short = episode([(0.25, 1.25, 10, 8)])
    s = short.sessions.copy()
    s["departure_ts"] += pd.Timedelta(hours=2)
    long = replace(short, sessions=s, avail=availability(s, short.timestamps[0], short.n_steps))
    cores = [FleetCore(with_departure_info(e, durations(100), DepartureInfo(0), 0)) for e in (short, long)]
    mpc = RollingMPC(PriceForecast(market_with_history()))
    for t in range(3):
        inputs = []
        for core in cores:
            env = core.envelope()
            x, q, _ = mpc.plan(core)
            plan = mpc.last_plan
            assert plan.episode.timestamps[0] == core.ep.timestamps[t]
            assert "departure_ts" not in plan.episode.sessions
            assert plan.episode.avail_after_plan is None
            inputs.append((env.upper, env.must, env.priority, plan.episode.avail, plan.charge, x, q))
            core.step_energy(0)
        for short_input, long_input in zip(*inputs, strict=True):
            np.testing.assert_array_equal(short_input, long_input)
    assert short.avail[0, t] == 0.5 and long.avail[0, t] == 1


@pytest.mark.parametrize("control", ["aggregate", "per_ev"])
def test_rolling_estimate_can_move_later_and_cause_a_real_loss(control):
    ep = episode([(0, 2 / 3, 10, 6)])
    ep.usep = np.full(ep.n_steps, 50.0)
    ep.usep[1] = 500
    samples = {("AC", "weekday"): np.repeat([20, 90], MIN_TAIL_SAMPLES)}
    ep = with_departure_info(ep, samples, DepartureInfo(0), 1)
    np.testing.assert_allclose(ep.avail_after_plan[0, :2], [0, 1])
    core = run_mpc(ep, RollingMPC(PriceForecast(market_with_history(), "perfect"), control))
    assert settle_episode(core)["unmet_kwh"] == pytest.approx(1.4)
    assert diagnose(core) == {"unmet_sessions": 1, "over_at_arrival": 0, "over_at_loss": 1}
    assert np.all(core.schedule <= ep.p_max[:, None] * DT_H * ep.avail + 1e-8)


def test_early_unplug_clips_delivery_without_reassigning_to_another_ev():
    ep = episode([(0, 0.25, 10, 2.3), (0, 1, 10, 4)])
    # Force an infeasible request on the first EV to isolate the physical power limit.
    ep.sessions.loc[0, "need_kwh"] = 5
    core = FleetCore(with_departure_info(ep, durations(120), DepartureInfo(0), 3))
    assert core.envelope().upper[0] == 5
    result = core.step_energy(5, il_share=1)
    np.testing.assert_allclose(core.schedule[:, 0], [2.5, 0])
    assert result["il_kw"] <= 5
    assert result["unmet_kwh"] == pytest.approx(2.7)


def test_estimation_works_without_departure_column():
    ep = episode([(0.25, 1.25, 10, 8)])
    ep = replace(ep, sessions=ep.sessions.drop(columns=["departure_ts"]))
    est = with_departure_info(ep, durations(100), DepartureInfo(0), 0)
    core = run_mpc(est, RollingMPC(PriceForecast(market_with_history())))
    assert core.done
    assert np.all(core.schedule <= ep.p_max[:, None] * DT_H * ep.avail + 1e-8)


def test_grid_has_distinct_runs_and_paired_declarations():
    assert len(grid()) == len({info.label for info in grid()}) == 19
    info = DepartureInfo(0.25, declare_error_prob=0.1)
    subset, late = declarations(1000, info, 42)
    more, delay = declarations(1000, replace(info, share_declared=0.75), 42)
    assert more[subset].all()
    assert 0 < np.count_nonzero(late) < subset.sum()
    np.testing.assert_array_equal(late[subset], delay[subset])
    with pytest.raises(ValueError):
        replace(info, margin_h=-1)


def test_margin_applies_to_all_declarers_and_keeps_the_same_draw():
    ep = episode([(0, 2, 10, 6)] * 20)
    info = DepartureInfo(0.75, 0.05, 0.5, (1, 1))
    declared, late = declarations(20, info, 2)
    assert 0 < (late > 0).sum() < declared.sum() < 20
    safe = with_departure_info(ep, durations(30), replace(info, margin_h=1), 2)
    expected = np.where(declared, 1 + 2 * late, 0)
    np.testing.assert_allclose(safe.avail_after_plan[:, 0], expected)
    assert safe.avail is ep.avail
    assert settle_episode(run_mpc(safe, RollingMPC(PriceForecast(market_with_history()))))["unmet_kwh"] < 1e-6


def test_penalties_are_alternatives_and_incentive_uses_actual_declaration_count():
    rows = []
    for week, n in enumerate([1, 3]):
        for policy, f, cost, unmet in (("B1_uncontrolled", 0, 20, 1), ("B4_mpc", 0, 18, 7), ("B4_mpc", 1, 17, 1)):
            rows.append(dict(split="validation", episode=week, policy=policy, info=str(f), share_declared=f,
                             safety_quantile=0.05, declare_error_prob=0, margin_h=0, net_cost_sgd=cost,
                             unmet_kwh=unmet, sessions=n, declared=n * f, wrong=0, il_revenue_sgd=1,
                             energy_cost_sgd=cost + 1, unmet_sessions=1))
    a = summarise(add_savings(pd.DataFrame(rows))).set_index("share_declared")
    assert a.loc[0, "penalised_saving_sgd_week"] == -4
    assert a.loc[0, "retail_saving_sgd_week"] == pytest.approx(-1.6)
    assert np.isnan(a.loc[0, "gain_per_declaration_sgd"])
    assert a.loc[1, "gain_per_declaration_sgd"] == 3.5
