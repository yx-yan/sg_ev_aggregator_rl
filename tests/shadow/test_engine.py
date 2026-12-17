import json

import numpy as np
import pandas as pd
import pytest

from sg_ev_rl.forecast.prices import PriceForecast
from sg_ev_rl.market.loader import TZ
from sg_ev_rl.scheduling.mpc import RollingMPC
from sg_ev_rl.shadow.engine import ShadowEngine, select_ports
from sg_ev_rl.shadow.prices import ReplayPrices
from sg_ev_rl.shadow.state import DurationModel, SessionTracker

DAY = pd.Timestamp("2026-09-10", tz=TZ)  # replay day; the day before is warm-up, 9 days of price history precede it


def make_engine(market, durations, ports, safety_quantile=0.05, control="per_ev", forecast="profile7"):
    return ShadowEngine(
        ports=ports,
        tracker=SessionTracker(ports, DurationModel(durations, safety_quantile=safety_quantile)),
        prices=ReplayPrices(market),
        mpc=RollingMPC(PriceForecast(market, forecast), control=control))


def two_day_grid():
    return pd.date_range(DAY - pd.Timedelta(days=1), periods=2 * 288, freq="5min")


def occupancy(grid, ports, runs):
    """runs: {port_id: [(start 'HH:MM' on the replay day, end 'HH:MM'), ...]}"""
    occ = np.zeros((len(ports), len(grid)), dtype=bool)
    for i, pid in enumerate(ports):
        for a, b in runs.get(pid, []):
            lo = grid.get_loc(DAY + pd.Timedelta(hours=int(a[:2]), minutes=int(a[3:])))
            hi = grid.get_loc(DAY + pd.Timedelta(hours=int(b[:2]), minutes=int(b[3:])))
            occ[i, lo:hi] = True
    return occ


@pytest.fixture
def ports(ac, dc):
    return {"AC1": ac, "DC1": dc}


@pytest.fixture
def run_day(market, durations, ports):
    runs = {"AC1": [("08:00", "20:00")], "DC1": [("18:00", "19:00"), ("12:00", "12:05")]}  # AC all day, DC + flicker
    grid = two_day_grid()
    engine = make_engine(market, durations, ports)
    out = engine.run(occupancy(grid, ports, runs), grid, DAY)
    return engine, out


def test_replay_runs_the_real_rolling_mpc(run_day):
    engine, out = run_day
    assert engine.mpc.stats.solves > 0 and engine.mpc.control == "per_ev"
    assert len(out["frames"]) == 288 and len(out["plans"]) == 48  # 5-minute frames, 30-minute decisions
    assert all(0 <= f["k"] < len(out["plans"]) for f in out["frames"])
    json.dumps(out)  # the page reads exactly this


def test_settlement_identity_and_counts(run_day):
    _, out = run_day
    s = out["summary"]
    assert s["n_sessions"] == 2 and s["n_flicker"] == 1  # the 5-minute DC run is flicker
    assert s["cost_uncontrolled_sgd"] > 0 and s["cost_mpc_sgd"] > 0 and s["n_open_at_end"] == 0
    expected = (s["energy_saving_sgd"] + s["il_revenue_sgd"]
                - s["unmet_penalty_sgd_per_kwh"] * (s["unmet_mpc_kwh"] - s["unmet_u_kwh"]))
    assert s["saving_sgd"] == pytest.approx(expected, abs=0.011)
    assert out["frames"][-1]["cum"][3] == s["saving_sgd"]
    # the last frame's cumulative ledger is the summary's
    assert out["frames"][-1]["cum"][:3] == [s["cost_mpc_sgd"], s["cost_uncontrolled_sgd"], s["il_revenue_sgd"]]


def test_power_never_exceeds_the_port_and_flows_only_while_occupied(run_day, ports):
    _, out = run_day
    max_kw = {"AC1": 7.4, "DC1": 50.0}
    ids = list(ports)
    for f in out["frames"]:
        t = pd.Timestamp(f["t"])
        for i, kw, _, conf in f["occ"]:
            assert 0 <= kw <= max_kw[ids[i]] + 1e-6
            assert conf or kw == 0
        occupied = {ids[o[0]] for o in f["occ"]}
        if t.hour == 3:
            assert occupied == set() and f["kw"] == 0 and f["kw_u"] == 0
        if t.hour == 12 and t.minute == 0:
            assert {ids[o[0]] for o in f["occ"] if o[3]} == {"AC1"}  # the DC flicker is shown but never confirmed
    kw = np.array([f["kw"] for f in out["frames"]])
    assert kw.max() > 0


def test_uncontrolled_arm_charges_at_full_power_from_plug_in(run_day):
    _, out = run_day
    f = next(f for f in out["frames"] if f["t"].startswith("2026-09-10T09:00"))
    assert f["kw_u"] == pytest.approx(7.4, abs=0.05)  # AC1 at its nameplate (below the 9.4 kW vehicle limit)


def test_car_leaving_mid_step_gets_energy_only_for_its_frames(market, durations, ports):
    grid = two_day_grid()
    occ = occupancy(grid, ports, {"AC1": [("10:00", "10:20")]})  # 20 minutes: 4 frames
    out = make_engine(market, durations, ports).run(occ, grid, DAY)
    s = out["summary"]
    assert s["energy_u_kwh"] == pytest.approx(7.4 * 20 / 60, rel=0.02)  # 4 frames at 7.4 kW
    assert s["energy_mpc_kwh"] <= s["energy_u_kwh"] + 1e-6
    assert s["n_sessions"] == 1


def test_unmet_is_measured_against_the_observed_stay(market, durations, ports):
    grid = two_day_grid()
    occ = occupancy(grid, ports, {"AC1": [("10:00", "10:20")]})
    s = make_engine(market, durations, ports).run(occ, grid, DAY)["summary"]
    # a 20-minute stay at 7.4 kW can deliver 0.92 * 7.4 / 3 kWh to the battery, and the uncontrolled arm does
    assert s["unmet_u_kwh"] == pytest.approx(0.0, abs=1e-6)


def test_plan_does_not_depend_on_prices_after_the_decision(market, durations, ports):
    grid = two_day_grid()
    occ = occupancy(grid, ports, {"AC1": [("16:00", "23:00")]})
    now = DAY + pd.Timedelta(hours=18)
    later = market.copy()
    after = later["interval_start"] > now
    later.loc[after, "usep_price"] = later.loc[after, "usep_price"] * 7 + 500
    first = make_engine(market, durations, ports).run(occ, grid, DAY)
    second = make_engine(later, durations, ports).run(occ, grid, DAY)
    plan_a = next(p for p in first["plans"] if p["t"].startswith("2026-09-10T18:00"))
    plan_b = next(p for p in second["plans"] if p["t"].startswith("2026-09-10T18:00"))
    assert plan_a["plan_kw"] == plan_b["plan_kw"] and plan_a["fc_usep"] == plan_b["fc_usep"]
    fa = next(f for f in first["frames"] if f["t"].startswith("2026-09-10T18:00"))
    fb = next(f for f in second["frames"] if f["t"].startswith("2026-09-10T18:00"))
    assert fa["occ"] == fb["occ"]  # same power at the decision time


def test_safety_layer_forces_full_power_when_the_car_may_leave_within_a_step(market, ports):
    # every observed stay is 30 minutes, so the conservative departure is one step away and nothing may be deferred
    short = {("AC", "weekday"): np.full(60, 30.0), ("AC", "weekend"): np.full(60, 30.0),
             ("DC", "weekday"): np.full(60, 30.0), ("DC", "weekend"): np.full(60, 30.0)}
    grid = two_day_grid()
    occ = occupancy(grid, ports, {"AC1": [("17:00", "21:00")]})  # but the car actually stays 4 h
    out = make_engine(market, short, ports).run(occ, grid, DAY)
    plugged = [f for f in out["frames"] if f["occ"] and f["occ"][0][3] and f["occ"][0][2] > 0.01]
    assert plugged and all(f["occ"][0][1] == pytest.approx(7.4, abs=0.05) for f in plugged)


def test_cheap_hours_attract_charging_when_there_is_slack(market, durations, ports):
    # an AC car plugged for a whole afternoon and evening: the plan should not simply match the uncontrolled arm
    grid = two_day_grid()
    occ = occupancy(grid, ports, {"AC1": [("08:00", "23:30")]})
    out = make_engine(market, durations, ports).run(occ, grid, DAY)
    s = out["summary"]
    assert s["energy_mpc_kwh"] > 0 and s["cost_mpc_sgd"] <= s["cost_uncontrolled_sgd"] + 1e-6


def test_engine_rejects_naive_grid_and_aggregate_control(market, durations, ports):
    grid = two_day_grid()
    engine = make_engine(market, durations, ports)
    with pytest.raises(ValueError):
        engine.run(np.zeros((2, len(grid)), bool), grid.tz_localize(None), DAY)
    with pytest.raises(ValueError):
        make_engine(market, durations, ports, control="aggregate")


def test_select_ports_stratified_deterministic_and_alive_only():
    rows = []
    for zone in ("CENTRAL", "EAST"):
        for current, n in (("AC", 90), ("DC", 10)):
            for i in range(n):
                rows.append({"ev_cp_id": f"{zone}-{current}-{i}", "zone": zone, "current": current,
                             "power_kw": 7.4 if current == "AC" else 50.0,
                             "first_seen": pd.Timestamp("2026-09-01"), "last_seen": pd.Timestamp("2026-11-01")})
    rows.append({"ev_cp_id": "late", "zone": "CENTRAL", "current": "AC", "power_kw": 7.4,
                 "first_seen": pd.Timestamp("2026-10-20"), "last_seen": pd.Timestamp("2026-11-01")})
    rows.append({"ev_cp_id": "norating", "zone": "CENTRAL", "current": "AC", "power_kw": np.nan,
                 "first_seen": pd.Timestamp("2026-09-01"), "last_seen": pd.Timestamp("2026-11-01")})
    ports = pd.DataFrame(rows)
    window = {"alive_from": pd.Timestamp("2026-10-04"), "alive_to": pd.Timestamp("2026-10-12")}
    a = select_ports(ports, n_ports=20, seed=7, **window)
    b = select_ports(ports, n_ports=20, seed=7, **window)
    assert list(a) == list(b) and len(a) == 20
    assert "late" not in a and "norating" not in a
    assert sum(p.current == "DC" for p in a.values()) == 2  # the 10 % DC share
    assert list(select_ports(ports, 20, seed=8, **window)) != list(a)


def test_a_new_car_on_the_same_port_does_not_inherit_the_previous_plan(market, durations, ports, monkeypatch):
    """Plans are per session: a car that takes a port between two decisions charges at max_kw until planned."""
    engine = make_engine(market, durations, ports)

    def hold_everything(now, live, steps_left):  # a controller that defers every planned car
        return {pid: 0.0 for pid in live}, {pid: 5.0 for pid in live}, {"t": now.isoformat(), "n_evs": len(live),
                                                                         "solve_s": 0.0, "plan_kw": [], "fc_usep": []}

    monkeypatch.setattr(engine, "plan_step", hold_everything)
    grid = two_day_grid()
    # car A on DC1 18:00-18:40 is planned at 18:30; car B arrives 18:45, confirmed 18:55, next decision 19:00
    out = engine.run(occupancy(grid, ports, {"DC1": [("18:00", "18:40"), ("18:45", "19:30")]}), grid, DAY)
    dc = list(ports).index("DC1")
    frame = {f["t"]: f for f in out["frames"]}
    kw_at = {t: next(o[1] for o in f["occ"] if o[0] == dc) for t, f in frame.items()
             if any(o[0] == dc and o[3] for o in f["occ"])}
    t = lambda hm: (DAY + pd.Timedelta(hours=int(hm[:2]), minutes=int(hm[3:]))).isoformat()  # noqa: E731
    assert kw_at[t("18:35")] == 0.0  # car A follows its own (deferring) plan
    assert kw_at[t("18:55")] == 50.0  # car B is not held to car A's plan
    assert frame[t("18:55")]["il_kw"] == 0.0  # nor to its IL offer
    assert kw_at[t("19:05")] == 0.0  # from the 19:00 decision on, B follows its own plan
