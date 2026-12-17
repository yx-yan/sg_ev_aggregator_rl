import numpy as np
import pandas as pd
import pytest

from sg_ev_rl.shadow.state import DurationModel, PointVehicle, SessionTracker, occupancy_grid


def test_point_vehicle_is_the_mean_of_vehicle_assumptions():
    v = PointVehicle.from_assumptions()
    assert v.battery_kwh == pytest.approx(61.5)  # 0.3 * 50 + 0.4 * 60 + 0.3 * 75
    assert v.ac_accept_kw == pytest.approx(9.4)  # 0.4 * 7 + 0.6 * 11
    assert v.max_kw("AC", 7.4) == 7.4
    assert v.max_kw("AC", 22.0) == pytest.approx(9.4)
    assert v.max_kw("DC", 250.0) == 100.0
    assert 0 < v.estimate_need("AC", 7.4, 240.0) <= (0.9 - 0.45) * 61.5
    assert v.estimate_need("DC", 50.0, 45.0) <= (0.8 - 0.30) * 61.5
    assert v.estimate_need("AC", 7.4, 0.0) == 0.0
    # stay-limited: a 30 minute stay delivers eta * kW * 0.5 h at most
    assert v.estimate_need("AC", 7.4, 30.0) == pytest.approx(0.92 * 7.4 * 0.5)


def test_duration_model_conditional_remaining_and_floors():
    d = {("AC", "weekday"): np.arange(60.0, 660.0, 10.0)}  # 60 samples, 60..650 min
    m = DurationModel(d, safety_quantile=0.1)
    assert m.expected_total("AC", "weekday", 9) == pytest.approx(355.0)  # hour falls back to the group
    # elapsed 100: 55 samples above, mean remaining = mean(110..650) - 100
    assert m.expected_remaining("AC", "weekday", 9, 100.0) == pytest.approx(np.arange(110, 660, 10).mean() - 100)
    # the safe view is a low quantile of the same remaining time: earlier than the mean
    assert m.expected_remaining("AC", "weekday", 9, 100.0, safe=True) < m.expected_remaining("AC", "weekday", 9, 100.0)
    # fewer than 20 longer samples: the 20 longest stand in for the tail, never below one market step
    assert m.expected_remaining("AC", "weekday", 9, 500.0) == pytest.approx(np.arange(460, 660, 10).mean() - 500)
    assert m.expected_remaining("AC", "weekday", 9, 5000.0) == 30.0


def test_duration_model_rejects_bad_quantiles():
    with pytest.raises(ValueError):
        DurationModel({("AC", "weekday"): np.ones(30)}, safety_quantile=1.5)
    with pytest.raises(ValueError):
        DurationModel({})


def test_occupancy_grid_holds_state_from_before_the_window():
    events = pd.DataFrame({
        "ev_cp_id": ["AC1", "AC1", "DC1", "DC1"],
        "ts": pd.to_datetime(["2026-09-01 08:00", "2026-09-01 10:00", "2026-09-01 09:00", "2026-09-01 09:02"]),
        "status": [0, 1, 0, -2],  # DC1: occupied at 09:00, then an unknown code that must not end the session
    })
    grid = pd.date_range("2026-09-01 09:55", periods=4, freq="5min")  # starts after AC1 was plugged in
    occ = occupancy_grid(events, ["AC1", "DC1"], grid)
    assert occ[0].tolist() == [True, False, False, False]  # AC1 leaves at 10:00
    assert occ[1].tolist() == [True] * 4
    assert not occupancy_grid(events, ["AC1"], pd.date_range("2026-09-01 07:55", periods=1, freq="5min"))[0, 0]


def test_tracker_confirms_after_min_duration_and_drops_flicker(durations, ac, dc):
    tr = SessionTracker({"AC1": ac, "DC1": dc}, DurationModel(durations))
    t0 = pd.Timestamp("2026-09-01 08:00", tz="Asia/Singapore")
    at = lambda m: t0 + pd.Timedelta(minutes=m)  # noqa: E731
    for m in (0, 5):
        assert tr.update(at(m), {"AC1": True, "DC1": m == 5}) == []
    assert not tr.active["AC1"].confirmed  # 5 minutes in
    tr.update(at(10), {"AC1": True, "DC1": False})  # DC1 was a 5-minute flicker
    assert tr.active["AC1"].confirmed and tr.n_flicker == 1 and "DC1" not in tr.active
    ended = tr.update(at(40), {"AC1": False, "DC1": False})
    assert [s.port.ev_cp_id for s in ended] == ["AC1"] and ended[0].departure_ts == at(40)
    assert tr.active == {}


def test_expected_departure_is_after_now_and_safe_view_is_earlier(durations, ac):
    tr = SessionTracker({"AC1": ac}, DurationModel(durations, safety_quantile=0.05))
    t0 = pd.Timestamp("2026-09-02 08:00", tz="Asia/Singapore")  # Wednesday
    tr.update(t0, {"AC1": True})
    now = t0 + pd.Timedelta(minutes=60)
    sess = tr.active["AC1"]
    safe = tr.expected_departure(sess, now, safe=True)
    assert tr.expected_departure(sess, now) > safe >= now + pd.Timedelta(minutes=30)
