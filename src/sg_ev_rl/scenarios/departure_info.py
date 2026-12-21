"""What the fleet controller knows about departures: declared by the driver, or estimated from the plug-in time.

The simulator's controllers know every connected car's actual departure (scenarios/episodes.py). A real
operator does not: the charger feed shows only that a port is occupied (reports/12_shadow_replay). This module
gives each session one of two information levels and returns the plugged-in share the controller BELIEVES is
left after each step (Episode.avail_after_plan); charging limits and unmet energy still use the actual stay.

    declared   the driver states the departure in an app. With `declare_error`, a share of declarers leave
               earlier than they said (the same kind of error as scenarios/requests.early_departures), so the
               controller plans with a departure that is too late.
    estimated  the controller sees the arrival and the time already plugged in, and takes the `safety_quantile`
               quantile of the remaining plug-in time (the samples of shadow/state.DurationModel, re-estimated
               every step). Unlike the shadow engine, no one-step floor: a 20-minute fast-charging stay
               must be planned as one, or the conservative estimate is not conservative.

ASSUMPTIONS: the remaining need (kWh) is known for every car, as in the rest of the simulator; the estimator
uses the same calibrated duration samples the session generator draws from, so its estimate is as good as
the duration data allow (optimistic for the estimated case).
"""
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import pandas as pd

from sg_ev_rl.shadow.state import MIN_TAIL_SAMPLES, DurationModel

from .episodes import DT_H, Episode

STEP = pd.Timedelta(hours=DT_H)
ELAPSED_BIN_MIN = 5.0  # elapsed time is rounded to this for the quantile cache


@dataclass(frozen=True)
class DepartureInfo:
    share_declared: float = 1.0  # share of sessions whose driver declares the departure
    safety_quantile: float = 0.05  # quantile of the remaining plug-in time used for the other sessions
    declare_error_prob: float = 0.0  # ASSUMPTION: share of declarers who leave earlier than declared ...
    declare_error_h: tuple[float, float] = (0.5, 3.0)  # ... by this much, uniform (as RequestConfig.early_h)

    @property
    def label(self) -> str:
        err = f"_err{self.declare_error_prob:g}" if self.declare_error_prob else ""
        return f"f{self.share_declared:g}_q{self.safety_quantile:g}{err}"


def remaining_quantile(durations_min: np.ndarray, elapsed_min: float, q: float) -> float:
    """q-quantile of the remaining plug-in time given `elapsed_min` already plugged in (DurationModel's tail
    rule for a car that has outlived almost every sample), with no floor."""
    alive = durations_min[durations_min > elapsed_min]
    if len(alive) < MIN_TAIL_SAMPLES:
        alive = np.sort(durations_min)[-MIN_TAIL_SAMPLES:]
    return float(max(np.quantile(alive - elapsed_min, q), 0.0))


def believed_after(arrival: pd.Timestamp, departure_believed: pd.Timestamp, steps: pd.DatetimeIndex) -> np.ndarray:
    """Plugged-in share left after each step for a car believed to leave at `departure_believed`."""
    end = steps + STEP
    return np.clip((departure_believed - end) / STEP, 0.0, None).to_numpy(float)


def with_departure_info(ep: Episode, durations: dict, info: DepartureInfo, seed: int) -> Episode:
    """`ep` with Episode.avail_after_plan for `info`; the sessions and their actual stays are unchanged."""
    if info.share_declared >= 1.0 and info.declare_error_prob == 0.0:
        return replace(ep, avail_after_plan=None)  # the simulator's default: actual departures known
    rng = np.random.default_rng(seed)
    s = ep.sessions
    n, T = ep.avail.shape
    declared = rng.random(n) < info.share_declared
    wrong = declared & (rng.random(n) < info.declare_error_prob)
    late_h = rng.uniform(*info.declare_error_h, n)
    actual_after = np.cumsum(ep.avail[:, ::-1], axis=1)[:, ::-1] - ep.avail
    plan = np.zeros((n, T))
    model = DurationModel(durations, safety_quantile=info.safety_quantile)

    @lru_cache(maxsize=None)
    def remaining_min(current: str, day_type: str, hour: int, elapsed_bin: int) -> float:
        return remaining_quantile(model.samples(current, day_type, hour), elapsed_bin * ELAPSED_BIN_MIN,
                                  info.safety_quantile)

    steps = ep.timestamps
    arr = pd.to_datetime(s["arrival_ts"])
    dep = pd.to_datetime(s["departure_ts"])
    connected = ep.avail > 0
    first = np.argmax(connected, axis=1)
    last = ep.last_step
    for i in range(n):
        if not connected[i].any():
            continue
        span = slice(first[i], last[i] + 1)
        if declared[i] and not wrong[i]:
            plan[i, span] = actual_after[i, span]
            continue
        if declared[i]:
            plan[i, span] = believed_after(arr.iloc[i], dep.iloc[i] + pd.Timedelta(hours=late_h[i]), steps[span])
            continue
        a = arr.iloc[i]
        day_type = "weekend" if a.day_of_week >= 5 else "weekday"
        cur = s["charger_type"].iat[i]
        for t in range(first[i], last[i] + 1):
            now = max(steps[t], a)  # at step t the controller has seen the car plugged in since `a`
            elapsed = (now - a) / pd.Timedelta(minutes=1)
            rem = remaining_min(cur, day_type, a.hour, int(round(elapsed / ELAPSED_BIN_MIN)))
            plan[i, t] = believed_after(a, now + pd.Timedelta(minutes=rem), steps[t:t + 1])[0]
    return replace(ep, avail_after_plan=plan)
