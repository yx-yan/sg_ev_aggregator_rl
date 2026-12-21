"""What the fleet controller knows about departures: declared by the driver, or estimated from the plug-in time.

The simulator's controllers know every connected car's actual departure (scenarios/episodes.py). A real
operator does not: the charger feed shows only that a port is occupied (reports/12_shadow_replay). This module
gives each session one of two information levels and returns the plugged-in share the controller BELIEVES is
left after each step (Episode.avail_after_plan); charging limits and unmet energy still use the actual stay.

    declared   the driver states the departure in an app. With `declare_error_prob`, a share of declarers leave
               earlier than they said (the same kind of error as scenarios/requests.early_departures), so the
               controller plans with a departure that is too late.
    estimated  the controller sees the arrival and the time already plugged in, and takes the `safety_quantile`
               quantile of the remaining plug-in time (the samples of shadow/state.DurationModel, re-estimated
               every step). Unlike the shadow engine, the estimated deadline has no one-step floor. If
               it falls inside the current step, the controller requests as much as possible now.

ASSUMPTIONS: the remaining need (kWh) is known for every car, as in the rest of the simulator; the estimator
uses the same calibrated duration samples the session generator draws from, so its estimate is as good as
the duration data allow (optimistic for the estimated case).
"""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from sg_ev_rl.shadow.state import MIN_TAIL_SAMPLES, DurationModel

from .episodes import DT_H, Episode

STEP = pd.Timedelta(hours=DT_H)


@dataclass(frozen=True)
class DepartureInfo:
    share_declared: float = 1.0  # share of sessions whose driver declares the departure
    safety_quantile: float = 0.05  # quantile of the remaining plug-in time used for the other sessions
    declare_error_prob: float = 0.0  # ASSUMPTION: share of declarers who leave earlier than declared ...
    declare_error_h: tuple[float, float] = (0.5, 3.0)  # ... by this much, uniform (as RequestConfig.early_h)
    margin_h: float = 0.0  # bring every declared deadline forward, including correct declarations

    def __post_init__(self):
        if not 0 <= self.share_declared <= 1 or not 0 <= self.declare_error_prob <= 1:
            raise ValueError("declaration and error probabilities must be in [0, 1]")
        if not 0 < self.safety_quantile < 1:
            raise ValueError("safety_quantile must be in (0, 1)")
        if not 0 <= self.declare_error_h[0] <= self.declare_error_h[1] or self.margin_h < 0:
            raise ValueError("expected a non-negative error interval and margin")

    @property
    def label(self) -> str:
        err = f"_err{self.declare_error_prob:g}" if self.declare_error_prob else ""
        margin = f"_margin{self.margin_h:g}" if self.margin_h else ""
        return f"f{self.share_declared:g}_q{self.safety_quantile:g}{err}{margin}"


def remaining_quantile(durations_min: np.ndarray, elapsed_min: float | np.ndarray, q: float):
    """Conditional remaining minutes. Use the longest samples for sparse tails, with no time floor."""
    samples = np.sort(durations_min)
    if not len(samples) or not 0 <= q <= 1:
        raise ValueError("expected duration samples and a quantile in [0, 1]")
    # Vectorised linear quantile on each suffix, conditioning on exact elapsed time.
    first = np.minimum(samples.searchsorted(elapsed_min, side="right"), max(len(samples) - MIN_TAIL_SAMPLES, 0))
    pos = first + q * (len(samples) - 1 - first)
    lo = np.floor(pos).astype(int)
    hi = np.ceil(pos).astype(int)
    duration = samples[lo] + (samples[hi] - samples[lo]) * (pos - lo)
    return np.maximum(duration - elapsed_min, 0.0)


def believed_after(arrival: pd.Timestamp | pd.DatetimeIndex, departure_believed: pd.Timestamp | pd.DatetimeIndex,
                   steps: pd.DatetimeIndex) -> np.ndarray:
    """Plugged-in share left after each step, in half-hours, excluding time before arrival."""
    end = (steps + STEP).where(steps + STEP > arrival, arrival)
    return np.clip((departure_believed - end) / STEP, 0.0, None).to_numpy(float)


def declarations(n: int, info: DepartureInfo, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Nested participation samples. Return who declares and the delay in their stated departure (hours)."""
    rng = np.random.default_rng(seed)
    declared = rng.random(n) < info.share_declared
    wrong = declared & (rng.random(n) < info.declare_error_prob)
    return declared, wrong * rng.uniform(*info.declare_error_h, n)


def with_departure_info(ep: Episode, durations: dict, info: DepartureInfo, seed: int) -> Episode:
    """Only the decision instants with observed presence are populated. Keep actual stays for execution."""
    if info.share_declared == 1.0 and info.declare_error_prob == 0.0 and info.margin_h == 0.0:
        return replace(ep, avail_after_plan=None)
    s = ep.sessions
    declared, late_h = declarations(len(s), info, seed)
    plan = np.zeros_like(ep.avail, dtype=float)
    # The presence mask selects which estimates are needed, never the time left on the current plug.
    i, t = np.nonzero(ep.avail > 0)
    known = declared[i]
    j, k = i[known], t[known]
    if len(j):
        departure = ((s["departure_ts"].iloc[j] - ep.timestamps[0]) / STEP).to_numpy(float)
        deadline = departure + (late_h[j] - info.margin_h) / DT_H
        plan[j, k] = np.maximum(deadline - k - 1, 0)

    i, t = i[~known], t[~known]
    if len(i):
        model = DurationModel(durations, safety_quantile=info.safety_quantile)
        a = pd.DatetimeIndex(s["arrival_ts"].iloc[i])
        now = ep.timestamps[t].where(ep.timestamps[t] > a, a)
        minute = pd.Timedelta(minutes=1)
        elapsed = ((now - a) / minute).to_numpy(float)
        groups = pd.DataFrame({"current": s["charger_type"].to_numpy()[i],
                               "day": np.where(a.day_of_week >= 5, "weekend", "weekday"), "hour": a.hour})
        for key, idx in groups.groupby(["current", "day", "hour"]).indices.items():
            rem = remaining_quantile(model.samples(*key), elapsed[idx], info.safety_quantile)
            plan[i[idx], t[idx]] = believed_after(a[idx], now[idx] + pd.to_timedelta(rem, unit="min"),
                                                 ep.timestamps[t[idx]])
    # Beyond the end of the episode there is no opportunity to make up a charge or back IL.
    np.minimum(plan, ep.n_steps - 1 - np.arange(ep.n_steps), out=plan)
    return replace(ep, avail_after_plan=plan)
