"""Historical USEP spike events and a spike overlay for price scenarios (reports/11_robust_mpc).

The quantile-regression scenarios of forecast/quantile.py cut the 2% tails, so a robust plan built on them never
sees a real spike. This module resamples spikes from the fit period instead of predicting them:

    event      a maximal run of half-hours with USEP >= `factor` x the median of the 7 days up to and including
               the run's first step (the level known when the spike starts). It is stored as the ratio of each
               price in the run to that level, plus its start slot of the day.
    overlay    for each scenario, an event starts at each step with probability `rate_scale` x the historical
               onset rate of that slot of the day (circularly smoothed); it replaces the scenario's price by
               max(price, ratio x level), where `level` is the 7-day median at the decision time `now`, so the
               size of a spike follows today's price level and not the level of the fit period.

Only prices before `fit_end` are used to build the pool; the level comes from prices up to `now`.
Tests: tests/forecast/test_spike_scenarios.py.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

DAY, WEEK = 48, 336
PRICE_CAP = 4500.0  # S$/MWh, the highest USEP in the data (the market price ceiling)
MAX_EVENT_STEPS = 24  # longer runs are truncated: they are a regime, not a spike


def trailing_median(y: np.ndarray, window: int = WEEK) -> np.ndarray:
    """Median of the `window` steps up to and including each step (NaN while the history is shorter)."""
    return pd.Series(y).rolling(window, min_periods=window).median().to_numpy()


@dataclass
class SpikePool:
    ratios: list  # per event: price / level for each step of the event, level = trailing median at onset
    onset_rate: np.ndarray  # (48,) expected onsets per day in each slot of the day, smoothed
    rate_per_day: float
    factor: float

    @classmethod
    def fit(cls, usep: np.ndarray, end: int, slots: np.ndarray, factor: float = 2.0, smooth: int = 5) -> "SpikePool":
        """Pool from usep[:end]; `slots` gives the slot of the day (0..47) of each step of usep."""
        y = np.asarray(usep, float)[:end]
        med = trailing_median(y)
        ok = ~np.isnan(med)
        hot = ok & (y >= factor * np.where(ok, med, np.inf))
        ratios, onsets = [], []
        i = 0
        while i < end:
            if hot[i]:
                j = i
                while j < end and hot[j] and j - i < MAX_EVENT_STEPS:
                    j += 1
                ratios.append(y[i:j] / med[i])
                onsets.append(int(slots[i]))
                i = j
            else:
                i += 1
        if not ratios:
            raise ValueError("no spike events in the fit period")
        n_days = ok.sum() / DAY
        hist = np.bincount(onsets, minlength=DAY).astype(float)
        k = np.ones(smooth) / smooth
        wrapped = np.concatenate([hist[-smooth:], hist, hist[:smooth]])
        smoothed = np.convolve(wrapped, k, mode="same")[smooth:-smooth]
        return cls(ratios, smoothed / n_days, len(ratios) / n_days, factor)

    @classmethod
    def from_forecast(cls, qf, factor: float = 2.0) -> "SpikePool":
        """Pool from the USEP history a QuantileForecast was fitted on (targets before its fit_end)."""
        end = int(qf._pos([qf.fit_end])[0])
        ts = qf.t0 + pd.to_timedelta(np.arange(len(qf.y["usep_price"])) * 30, unit="min")
        return cls.fit(qf.y["usep_price"], end, np.asarray(ts.hour * 2 + ts.minute // 30), factor)

    def overlay(self, prices: np.ndarray, slots: np.ndarray, level: float, rng: np.random.Generator,
                rate_scale: float = 1.0) -> np.ndarray:
        """Copy of prices (K, T) with sampled spikes. `slots`: slot of the day of each of the T steps; step 0 is the
        known price and is never changed. Each scenario draws its own events."""
        out = np.array(prices, float)
        if rate_scale <= 0 or out.shape[1] < 2:
            return out
        p_on = np.clip(rate_scale * self.onset_rate[np.asarray(slots)], 0.0, 1.0)
        p_on[0] = 0.0
        k_idx, t_idx = np.nonzero(rng.random(out.shape) < p_on[None, :])
        which = rng.integers(len(self.ratios), size=len(k_idx))
        for k, t, e in zip(k_idx, t_idx, which, strict=True):
            r = self.ratios[e][: out.shape[1] - t]
            out[k, t:t + len(r)] = np.maximum(out[k, t:t + len(r)], r * level)
        return np.minimum(out, PRICE_CAP)
