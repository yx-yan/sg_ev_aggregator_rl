"""Price forecasts for the rolling MPC, made at a decision time `now` from prices up to `now` only.

Methods (each forecasts every half-hour s >= now; the price at s = now is taken as known, as in the
RL observation and the B2 rule, which both see the current period's price):

    perfect    the realised price (look-ahead; an upper bound, not a baseline)
    last_day   price at the same slot on the most recent day with that slot at or before now
    last_week  price at the same slot one week back (or more, for horizons beyond a week)
    profile7   mean of the same slot over the 7 most recent days at or before now

Added in reports/8_forecast_mpc (same information set, no price after `now`):

    ewma           exponentially weighted mean of the same slot over the 14 most recent days; a day's weight
                   is 0.5 ** (age / halflife_days), age being how long before `now` that price was set
    profile7_level profile7 times a level correction: the last 24 h of actual prices over what the profile
                   would have predicted for them (clipped to [0.5, 2]); the correction fades with the
                   horizon, exp(-h / level_tau) with h in half-hours
    ewma_level     the same correction on top of ewma

None of the non-perfect methods reads a price after `now`; tests/sim/test_mpc.py and
tests/forecast/test_prices_new_methods.py check this.
Where the market table has too little history (the first days of 2025), profile7 averages the days
it has, last_week falls back to last_day, and last_day falls back to the price at `now`.
"""
import warnings

import numpy as np
import pandas as pd

STEP = pd.Timedelta(minutes=30)
DAY, WEEK = 48, 336
METHODS = ("perfect", "last_day", "last_week", "profile7")
NEW_METHODS = ("ewma", "profile7_level", "ewma_level")  # kept out of METHODS: experiments/mpc.py loops over it
ALL_METHODS = METHODS + NEW_METHODS
EWMA_DAYS = 14
LEVEL_CLIP = (0.5, 2.0)


class PriceForecast:
    def __init__(self, market: pd.DataFrame, method: str = "profile7", cols=("usep_price", "reserve_price_CONRESA"),
                 halflife_days: float = 3.0, level_tau: float = 24.0):
        if method not in ALL_METHODS:
            raise ValueError(f"unknown forecast method {method!r}, expected one of {ALL_METHODS}")
        self.method, self.halflife_days, self.level_tau = method, halflife_days, level_tau
        idx = pd.DatetimeIndex(market["interval_start"])
        self.series = {c: pd.Series(market[c].to_numpy(float), index=idx) for c in cols}

    def predict(self, col: str, now: pd.Timestamp, steps: pd.DatetimeIndex) -> np.ndarray:
        """Forecast of `col` at each timestamp in `steps` (all >= now), made at `now`."""
        h = np.asarray((steps - now) / STEP).round().astype(int)
        if (h < 0).any():
            raise ValueError("forecast steps must not be before now")
        if self.method == "perfect":
            return self._lookup(col, [steps])
        k_day = -(-h // DAY)  # ceil(h / 48): smallest whole-day shift that lands at or before now
        if self.method == "profile7":
            out = self._lookup(col, [steps - (k_day + j) * DAY * STEP for j in range(7)])
        elif self.method in NEW_METHODS:
            out = self._base(col, steps, k_day, h)
            if self.method.endswith("_level"):
                out = out * (1 + (self._level_ratio(col, now) - 1) * np.exp(-h / self.level_tau))
        elif self.method == "last_week":
            out = self._lookup(col, [steps - (-(-h // WEEK)) * WEEK * STEP])
        else:
            out = np.full(len(steps), np.nan)
        for shifted in (steps - k_day * DAY * STEP, steps - h * STEP):  # fallbacks: last_day, then now
            out = np.where(np.isnan(out), self._lookup(col, [shifted]), out)
        now_ = h == 0
        out[now_] = self._lookup(col, [steps[now_]])
        if np.isnan(out).any():
            raise ValueError(f"market history does not cover the {self.method} forecast of {col}")
        return out

    def _base(self, col: str, steps: pd.DatetimeIndex, k_day, h) -> np.ndarray:
        """Profile of the same slot on earlier days, as of `now` (ewma methods) or the plain 7-day mean."""
        n_days = 7 if self.method == "profile7_level" else EWMA_DAYS
        vals = self._stack(col, [steps - (k_day + j) * DAY * STEP for j in range(n_days)])
        if self.method == "profile7_level":
            w = np.ones(n_days)[:, None] * np.ones_like(vals[:1])
        else:
            age = (k_day + np.arange(n_days)[:, None]) - h / DAY  # days before `now`
            w = 0.5 ** (age / self.halflife_days)
        w = np.where(np.isnan(vals), 0.0, w)
        with np.errstate(all="ignore"):
            return (np.nan_to_num(vals) * w).sum(axis=0) / np.where(w.sum(axis=0) > 0, w.sum(axis=0), np.nan)

    def _level_ratio(self, col: str, now: pd.Timestamp) -> float:
        """Actual prices of the last 24 h over the profile's prediction for them (1 if undefined)."""
        past = pd.date_range(end=now, periods=DAY, freq=STEP)
        hindcast = self._base(col, past, np.ones(DAY, int), np.zeros(DAY))
        actual = self._stack(col, [past])[0]
        ok = np.isfinite(hindcast) & np.isfinite(actual)
        if not ok.any() or hindcast[ok].sum() <= 0:
            return 1.0
        return float(np.clip(actual[ok].sum() / hindcast[ok].sum(), *LEVEL_CLIP))

    def _stack(self, col: str, shifted: list) -> np.ndarray:
        s = self.series[col]
        return np.stack([s.reindex(ts).to_numpy(float) for ts in shifted])

    def _lookup(self, col: str, shifted: list) -> np.ndarray:
        vals = self._stack(col, shifted)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns stay NaN
            return np.nanmean(vals, axis=0)
