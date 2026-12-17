"""Price source for the historical replay.

The controller sees the realised price of the current step and the `profile7` forecast (mean of the same
half-hour over the 7 most recent days) for later steps; the forecast itself lives in `forecast/prices.py`
and is applied inside `RollingMPC`. This class only serves the realised series, which the engine uses to
settle cost. A live NEMS adapter would replace it
in a later round (design doc, section 1).
"""
import pandas as pd

SOURCE_LABEL = "historical market table (realised prices, replay)"
FORECAST_LABEL = "profile7 forecast (mean of the same half-hour over the last 7 days)"


class ReplayPrices:
    def __init__(self, market: pd.DataFrame):
        idx = pd.DatetimeIndex(market["interval_start"])
        if idx.tz is None:
            raise ValueError("market interval_start must be tz-aware SGT")
        self._usep = pd.Series(market["usep_price"].to_numpy(float), index=idx)
        self._conres = pd.Series(market["reserve_price_CONRESA"].to_numpy(float), index=idx)

    def at(self, ts: pd.Timestamp) -> tuple[float, float]:
        """(USEP, contingency reserve) in S$/MWh of the half-hour containing `ts`."""
        slot = ts.floor("30min")
        return float(self._usep.loc[slot]), float(self._conres.loc[slot])
