"""Cross-fitted quantile forecast for training on the fit period itself (reports/13_mpc_residual).

The quantile model the MPC uses on the validation weeks is fitted on all of 2025. Used on 2025 training weeks it
would forecast prices it was fitted on, so its errors there would be smaller than out of sample, and an RL residual
trained on them would learn too benign an error distribution. Here 2025 is cut into folds (quarters); the model for
fold k is fitted with every target in [start_k, end_k + buffer) left out, and a forecast made at `now` uses the
model of the fold that contains `now`. The buffer covers the longest horizon of a 7-day episode, so every target a
forecast from inside fold k can ask for was left out of that fold's fit. Features still read only prices at or
before `now`.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .quantile import QuantileForecast

TZ = "Asia/Singapore"
QUARTERS_2025 = tuple((pd.Timestamp(a, tz=TZ), pd.Timestamp(b, tz=TZ)) for a, b in (
    ("2025-01-01", "2025-04-01"), ("2025-04-01", "2025-07-01"), ("2025-07-01", "2025-10-01"),
    ("2025-10-01", "2026-01-01")))
BUFFER = pd.Timedelta(days=8)  # > 7-day episode horizon


@dataclass
class Fold:
    start: pd.Timestamp
    end: pd.Timestamp
    model: QuantileForecast


class CrossFitForecast:
    """Quantile forecast whose model depends on the fold of the decision time `now` (same interface as
    QuantileForecast for what the MPC and the residual environment use: predict, quantiles, history, with_series)."""

    method = "qr_median_crossfit"

    def __init__(self, folds: list[Fold]):
        self.folds = list(folds)
        self.taus = self.folds[0].model.taus

    @classmethod
    def fit(cls, market: pd.DataFrame, fit_end: pd.Timestamp, folds=QUARTERS_2025, buffer=BUFFER,
            **kw) -> "CrossFitForecast":
        out = []
        for a, b in folds:
            if b > fit_end:
                b = pd.Timestamp(fit_end)
            qf = QuantileForecast(market, fit_end, exclude=[(a, b + buffer)], **kw).fit()
            out.append(Fold(a, b, qf))
        return cls(out)

    def model(self, now: pd.Timestamp) -> QuantileForecast:
        for f in self.folds:
            if f.start <= now < f.end:
                return f.model
        raise ValueError(f"{now} is outside every fold")

    def predict(self, col: str, now: pd.Timestamp, steps: pd.DatetimeIndex) -> np.ndarray:
        return self.model(now).predict(col, now, steps)

    def quantiles(self, col: str, now: pd.Timestamp, steps: pd.DatetimeIndex) -> np.ndarray:
        return self.model(now).quantiles(col, now, steps)

    def history(self, col: str, now: pd.Timestamp, n: int) -> np.ndarray:
        return self.model(now).history(col, now, n)

    def with_series(self, market: pd.DataFrame) -> "CrossFitForecast":
        return CrossFitForecast([Fold(f.start, f.end, f.model.with_series(market)) for f in self.folds])
