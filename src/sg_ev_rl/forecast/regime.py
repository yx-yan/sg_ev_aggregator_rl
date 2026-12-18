"""Price-regime detector for the MPC + RL residual (docs/2026-12-18_mpc_rl_residual_design.md, section 3).

Three signals per half-hour t, each from USEP at or before t only:

    cusum        e_t = |USEP_t - f_t| / L_{t-1}, f_t the one-step median forecast of USEP_t made at t-1 (the
                 quantile model the MPC uses), L_{t-1} the mean USEP of the 7 days up to t-1;
                 g_t = max(0, g_{t-1} + e_t - k), k = 1.5 x the 2025 mean of e (one-sided CUSUM tuned to a
                 doubling of the mean error: k = (mu0 + mu1) / 2 with mu1 = 2 mu0)
    spike_count  half-hours in the last 7 days (incl. t) with USEP >= 2 x the median of the 7 days up to and
                 including that half-hour (the spike definition of forecast/spike_scenarios.py)
    level_ratio  median USEP of the last 3 days / median of the last 28 days (both incl. t)

Thresholds: for each signal its 95% ("q95") or 99% ("q99") quantile over 2025 (with cross-fitted forecasts for the
cusum, forecast/crossfit.py). Raw alarm = any signal above its threshold. Gate (fall back to the pure MPC) = a raw
alarm in the last HOLD steps incl. t, i.e. after an alarm the residual comes back only once all signals have stayed
below their thresholds for HOLD = 48 steps (one day). Only upward moves count (higher error, more spikes, higher
level), as in the design.

Change from the design note: the note set k to the 2025 median of e. e is right-skewed (2025: median 0.026, mean
0.096), so with that k the CUSUM drifts upwards all year (it reached 1,204 by the end of 2025 and never came back),
its "threshold" was just its value late in 2025, and it was on for every step of 2026. That is visible on 2025 alone.
With k above the in-control mean the statistic resets in normal periods, as a CUSUM should.

Tests: tests/forecast/test_regime.py (no look-ahead, one-step forecast = the MPC's, thresholds, hysteresis).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .crossfit import CrossFitForecast
from .quantile import TAUS, features
from .spike_scenarios import trailing_median

WEEK, DAY = 336, 48
SHORT, LONG = 3 * DAY, 28 * DAY
SPIKE_FACTOR = 2.0
HOLD = DAY
K_FACTOR = 1.5
SIGNALS = ("cusum", "spike_count", "level_ratio")
LEVELS = {"q95": 0.95, "q99": 0.99}
MID = TAUS.index(0.5)
L_FLOOR = 1.0


def _one_step(qf, col: str, n: np.ndarray, out: np.ndarray):
    y = qf.y[col]
    h = np.ones(len(n), int)
    f, scale = features(y, n, h, qf.halflife_days)
    ok = np.isfinite(f).all(axis=1)
    if ok.any():
        q = qf._quantiles_from_features(col, f[ok], scale[ok], h[ok])
        out[n[ok] + 1] = q[:, MID]


def one_step_forecast(model, col: str = "usep_price") -> np.ndarray:
    """f[t] = median forecast of col at step t made at t - 1, on the model's own series (NaN where undefined).
    For a CrossFitForecast the model of the fold that contains the decision time t - 1 is used."""
    base = model.folds[0].model if isinstance(model, CrossFitForecast) else model
    T = len(base.y[col])
    out = np.full(T, np.nan)
    n = np.arange(T - 1)
    if isinstance(model, CrossFitForecast):
        ts = base.t0 + pd.to_timedelta(n * 30, unit="min")
        for fold in model.folds:
            sel = n[(ts >= fold.start) & (ts < fold.end)]
            _one_step(fold.model, col, sel, out)
    else:
        _one_step(model, col, n, out)
    return out


def errors(y: np.ndarray, f: np.ndarray) -> np.ndarray:
    """e_t = |y_t - f_t| / mean(y_{t-WEEK} .. y_{t-1}) (NaN where undefined)."""
    y = np.asarray(y, float)
    level = pd.Series(y).rolling(WEEK, min_periods=WEEK).mean().shift(1).to_numpy()
    return np.abs(y - f) / np.maximum(level, L_FLOOR)


def cusum(e: np.ndarray, k: float) -> np.ndarray:
    """One-sided CUSUM, NaN until the first defined e; undefined e later adds nothing."""
    g = np.full(len(e), np.nan)
    acc, started = 0.0, False
    for t, v in enumerate(e):
        if np.isfinite(v):
            acc, started = max(0.0, acc + v - k), True
        if started:
            g[t] = acc
    return g


def signals(y: np.ndarray, f: np.ndarray, k: float) -> pd.DataFrame:
    y = np.asarray(y, float)
    e = errors(y, f)
    med = trailing_median(y)
    hot = pd.Series(np.where(np.isfinite(med), (y >= SPIKE_FACTOR * med).astype(float), np.nan))
    count = hot.rolling(WEEK, min_periods=WEEK).sum().to_numpy()
    s = pd.Series(y)
    level = (s.rolling(SHORT, min_periods=SHORT).median() / s.rolling(LONG, min_periods=LONG).median()).to_numpy()
    return pd.DataFrame({"e": e, "cusum": cusum(e, k), "spike_count": count, "level_ratio": level})


@dataclass
class RegimeDetector:
    k: float
    thresholds: dict  # level name -> {signal: threshold}

    @classmethod
    def fit(cls, y: np.ndarray, f: np.ndarray, mask: np.ndarray) -> "RegimeDetector":
        """k and the thresholds from the steps in `mask` (2025) only."""
        e = errors(y, f)
        k = K_FACTOR * float(np.nanmean(e[mask]))
        sig = signals(y, f, k)
        ok = mask & sig[list(SIGNALS)].notna().all(axis=1).to_numpy()
        thr = {name: {s: float(np.quantile(sig.loc[ok, s], q)) for s in SIGNALS} for name, q in LEVELS.items()}
        return cls(k, thr)

    def raw_alarms(self, sig: pd.DataFrame, level: str) -> pd.DataFrame:
        """Per signal: above its threshold (False where undefined)."""
        thr = self.thresholds[level]
        return pd.DataFrame({s: (sig[s] > thr[s]).fillna(False).to_numpy(bool) for s in SIGNALS})

    def gate(self, sig: pd.DataFrame, level: str) -> np.ndarray:
        raw = self.raw_alarms(sig, level).any(axis=1).astype(float)
        return raw.rolling(HOLD, min_periods=1).max().to_numpy().astype(bool)

    def evaluate(self, y: np.ndarray, f: np.ndarray) -> pd.DataFrame:
        """Signals, the signals over their q99 thresholds (for observations) and the gate of every level."""
        sig = signals(y, f, self.k)
        out = sig.copy()
        for s in SIGNALS:
            out[f"{s}_rel"] = sig[s] / self.thresholds["q99"][s]
        for level in LEVELS:
            out[f"gate_{level}"] = self.gate(sig, level)
        return out

    def to_dict(self) -> dict:
        return {"k": self.k, "k_rule": f"{K_FACTOR} x 2025 mean of e", "thresholds": self.thresholds,
                "hold_steps": HOLD, "spike_factor": SPIKE_FACTOR,
                "windows_steps": {"week": WEEK, "short": SHORT, "long": LONG}}

    @classmethod
    def from_dict(cls, d: dict) -> "RegimeDetector":
        return cls(float(d["k"]), {k: dict(v) for k, v in d["thresholds"].items()})
