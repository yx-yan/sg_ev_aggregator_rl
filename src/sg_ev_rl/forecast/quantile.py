"""Probabilistic price forecasts: linear quantile regression on pre-`now` features, and scenario sampling.

For a decision time `now` (index n on the half-hourly grid) and a target step m = n + h (h >= 1), the
price y_m is described by its quantiles at TAUS. The model is one linear quantile regression per
(price column, horizon bucket, tau), fitted once by linear programming (HiGHS) on origins whose target
lies before `fit_end`. Features use only prices at or before `now`, and are divided by the trailing
7-day mean L so that the fit carries across price levels (the 2026 test period has about twice the
2025 level):

    profile7   mean of the same slot over the 7 latest days            f_prof7   / L
    ewma       the same with weights 0.5 ** (age / halflife_days)      f_ewma    / L
    last_day   same slot on the latest day at or before now            f_lastday / L
    now        price at now, mean of the last 6 steps, mean of 48      f_now.. / L

The price at h = 0 is known (as for the point forecasts) and is returned as is.

Scenarios: u_t = Phi(z_t) with z an AR(1) process in the step index (autocorrelation, and the correlation
between USEP and the reserve price, estimated from the PIT scores on the fit data), prices from the
quantile function. The quantile function is linear between TAUS and flat outside [TAUS[0], TAUS[-1]], so
the extreme 2% tails are cut: scenario means are slightly low in spike-prone hours.

Cross-fitting (reports/13_mpc_residual): `exclude` drops every training row whose target lies in one of the given
[start, end) ranges, so a model can forecast inside those ranges out of sample (forecast/crossfit.py). With no
ranges the fit is unchanged (same random draws). `with_series` applies a fitted model to another price series, e.g.
an augmented copy of the training prices; the features still read only prices at or before `now`.

Tests: tests/forecast/test_quantile.py (no look-ahead, fit/predict shapes, calibration on synthetic data) and
tests/forecast/test_crossfit.py (exclusion, other series, level equivariance).
"""
import copy

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, identity
from scipy.stats import norm

from .prices import DAY, EWMA_DAYS, STEP

TAUS = (0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98)
BUCKET_EDGES = (1, 2, 4, 8, 16, 32, 64, 128)  # bucket b holds horizons edges[b] <= h < edges[b+1]; the last is open
WEEK = 7 * DAY
MIN_HISTORY = EWMA_DAYS * DAY  # origins need 14 days of past prices
L_FLOOR = 1.0  # S$/MWh, so that a reserve price of 0 for a week does not blow up the scaling
COLS = ("usep_price", "reserve_price_CONRESA")
N_FEATURES = 7  # intercept + six features


def bucket_of(h: np.ndarray) -> np.ndarray:
    return np.minimum(np.searchsorted(BUCKET_EDGES, h, side="right") - 1, len(BUCKET_EDGES) - 2)


def features(y: np.ndarray, n: np.ndarray, h: np.ndarray, halflife_days: float) -> tuple[np.ndarray, np.ndarray]:
    """Feature matrix (N, N_FEATURES) and scale L (N,) for origins n and horizons h >= 1.

    Reads y only at positions <= n. Rows whose features are undefined (history too short) are NaN."""
    n, h = np.asarray(n, int), np.asarray(h, int)
    k = -(-h // DAY)
    m = n + h
    days = np.arange(EWMA_DAYS)[:, None]
    pos = m[None, :] - (k[None, :] + days) * DAY  # (14, N): same slot on earlier days
    ok = pos >= 0
    vals = np.where(ok, y[np.clip(pos, 0, None)], np.nan)
    age = (k[None, :] + days) - h[None, :] / DAY
    w = np.where(np.isnan(vals), 0.0, 0.5 ** (age / halflife_days))
    ewma = (np.nan_to_num(vals) * w).sum(axis=0) / np.where(w.sum(axis=0) > 0, w.sum(axis=0), np.nan)
    prof7 = vals[:7].mean(axis=0)  # NaN unless all seven days exist: training origins always have them
    last_day = vals[0]
    recent = n[None, :] - np.arange(WEEK)[:, None]
    recent_ok = recent >= 0
    rv = np.where(recent_ok, y[np.clip(recent, 0, None)], np.nan)
    scale = np.maximum(rv.mean(axis=0), L_FLOOR)
    f = np.column_stack([np.ones(len(n)), prof7 / scale, ewma / scale, last_day / scale,
                         y[n] / scale, rv[:6].mean(axis=0) / scale, rv[:DAY].mean(axis=0) / scale])
    return f, scale


def fit_quantile_regression(x: np.ndarray, y: np.ndarray, tau: float) -> np.ndarray:
    """argmin_b sum rho_tau(y - x b) as a linear program."""
    n, p = x.shape
    a_eq = hstack([csr_matrix(x), identity(n, format="csr"), -identity(n, format="csr")], format="csr")
    cost = np.r_[np.zeros(p), np.full(n, tau), np.full(n, 1 - tau)]
    bounds = [(None, None)] * p + [(0, None)] * (2 * n)
    res = linprog(cost, A_eq=a_eq, b_eq=y, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"quantile regression failed: {res.message}")
    return res.x[:p]


def pinball(y: np.ndarray, q: np.ndarray, taus=TAUS) -> float:
    """Mean pinball loss of quantile forecasts q (N, len(taus)) against y (N,)."""
    d = y[:, None] - q
    t = np.asarray(taus)[None, :]
    return float(np.mean(np.maximum(t * d, (t - 1) * d)))


class QuantileForecast:
    """Quantile regression forecast of the market columns, fitted on targets before `fit_end`."""

    method = "qr_median"

    def __init__(self, market: pd.DataFrame, fit_end: pd.Timestamp, cols=COLS, halflife_days: float = 3.0,
                 taus=TAUS, max_rows: int = 12000, origin_stride: int = 4, seed: int = 0, exclude=()):
        self.cols, self.halflife_days, self.taus = tuple(cols), halflife_days, tuple(taus)
        self._set_series(market)
        self.fit_end = pd.Timestamp(fit_end)
        self.exclude = tuple((pd.Timestamp(a), pd.Timestamp(b)) for a, b in exclude)
        self.max_rows, self.origin_stride, self.seed = max_rows, origin_stride, seed
        self.coef: dict[str, np.ndarray] = {}  # col -> (n_buckets, n_taus, N_FEATURES)
        self.rho_time: dict[str, float] = {}
        self.rho_cross = 0.0

    def _set_series(self, market: pd.DataFrame):
        idx = pd.DatetimeIndex(market["interval_start"])
        if not (idx[1:] - idx[:-1] == STEP).all():
            raise ValueError("market must be a complete half-hourly grid")
        self.t0 = idx[0]
        self.y = {c: market[c].to_numpy(float) for c in self.cols}

    def with_series(self, market: pd.DataFrame) -> "QuantileForecast":
        """The same fitted model, forecasting from another price series (complete half-hourly grid)."""
        if not self.coef:
            raise RuntimeError("fit() first")
        new = copy.copy(self)
        new._set_series(market)
        return new

    def history(self, col: str, now: pd.Timestamp, n: int) -> np.ndarray:
        """The last `n` prices up to and including `now` (fewer if the series starts later)."""
        n0 = int(self._pos([now])[0])
        return self.y[col][max(n0 - n + 1, 0):n0 + 1]

    # ----------------------------------------------------------------------------- fitting
    def _pos(self, ts) -> np.ndarray:
        return np.asarray((pd.DatetimeIndex(ts) - self.t0) / STEP).round().astype(int)

    def target_ok(self, m: np.ndarray) -> np.ndarray:
        """False for target positions inside an excluded range."""
        m = np.asarray(m)
        ok = np.ones(m.shape, bool)
        for a, b in self.exclude:
            lo, hi = self._pos([a, b])
            ok &= (m < lo) | (m >= hi)
        return ok

    def _training_rows(self, col: str, rng: np.random.Generator, per_bucket: int):
        end = int(self._pos([self.fit_end])[0])  # targets must have position < end
        n_buckets = len(BUCKET_EDGES) - 1
        h_max = BUCKET_EDGES[-1]
        origins = np.arange(MIN_HISTORY, end - 1, self.origin_stride)
        out = []
        for b in range(n_buckets):
            lo, hi = BUCKET_EDGES[b], BUCKET_EDGES[b + 1] if b < n_buckets - 1 else h_max
            o = rng.choice(origins, size=min(len(origins), per_bucket * 2), replace=True)
            hh = rng.integers(lo, hi, size=len(o))
            keep = (o + hh < end) & self.target_ok(o + hh)
            o, hh = o[keep], hh[keep]
            f, scale = features(self.y[col], o, hh, self.halflife_days)
            target = self.y[col][o + hh] / scale
            good = np.isfinite(f).all(axis=1) & np.isfinite(target)
            sel = np.flatnonzero(good)[:per_bucket]
            out.append((f[sel], target[sel]))
        return out

    def fit(self) -> "QuantileForecast":
        rng = np.random.default_rng(self.seed)
        for col in self.cols:
            rows = self._training_rows(col, rng, self.max_rows)
            self.coef[col] = np.stack([np.stack([fit_quantile_regression(x, y, t) for t in self.taus])
                                       for x, y in rows])
        self._estimate_dependence(rng)
        return self

    def _estimate_dependence(self, rng: np.random.Generator, n_origins: int = 300, horizon: int = 48):
        end = int(self._pos([self.fit_end])[0])
        pool = np.arange(MIN_HISTORY, end - horizon - 1)
        pool = pool[self.target_ok(pool + 1) & self.target_ok(pool + horizon)]
        origins = rng.choice(pool, size=min(n_origins, len(pool)), replace=False)
        z = {}
        for col in self.cols:
            zs = []
            for n in origins:
                h = np.arange(1, horizon + 1)
                f, scale = features(self.y[col], np.full(horizon, n), h, self.halflife_days)
                q = self._quantiles_from_features(col, f, scale, h)
                u = self._cdf(q, self.y[col][n + h])
                zs.append(norm.ppf(np.clip(u, 0.005, 0.995)))
            z[col] = np.array(zs)  # (n_origins, horizon)
        for col in self.cols:
            a, b = z[col][:, :-1].ravel(), z[col][:, 1:].ravel()
            self.rho_time[col] = float(np.clip(np.corrcoef(a, b)[0, 1], 0.0, 0.995))
        if len(self.cols) > 1:
            c1, c2 = self.cols[:2]
            self.rho_cross = float(np.clip(np.corrcoef(z[c1].ravel(), z[c2].ravel())[0, 1], -0.95, 0.95))

    # --------------------------------------------------------------------------- prediction
    def _quantiles_from_features(self, col: str, f: np.ndarray, scale: np.ndarray, h: np.ndarray) -> np.ndarray:
        """(N, n_taus) price quantiles, sorted so that they never cross."""
        if not np.isfinite(f).all():
            raise ValueError(f"market history is too short for the quantile forecast of {col}")
        b = bucket_of(h)
        q = np.einsum("nf,ntf->nt", f, self.coef[col][b]) * scale[:, None]
        return np.sort(np.maximum(q, 0.0), axis=1)

    def quantiles(self, col: str, now: pd.Timestamp, steps: pd.DatetimeIndex) -> np.ndarray:
        """(len(steps), n_taus) quantiles of `col` at each step >= now, made at `now`; h = 0 is the price at now."""
        if not self.coef:
            raise RuntimeError("fit() first")
        n0 = int(self._pos([now])[0])
        h = self._pos(steps) - n0
        if (h < 0).any():
            raise ValueError("forecast steps must not be before now")
        out = np.repeat(self.y[col][n0][None, None], len(h), axis=0).repeat(len(self.taus), axis=1)
        pos = h > 0
        if pos.any():
            f, scale = features(self.y[col], np.full(pos.sum(), n0), h[pos], self.halflife_days)
            out[pos] = self._quantiles_from_features(col, f, scale, h[pos])
        return out

    def predict(self, col: str, now: pd.Timestamp, steps: pd.DatetimeIndex) -> np.ndarray:
        """Median forecast (the point forecast used by the 'qr_median' MPC)."""
        return self.quantiles(col, now, steps)[:, len(self.taus) // 2]

    def predict_mean(self, col: str, now: pd.Timestamp, steps: pd.DatetimeIndex, n_u: int = 99) -> np.ndarray:
        """Mean of the predictive distribution (average of the quantile function over a uniform grid)."""
        q = self.quantiles(col, now, steps)
        u = (np.arange(n_u) + 0.5) / n_u
        return np.mean([self._ppf(q, np.full(len(q), x)) for x in u], axis=0)

    def _ppf(self, q: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Quantile function by linear interpolation between taus, flat outside them. u: (N,) or (K, N)."""
        taus = np.asarray(self.taus)
        u = np.clip(u, taus[0], taus[-1])
        j = np.clip(np.searchsorted(taus, u, side="right") - 1, 0, len(taus) - 2)
        w = (u - taus[j]) / (taus[j + 1] - taus[j])
        cols = np.arange(q.shape[0])
        return q[cols, j] * (1 - w) + q[cols, j + 1] * w

    def _cdf(self, q: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Probability integral transform of y under the piecewise-linear quantile function q (N, n_taus)."""
        taus, tie = np.asarray(self.taus), 1e-9 * np.arange(len(self.taus))  # tie keeps xp increasing
        return np.array([np.interp(v, qi + tie, taus) for qi, v in zip(q, y, strict=True)])

    def sample(self, now: pd.Timestamp, steps: pd.DatetimeIndex, n_scenarios: int, rng: np.random.Generator,
               antithetic: bool = True) -> dict[str, np.ndarray]:
        """{col: (n_scenarios, len(steps))} price scenarios; the step at h = 0 is the known price in every one.

        Antithetic: the second half of the scenarios uses -z, which halves the sampling noise of the mean."""
        n0 = int(self._pos([now])[0])
        h = self._pos(steps) - n0
        n_draw = -(-n_scenarios // 2) if antithetic else n_scenarios
        z = {}
        e_first = rng.standard_normal((n_draw, len(steps)))
        for i, c in enumerate(self.cols):
            e = e_first if i == 0 else (self.rho_cross * e_first
                                        + np.sqrt(1 - self.rho_cross**2) * rng.standard_normal(e_first.shape))
            z[c] = self._ar1(e, self.rho_time[c])
        out = {}
        for c in self.cols:
            zz = np.concatenate([z[c], -z[c]])[:n_scenarios] if antithetic else z[c]
            q = self.quantiles(c, now, steps)
            u = norm.cdf(zz)
            prices = np.stack([self._ppf(q, uk) for uk in u])
            prices[:, h == 0] = self.y[c][n0]
            out[c] = prices
        return out

    @staticmethod
    def _ar1(e: np.ndarray, rho: float) -> np.ndarray:
        """Stationary unit-variance AR(1) along axis 1 driven by the standard normal noise e."""
        z = np.empty_like(e)
        z[:, 0] = e[:, 0]
        s = np.sqrt(1 - rho**2)
        for t in range(1, e.shape[1]):
            z[:, t] = rho * z[:, t - 1] + s * e[:, t]
        return z


class QuantilePoint:
    """Point forecast from a QuantileForecast (median or mean), with the interface RollingMPC expects."""

    def __init__(self, qf: QuantileForecast, statistic: str = "median"):
        if statistic not in ("median", "mean"):
            raise ValueError(f"unknown statistic {statistic!r}")
        self.qf, self.statistic, self.method = qf, statistic, f"qr_{statistic}"

    def predict(self, col: str, now: pd.Timestamp, steps: pd.DatetimeIndex) -> np.ndarray:
        return self.qf.predict(col, now, steps) if self.statistic == "median" else self.qf.predict_mean(col, now, steps)
