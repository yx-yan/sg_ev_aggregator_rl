"""Exogenous-feature quantile regression, logistic USEP spike classifier, and spike-aware MPC forecasts.

Audited real-time information set at decision time `now` (position n on the half-hourly grid; see
reports/10_spike_forecast for the column-by-column audit of market_halfhourly.parquet):

    allowed at s <= now   DPR real-time feeds published ~5 min before each trading period on NEMS:
                          usep_price, reserve_price_CONRESA, demand_mw (net of embedded solar),
                          solar_mw, tcl_mw (scheduled DR load curtailment)
    allowed for all s     deterministic calendar attributes derived from interval_start (weekend flag)
    excluded everywhere   EMA weekly ex-post columns (nem_demand_forecast_mw, nem_demand_actual_mw,
                          system_demand_actual_mw), D+10 business-day metered generation (gen_*_mwh)
                          and wholesale settlement build-up (wep_price, afp_price, heur_price), and
                          partially missing regulation_ref_price

Models (fitted strictly on origin/target pairs with n + h < fit_end):

    ExogenousQuantileForecast  extends QuantileForecast with 12 scale-free exogenous and regime features
    SpikeClassifier            per-horizon-bucket L2 logistic regression for P(USEP_{n+h} >= 2 * med7_n)
    SpikeUpliftForecast        point forecast: q50 + alpha * p_spike * max(y_spike - q50, 0) for RollingMPC
    SpikeScenarioForecast      copula scenarios whose upper p_spike tail draws from the spike regime
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

from .prices import DAY, STEP
from .quantile import (
    BUCKET_EDGES,
    COLS,
    MIN_HISTORY,
    TAUS,
    WEEK,
    QuantileForecast,
    bucket_of,
    features,
)

EXOG_COLS = ("demand_mw", "solar_mw", "tcl_mw")
N_EXOG_EXTRA = 12
N_EXOG_FEATURES = 7 + N_EXOG_EXTRA
SPIKE_FACTOR = 2.0
SOLAR_FLOOR_MW = 50.0
PRICE_FLOOR = 1.0


class CausalExogenousTable:
    """Precomputed strictly causal (trailing <= n) statistics and feature builder on a half-hourly grid."""

    def __init__(self, market: pd.DataFrame, cols=COLS, halflife_days: float = 3.0):
        missing = [c for c in (*cols, *EXOG_COLS) if c not in market.columns]
        if missing:
            raise ValueError(f"market is missing required columns: {missing}")
        idx = pd.DatetimeIndex(market["interval_start"])
        if not (idx[1:] - idx[:-1] == STEP).all():
            raise ValueError("market must be a complete half-hourly grid")
        self.t0 = idx[0]
        self.halflife_days = halflife_days
        self.y = {c: market[c].to_numpy(float).copy() for c in cols}
        self.usep = market["usep_price"].to_numpy(float).copy()
        self.conres = market["reserve_price_CONRESA"].to_numpy(float).copy()
        self.dem = market["demand_mw"].to_numpy(float).copy()
        self.sol = market["solar_mw"].to_numpy(float).copy()
        self.tcl = market["tcl_mw"].to_numpy(float).copy()
        self.wknd = (idx.day_of_week >= 5).astype(float)

        # Every rolling window is right-closed of length WEEK (336): row n reads indices [n-335 .. n] only.
        s_u = pd.Series(self.usep)
        self.med7_u = np.maximum(s_u.rolling(WEEK, min_periods=WEEK).median().to_numpy(), PRICE_FLOOR)
        self.q90_7_u = s_u.rolling(WEEK, min_periods=WEEK).quantile(0.90).to_numpy()

        s_dem = pd.Series(self.dem)
        self.mean7_dem = s_dem.rolling(WEEK, min_periods=WEEK).mean().to_numpy()
        std_dem = s_dem.rolling(WEEK, min_periods=WEEK).std(ddof=0).to_numpy()
        self.std7_dem = np.where(std_dem > 1e-6, std_dem, 1.0)
        self.max7_dem = np.maximum(s_dem.rolling(WEEK, min_periods=WEEK).max().to_numpy(), 1.0)

        self.max7_sol = np.maximum(pd.Series(self.sol).rolling(WEEK, min_periods=WEEK).max().to_numpy(), SOLAR_FLOOR_MW)
        self.mean7_conres = np.maximum(
            pd.Series(self.conres).rolling(WEEK, min_periods=WEEK).mean().to_numpy(), PRICE_FLOOR
        )

    def pos(self, ts) -> np.ndarray:
        return np.asarray((pd.DatetimeIndex(ts) - self.t0) / STEP).round().astype(int)

    def _daytype_prof14(self, arr: np.ndarray, n: np.ndarray, h: np.ndarray) -> np.ndarray:
        """Mean of `arr` at target slot m = n + h over the 14 latest days <= n matching m's weekend flag."""
        k = -(-h // DAY)
        m = n + h
        pos = m[None, :] - (k[None, :] + np.arange(14)[:, None]) * DAY  # all <= n, and >= 1 when n >= 672
        vals = arr[pos]
        same = self.wknd[pos] == self.wknd[m][None, :]
        cnt = same.sum(axis=0)
        dt_mean = (vals * same).sum(axis=0) / np.maximum(cnt, 1)
        return np.where(cnt > 0, dt_mean, vals[:7].mean(axis=0))

    def build(self, col: str, n: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Feature matrix (N, N_EXOG_FEATURES) and scale L (N,) for origins n and horizons h >= 1.

        Reads market series strictly at positions <= n (and deterministic calendar at m = n + h).
        Rows with n < MIN_HISTORY (672, i.e. 14 days) are NaN.
        """
        n, h = np.asarray(n, int), np.asarray(h, int)
        arr = self.y[col] if col in self.y else self.usep
        pf, scale = features(arr, n, h, self.halflife_days)
        extra = np.full((len(n), N_EXOG_EXTRA), np.nan)
        valid = (n >= MIN_HISTORY) & (h >= 1) & (n + h < len(self.usep))
        if not valid.any():
            return np.hstack([pf, extra]), scale

        nv, hv = n[valid], h[valid]
        kv = -(-hv // DAY)
        mv = nv + hv
        days7 = (kv[None, :] + np.arange(7)[:, None]) * DAY
        pos_m7 = mv[None, :] - days7          # <= nv
        pos_m2_7 = (mv - 2)[None, :] - days7  # <= nv - 2
        idx6 = nv[None, :] - np.arange(6)[:, None]    # [nv-5 .. nv] <= nv
        idx48 = nv[None, :] - np.arange(DAY)[:, None]  # [nv-47 .. nv] <= nv

        dem_prof7_m = self.dem[pos_m7].mean(axis=0)
        dem_prof7_m2 = self.dem[pos_m2_7].mean(axis=0)
        dem_dt_m = self._daytype_prof14(self.dem, nv, hv)
        dem_prof_idx6 = np.mean([self.dem[idx6 - j * DAY] for j in range(1, 8)], axis=0)
        dem_surp_3h = (self.dem[idx6].mean(axis=0) - dem_prof_idx6.mean(axis=0)) / self.std7_dem[nv]
        decay12 = np.exp(-hv / 12.0)
        dem_proj_m = dem_dt_m + dem_surp_3h * self.std7_dem[nv] * decay12

        dem_slot_z = (dem_dt_m - self.mean7_dem[nv]) / self.std7_dem[nv]
        dem_hinge = np.maximum(0.0, (dem_proj_m - 0.90 * self.max7_dem[nv]) / self.std7_dem[nv])
        dem_ramp = (dem_prof7_m - dem_prof7_m2) / self.std7_dem[nv]
        dem_surp_decay = dem_surp_3h * decay12

        y_dt_m = self._daytype_prof14(arr, nv, hv) / scale[valid]
        wknd_diff = self.wknd[mv] - self.wknd[mv - kv * DAY]

        sol_prof_idx6 = np.mean([self.sol[idx6 - j * DAY] for j in range(1, 8)], axis=0)
        sol_def_decay = ((sol_prof_idx6.mean(axis=0) - self.sol[idx6].mean(axis=0)) / self.max7_sol[nv]) * np.exp(
            -hv / 8.0
        )
        conres_short = np.log1p(np.maximum(self.conres[nv], 0.0) / self.mean7_conres[nv]) * decay12
        tcl_24h = (self.tcl[idx48] > 0).mean(axis=0)

        tail_vol = np.log1p(np.maximum(0.0, self.q90_7_u[nv] / self.med7_u[nv] - 1.0))
        peak_pos = np.maximum(0.0, dem_slot_z)
        u_recent_elev = np.log1p(np.maximum(0.0, self.usep[idx6].mean(axis=0) / self.med7_u[nv] - 0.8))

        extra[valid] = np.column_stack([
            y_dt_m,
            wknd_diff,
            dem_slot_z,
            dem_hinge,
            dem_ramp,
            dem_surp_decay,
            sol_def_decay,
            conres_short,
            tcl_24h,
            tail_vol,
            peak_pos * u_recent_elev,
            peak_pos * tail_vol,
        ])
        return np.hstack([pf, extra]), scale


def fit_logistic_regression(
    x: np.ndarray, y: np.ndarray, l2: float = 20.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """L2-regularised logistic regression on a design matrix whose column 0 is the intercept.

    Returns (weights, col_mean, col_std) in standardised coordinates so features of different units share l2.
    """
    n, p = x.shape
    mu = np.zeros(p)
    sd = np.ones(p)
    if p > 1:
        mu[1:] = x[:, 1:].mean(axis=0)
        raw_sd = x[:, 1:].std(axis=0)
        sd[1:] = np.where(raw_sd > 1e-8, raw_sd, 1.0)
    xs = (x - mu) / sd
    if y.min() == y.max():
        bias = 12.0 if y[0] > 0.5 else -12.0
        w = np.zeros(p)
        w[0] = bias
        return w, mu, sd

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = xs @ w
        prob = expit(z)
        reg_pen = 0.5 * l2 * float(np.dot(w[1:], w[1:])) / n
        loss = float(np.mean(np.logaddexp(0.0, z) - y * z)) + reg_pen
        grad = (xs.T @ (prob - y)) / n
        grad[1:] += (l2 / n) * w[1:]
        return loss, grad

    res = minimize(loss_and_grad, np.zeros(p), jac=True, method="L-BFGS-B")
    return res.x, mu, sd


class ExogenousQuantileForecast(QuantileForecast):
    """Linear quantile regression with pre-`now` net-demand, solar, reserve, DR and regime-volatility features."""

    method = "exqr_median"

    def __init__(self, market: pd.DataFrame, fit_end: pd.Timestamp, cols=COLS, halflife_days: float = 3.0,
                 taus=TAUS, max_rows: int = 12000, origin_stride: int = 4, seed: int = 0,
                 table: CausalExogenousTable | None = None):
        super().__init__(market, fit_end, cols=cols, halflife_days=halflife_days, taus=taus,
                         max_rows=max_rows, origin_stride=origin_stride, seed=seed)
        self.table = table or CausalExogenousTable(market, cols=cols, halflife_days=halflife_days)

    def _features(self, col: str, n: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.table.build(col, n, h)

    def _training_rows(self, col: str, rng: np.random.Generator, per_bucket: int):
        end = int(self._pos([self.fit_end])[0])
        n_buckets = len(BUCKET_EDGES) - 1
        h_max = BUCKET_EDGES[-1]
        origins = np.arange(MIN_HISTORY, end - 1, self.origin_stride)
        out = []
        for b in range(n_buckets):
            lo, hi = BUCKET_EDGES[b], BUCKET_EDGES[b + 1] if b < n_buckets - 1 else h_max
            o = rng.choice(origins, size=min(len(origins), per_bucket * 2), replace=True)
            hh = rng.integers(lo, hi, size=len(o))
            keep = o + hh < end
            o, hh = o[keep], hh[keep]
            f, scale = self._features(col, o, hh)
            target = self.y[col][o + hh] / scale
            good = np.isfinite(f).all(axis=1) & np.isfinite(target)
            sel = np.flatnonzero(good)[:per_bucket]
            out.append((f[sel], target[sel]))
        return out

    def _estimate_dependence(self, rng: np.random.Generator, n_origins: int = 300, horizon: int = 48):
        end = int(self._pos([self.fit_end])[0])
        pool = np.arange(MIN_HISTORY, end - horizon - 1)
        origins = rng.choice(pool, size=min(n_origins, len(pool)), replace=False)
        z = {}
        for col in self.cols:
            zs = []
            for n in origins:
                h = np.arange(1, horizon + 1)
                f, scale = self._features(col, np.full(horizon, n), h)
                q = self._quantiles_from_features(col, f, scale, h)
                u = self._cdf(q, self.y[col][n + h])
                zs.append(norm.ppf(np.clip(u, 0.005, 0.995)))
            z[col] = np.array(zs)
        for col in self.cols:
            a, b = z[col][:, :-1].ravel(), z[col][:, 1:].ravel()
            self.rho_time[col] = float(np.clip(np.corrcoef(a, b)[0, 1], 0.0, 0.995))
        if len(self.cols) > 1:
            c1, c2 = self.cols[:2]
            self.rho_cross = float(np.clip(np.corrcoef(z[c1].ravel(), z[c2].ravel())[0, 1], -0.95, 0.95))

    def quantiles(self, col: str, now: pd.Timestamp, steps: pd.DatetimeIndex) -> np.ndarray:
        if not self.coef:
            raise RuntimeError("fit() first")
        n0 = int(self._pos([now])[0])
        h = self._pos(steps) - n0
        if (h < 0).any():
            raise ValueError("forecast steps must not be before now")
        out = np.repeat(self.y[col][n0][None, None], len(h), axis=0).repeat(len(self.taus), axis=1)
        pos = h > 0
        if pos.any():
            f, scale = self._features(col, np.full(pos.sum(), n0), h[pos])
            out[pos] = self._quantiles_from_features(col, f, scale, h[pos])
        return out


class SpikeClassifier:
    """Per-horizon-bucket L2 logistic classifier for USEP_{n+h} >= spike_factor * trailing_7d_median(n)."""

    def __init__(self, market: pd.DataFrame, fit_end: pd.Timestamp, exogenous: bool = True,
                 spike_factor: float = SPIKE_FACTOR, halflife_days: float = 3.0, l2: float = 20.0,
                 max_rows: int = 16000, origin_stride: int = 4, seed: int = 0,
                 table: CausalExogenousTable | None = None):
        idx = pd.DatetimeIndex(market["interval_start"])
        if not (idx[1:] - idx[:-1] == STEP).all():
            raise ValueError("market must be a complete half-hourly grid")
        self.t0 = idx[0]
        self.fit_end = pd.Timestamp(fit_end)
        self.exogenous = exogenous
        self.spike_factor, self.halflife_days, self.l2 = spike_factor, halflife_days, l2
        self.max_rows, self.origin_stride, self.seed = max_rows, origin_stride, seed
        self.usep = market["usep_price"].to_numpy(float).copy()
        if exogenous:
            self.table = table or CausalExogenousTable(market, halflife_days=halflife_days)
            self.med7 = self.table.med7_u
        else:
            self.table = None
            med = pd.Series(self.usep).rolling(WEEK, min_periods=WEEK).median().to_numpy()
            self.med7 = np.maximum(med, PRICE_FLOOR)
        self.weights: np.ndarray | None = None  # (n_buckets, n_features)
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.spike_ratio: np.ndarray | None = None      # E[USEP / med7 | spike] per bucket
        self.spike_p90_ratio: np.ndarray | None = None  # Q90[USEP / med7 | spike] per bucket

    def _pos(self, ts) -> np.ndarray:
        return np.asarray((pd.DatetimeIndex(ts) - self.t0) / STEP).round().astype(int)

    def _features(self, n: np.ndarray, h: np.ndarray) -> np.ndarray:
        if self.exogenous:
            return self.table.build("usep_price", n, h)[0]
        return features(self.usep, n, h, self.halflife_days)[0]

    def fit(self) -> "SpikeClassifier":
        rng = np.random.default_rng(self.seed)
        end = int(self._pos([self.fit_end])[0])
        n_buckets = len(BUCKET_EDGES) - 1
        h_max = BUCKET_EDGES[-1]
        origins = np.arange(MIN_HISTORY, end - 1, self.origin_stride)
        ws, mus, sds, r_mean, r_p90 = [], [], [], [], []
        for b in range(n_buckets):
            lo, hi = BUCKET_EDGES[b], BUCKET_EDGES[b + 1] if b < n_buckets - 1 else h_max
            o = rng.choice(origins, size=min(len(origins), self.max_rows * 2), replace=True)
            hh = rng.integers(lo, hi, size=len(o))
            keep = o + hh < end
            o, hh = o[keep], hh[keep]
            x = self._features(o, hh)
            med = self.med7[o]
            ym = self.usep[o + hh]
            good = np.isfinite(x).all(axis=1) & np.isfinite(med) & np.isfinite(ym)
            sel = np.flatnonzero(good)[:self.max_rows]
            xb, medb, ymb = x[sel], med[sel], ym[sel]
            yb = (ymb >= self.spike_factor * medb).astype(float)
            w, mu, sd = fit_logistic_regression(xb, yb, l2=self.l2)
            ws.append(w)
            mus.append(mu)
            sds.append(sd)
            sp = yb > 0.5
            ratios = ymb[sp] / medb[sp]
            r_mean.append(float(ratios.mean()) if sp.any() else self.spike_factor * 1.5)
            r_p90.append(float(np.quantile(ratios, 0.90)) if sp.any() else self.spike_factor * 2.5)
        self.weights = np.stack(ws)
        self.mean = np.stack(mus)
        self.std = np.stack(sds)
        self.spike_ratio = np.array(r_mean)
        self.spike_p90_ratio = np.array(r_p90)
        return self

    def threshold(self, now: pd.Timestamp) -> float:
        """Spike threshold 2 * trailing_7d_median(now), reading USEP at positions <= now only."""
        n0 = int(self._pos([now])[0])
        if n0 < WEEK - 1 or not np.isfinite(self.med7[n0]):
            raise ValueError("market history is too short for the 7-day spike threshold")
        return float(self.spike_factor * self.med7[n0])

    def _proba_from_features(self, f: np.ndarray, h: np.ndarray) -> np.ndarray:
        if not np.isfinite(f).all():
            raise ValueError("market history is too short for the spike classifier")
        b = bucket_of(h)
        xs = (f - self.mean[b]) / self.std[b]
        return expit(np.einsum("nf,nf->n", xs, self.weights[b]))

    def predict_proba(self, now: pd.Timestamp, steps: pd.DatetimeIndex) -> np.ndarray:
        """Probability in [0, 1] that USEP(step) >= 2 * med7(now); h = 0 is the known 0/1 indicator at now."""
        if self.weights is None:
            raise RuntimeError("fit() first")
        n0 = int(self._pos([now])[0])
        h = self._pos(steps) - n0
        if (h < 0).any():
            raise ValueError("forecast steps must not be before now")
        thr = self.threshold(now)
        out = np.full(len(h), float(self.usep[n0] >= thr))
        pos = h > 0
        if pos.any():
            f = self._features(np.full(pos.sum(), n0), h[pos])
            out[pos] = self._proba_from_features(f, h[pos])
        return out


class ExogenousPoint:
    """Point forecast adapter (median or mean) for ExogenousQuantileForecast."""

    def __init__(self, qf: ExogenousQuantileForecast, statistic: str = "median"):
        if statistic not in ("median", "mean"):
            raise ValueError(f"unknown statistic {statistic!r}")
        self.qf, self.statistic, self.method = qf, statistic, f"exqr_{statistic}"

    def predict(self, col: str, now: pd.Timestamp, steps: pd.DatetimeIndex) -> np.ndarray:
        return self.qf.predict(col, now, steps) if self.statistic == "median" else self.qf.predict_mean(col, now, steps)


class SpikeUpliftForecast:
    """Expected-value spike uplift on top of ExogenousQuantileForecast median for RollingMPC.

    For USEP at horizon h >= 1:
        y_hat(h) = q50(h) + alpha * p_spike(h) * max(max(q98(h), spike_ratio[b] * med7(now)) - q50(h), 0)
    When alpha = 1.0 this approximates the law of total expectation between normal and spike regimes.
    """

    def __init__(self, qf: ExogenousQuantileForecast, clf: SpikeClassifier, alpha: float = 1.0):
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        self.qf, self.clf, self.alpha = qf, clf, float(alpha)
        label = f"{alpha:g}".replace(".", "p")
        self.method = f"spike_uplift_{label}"

    def predict(self, col: str, now: pd.Timestamp, steps: pd.DatetimeIndex) -> np.ndarray:
        if col != "usep_price":
            return self.qf.predict(col, now, steps)
        if not self.qf.coef or self.clf.weights is None:
            raise RuntimeError("fit() both quantile forecast and spike classifier first")
        n0 = int(self.qf._pos([now])[0])
        h = self.qf._pos(steps) - n0
        if (h < 0).any():
            raise ValueError("forecast steps must not be before now")
        out = np.full(len(h), self.qf.y[col][n0], dtype=float)
        pos = h > 0
        if pos.any():
            # Compute the exogenous feature matrix once and share it across quantiles and spike probability.
            f, scale = self.qf._features(col, np.full(pos.sum(), n0), h[pos])
            q = self.qf._quantiles_from_features(col, f, scale, h[pos])
            p = (
                self.clf._proba_from_features(f, h[pos])
                if self.clf.exogenous
                else self.clf.predict_proba(now, steps)[pos]
            )
            b = bucket_of(h[pos])
            med7 = self.clf.threshold(now) / self.clf.spike_factor
            q_med, q_hi = q[:, len(self.qf.taus) // 2], q[:, -1]
            y_spike = np.maximum(q_hi, self.clf.spike_ratio[b] * med7)
            out[pos] = q_med + self.alpha * p * np.maximum(y_spike - q_med, 0.0)
        return out


class SpikeScenarioForecast:
    """Scenario generator coupling ExogenousQuantileForecast with SpikeClassifier for ScenarioMPC.

    In each scenario and step h >= 1, an AR(1)-correlated uniform u_{k,h} in (0, 1) enters the spike regime
    whenever u_{k,h} > 1 - p_spike(h) (marginal probability p_spike(h), temporally clustered via rho_time),
    mapping linearly across [max(2*med7, q90), max(q98, spike_p90_ratio * med7)].
    """

    method = "spike_scen"

    def __init__(self, qf: ExogenousQuantileForecast, clf: SpikeClassifier):
        self.qf, self.clf = qf, clf

    def predict(self, col: str, now: pd.Timestamp, steps: pd.DatetimeIndex) -> np.ndarray:
        return self.qf.predict(col, now, steps)

    def sample(self, now: pd.Timestamp, steps: pd.DatetimeIndex, n_scenarios: int, rng: np.random.Generator,
               antithetic: bool = True) -> dict[str, np.ndarray]:
        if not self.qf.coef or self.clf.weights is None:
            raise RuntimeError("fit() both quantile forecast and spike classifier first")
        n0 = int(self.qf._pos([now])[0])
        h = self.qf._pos(steps) - n0
        if (h < 0).any():
            raise ValueError("forecast steps must not be before now")
        n_draw = -(-n_scenarios // 2) if antithetic else n_scenarios
        z = {}
        e_first = rng.standard_normal((n_draw, len(steps)))
        for i, c in enumerate(self.qf.cols):
            e = e_first if i == 0 else (
                self.qf.rho_cross * e_first + np.sqrt(1 - self.qf.rho_cross**2) * rng.standard_normal(e_first.shape)
            )
            z[c] = self.qf._ar1(e, self.qf.rho_time[c])

        pos = h > 0
        out = {}
        for c in self.qf.cols:
            zz = np.concatenate([z[c], -z[c]])[:n_scenarios] if antithetic else z[c]
            u = norm.cdf(zz)
            if c == "usep_price" and pos.any():
                f, scale = self.qf._features(c, np.full(pos.sum(), n0), h[pos])
                q_pos = self.qf._quantiles_from_features(c, f, scale, h[pos])
                q = np.repeat(self.qf.y[c][n0][None, None], len(h), axis=0).repeat(len(self.qf.taus), axis=1)
                q[pos] = q_pos
                prices = np.stack([self.qf._ppf(q, uk) for uk in u])
                p = (
                self.clf._proba_from_features(f, h[pos])
                if self.clf.exogenous
                else self.clf.predict_proba(now, steps)[pos]
            )
                b = bucket_of(h[pos])
                thr = self.clf.threshold(now)
                med7 = thr / self.clf.spike_factor
                lo_sp = np.maximum(thr, q_pos[:, -2])[None, :]
                hi_sp = np.maximum(q_pos[:, -1], self.clf.spike_p90_ratio[b] * med7)[None, :]
                pp = np.clip(p, 1e-6, 0.99)[None, :]
                in_sp = u[:, pos] > (1.0 - pp)
                v = np.clip((u[:, pos] - (1.0 - pp)) / pp, 0.0, 1.0)
                sp_prices = lo_sp + v * np.maximum(hi_sp - lo_sp, 0.0)
                prices[:, pos] = np.where(in_sp, sp_prices, prices[:, pos])
            else:
                q = self.qf.quantiles(c, now, steps)
                prices = np.stack([self.qf._ppf(q, uk) for uk in u])
            prices[:, h == 0] = self.qf.y[c][n0]
            out[c] = prices
        return out
