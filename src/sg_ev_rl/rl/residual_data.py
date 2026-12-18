"""Training episodes for the MPC + RL residual (design note section 2.4): 2025 only, with price augmentation.

A training task is fixed by a small spec (start date, augmentation kind, seed), so a pool of thousands of tasks is
a table of specs plus the cached pure-MPC cost per step, not thousands of episodes; `build_task` rebuilds the
episode and its forecast deterministically.

For each task a window of the market table, [start - HISTORY_DAYS, start + n_days), is taken and augmented as a
whole (history included), then the trailing price features are recomputed on it (the same functions as
rl/common.load_context), the sessions are drawn on it (scenarios/episodes.build_episode) and the forecast reads the
same augmented series (QuantileForecast.with_series). So the MPC plans with, and is settled on, one consistent
market. HISTORY_DAYS covers the 14 days the quantile features need, the 8 days of the trailing features and the 28
days of the regime detector's level ratio, so on an unaugmented window every price and feature at the episode's
steps equals the full-table one; the detector's cusum starts at the window start (16 days before the first step it
is needed at) and may differ slightly from a cusum run over the whole year.

Augmentation kinds (ranges from 2025 only; no validation or test data):

    none    the 2025 prices
    level   USEP x k_u, contingency reserve price x k_c, each log-uniform in PRICE_SCALE (the ranges of
            configs/rl/ppo_il_v3.yaml: the 5-95% spread of 2025 weekly means over the year mean, widened a little)
    spike   2025 USEP spike events (forecast/spike_scenarios.SpikePool fitted on 2025) overlaid on the USEP at
            rate_scale x their historical onset rate per slot, rate_scale log-uniform in SPIKE_RATE; an event at step
            t lifts the price to max(price, ratio x trailing 7-day median at t), capped at the market ceiling.
            The reserve price is unchanged.
"""
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from sg_ev_rl.forecast.regime import RegimeDetector, one_step_forecast
from sg_ev_rl.forecast.spike_scenarios import PRICE_CAP, SpikePool, trailing_median
from sg_ev_rl.market.features import add_regime_features, add_relative_price_features
from sg_ev_rl.market.splits import SPLITS
from sg_ev_rl.scenarios.episodes import build_episode

from .residual_env import ResidualTask

HISTORY_DAYS = 30
N_PORTS, N_DAYS = 300, 7
PRICES = ("usep_price", "reserve_price_CONRESA")
RAW_COLS = ("interval_start", "usep_price", "reserve_price_CONRESA", "regulation_price", "demand_gross_mw")
KINDS = ("none", "level", "spike")
PRICE_SCALE = {"usep_price": (0.7, 1.6), "reserve_price_CONRESA": (0.4, 2.5)}
SPIKE_RATE = (1.0, 3.0)
TRAIN_FIRST = SPLITS["train"][0] + timedelta(days=HISTORY_DAYS)
TRAIN_LAST_DAY = SPLITS["train"][1]


@dataclass(frozen=True)
class TaskSpec:
    start: date
    kind: str
    seed: int


def featurize(market: pd.DataFrame) -> pd.DataFrame:
    """The trailing price features of rl/common.load_context."""
    out = add_relative_price_features(market.reset_index(drop=True))
    for col in PRICES:
        out = add_regime_features(out, col)
    return out


def window(market: pd.DataFrame, start: date, n_days: int, history_days: int = HISTORY_DAYS) -> pd.DataFrame:
    t0 = pd.Timestamp(start).tz_localize("Asia/Singapore")
    lo, hi = t0 - pd.Timedelta(days=history_days), t0 + pd.Timedelta(days=n_days)
    ts = market["interval_start"]
    w = market.loc[(ts >= lo) & (ts < hi), list(RAW_COLS)].reset_index(drop=True)
    if len(w) != (history_days + n_days) * 48:
        raise ValueError(f"market does not cover {lo} .. {hi}")
    return w


def slots_of(ts: pd.Series) -> np.ndarray:
    ts = pd.DatetimeIndex(ts)
    return np.asarray(ts.hour * 2 + ts.minute // 30)


def overlay_spikes(usep: np.ndarray, slots: np.ndarray, pool: SpikePool, rate_scale: float,
                   rng: np.random.Generator) -> np.ndarray:
    """Copy of a realised USEP series with extra spike events (only raises prices; capped at PRICE_CAP)."""
    y = np.asarray(usep, float)
    med = trailing_median(y)
    out = y.copy()
    p_on = np.clip(rate_scale * pool.onset_rate[slots], 0.0, 1.0)
    onsets = np.flatnonzero((rng.random(len(y)) < p_on) & np.isfinite(med))
    for t in onsets:
        r = pool.ratios[int(rng.integers(len(pool.ratios)))][: len(y) - t]
        out[t:t + len(r)] = np.maximum(out[t:t + len(r)], np.minimum(r * med[t], PRICE_CAP))
    return out


def augment(win: pd.DataFrame, kind: str, rng: np.random.Generator,
            pool: SpikePool | None) -> tuple[pd.DataFrame, dict]:
    w = win.copy()
    if kind == "none":
        return w, {}
    if kind == "level":
        k = {c: float(np.exp(rng.uniform(*np.log(PRICE_SCALE[c])))) for c in PRICES}
        for c in PRICES:
            w[c] = w[c] * k[c]
        return w, {"k_usep": k["usep_price"], "k_conres": k["reserve_price_CONRESA"]}
    if kind == "spike":
        if pool is None:
            raise ValueError("spike augmentation needs a spike pool")
        rate = float(np.exp(rng.uniform(*np.log(SPIKE_RATE))))
        w["usep_price"] = overlay_spikes(w["usep_price"].to_numpy(float), slots_of(w["interval_start"]), pool, rate,
                                         rng)
        return w, {"spike_rate": rate}
    raise ValueError(f"unknown augmentation {kind!r}")


def sample_specs(n: int, seed: int, first: date = TRAIN_FIRST, last_day: date = TRAIN_LAST_DAY,
                 n_days: int = N_DAYS) -> list[TaskSpec]:
    """n specs with random starts in [first, last_day - n_days + 1] and kinds in equal shares (cycled)."""
    rng = np.random.default_rng(seed)
    n_starts = (last_day - first).days - n_days + 2
    starts = rng.integers(n_starts, size=n)
    seeds = rng.integers(2**63, size=n)
    return [TaskSpec(first + timedelta(days=int(s)), KINDS[i % len(KINDS)], int(sd))
            for i, (s, sd) in enumerate(zip(starts, seeds, strict=True))]


def spike_pool_2025(market: pd.DataFrame) -> SpikePool:
    """USEP spike events with targets before the validation split (2025 only)."""
    end = int((market["interval_start"] < pd.Timestamp(SPLITS["validation"][0]).tz_localize("Asia/Singapore")).sum())
    return SpikePool.fit(market["usep_price"].to_numpy(float), end, slots_of(market["interval_start"]))


def build_task(ctx, forecast, pool: SpikePool | None, spec: TaskSpec, n_ports: int = N_PORTS,
               n_days: int = N_DAYS, mpc_cost: np.ndarray | None = None,
               detector: RegimeDetector | None = None) -> ResidualTask:
    """`ctx`: rl/common.Context (market, session profile, ports); `forecast`: a fitted (cross-fit) quantile model;
    with a `detector`, its output on the (augmented) window is attached for the episode's steps."""
    if spec.start + timedelta(days=n_days - 1) >= SPLITS["validation"][0]:
        raise ValueError("training tasks must end before the validation split")
    rng = np.random.default_rng(spec.seed)
    win, params = augment(window(ctx.market, spec.start, n_days), spec.kind, rng, pool)
    win = featurize(win)
    ep = build_episode(ctx.profile, win, spec.start, n_days, n_ports, ctx.ports, seed=int(rng.integers(2**63)),
                       scenario=f"residual-{spec.kind}")
    fc = forecast.with_series(win)
    regime = None
    if detector is not None:
        regime = regime_rows(detector, win, fc, n_days * 48)
    return ResidualTask(ep, fc, mpc_cost, {"start": spec.start, "kind": spec.kind, "seed": spec.seed, **params},
                        regime)


def regime_rows(detector: RegimeDetector, win: pd.DataFrame, forecast, n_steps: int) -> pd.DataFrame:
    """The detector on a window's USEP, with `forecast` reading that window, last `n_steps` rows (the episode)."""
    y = win["usep_price"].to_numpy(float)
    ev = detector.evaluate(y, one_step_forecast(forecast.with_series(win)))
    return ev.iloc[-n_steps:].reset_index(drop=True)
