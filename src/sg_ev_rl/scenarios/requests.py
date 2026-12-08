"""Grid service requests and driver behaviour drawn once per episode, so every controller faces the same ones.

SCENARIO STUDY. Singapore does not let EV aggregations provide regulation or V2G today, demand response (DR)
event data are not public, and no AGC signal is published (reports/2_env_services/2026-11-11_sg_service_eligibility.md).
Every request process below is therefore an assumption, listed in RequestConfig:

    IL calls        each step, with probability il_call_prob, the scheduled IL offer is activated
    regulation      deployment s_t in [-1, 1] as a share of the regulation offer (positive = consume more),
                    an AR(1) process with mean 0 (energy-neutral on average)
    DR events       on a share of days, one event of dr_steps half-hours starting at the day's highest gross
                    demand slot; announced day-ahead, so the whole day's events are known from 00:00
    early departure a share of sessions leave earlier than declared; controllers plan with the declared
                    departure (Episode.avail_declared) and find out when the EV unplugs (Episode.avail)
    driver choices  V2G opt-in (scenarios/episodes.to_interface, v2g_share) and, for V2G EVs, the lowest
                    state of charge the driver allows (session column soc_min_pref)
"""
from dataclasses import dataclass, replace

import numpy as np

from .episodes import DT_H, STEPS_PER_DAY, Episode


@dataclass(frozen=True)
class RequestConfig:
    il_call_prob: float = 0.01  # ASSUMPTION: about 3 activations a week; real IL activations are rarer
    reg_rho: float = 0.6  # ASSUMPTION: step-to-step correlation of the regulation deployment
    reg_sd: float = 0.25  # ASSUMPTION: stationary standard deviation of the deployment share
    dr_day_prob: float = 0.15  # ASSUMPTION: about one DR event a week
    dr_steps: int = 4  # ASSUMPTION: 2-hour events
    early_prob: float = 0.10  # ASSUMPTION: share of sessions that leave before their declared departure
    early_h: tuple[float, float] = (0.5, 3.0)  # ASSUMPTION: how much earlier, uniform, capped by the stay
    soc_min_pref: tuple[float, ...] = (0.2, 0.3, 0.5)  # ASSUMPTION: floors V2G drivers choose ...
    soc_min_pref_p: tuple[float, ...] = (0.5, 0.3, 0.2)  # ... and how often


def ar1(n: int, rho: float, sd: float, rng: np.random.Generator) -> np.ndarray:
    e = rng.normal(0.0, sd * np.sqrt(1 - rho**2), n)
    out = np.empty(n)
    prev = rng.normal(0.0, sd)
    for k in range(n):
        prev = rho * prev + e[k]
        out[k] = prev
    return np.clip(out, -1.0, 1.0)


def dr_events(ep: Episode, cfg: RequestConfig, rng: np.random.Generator) -> np.ndarray:
    ev = np.zeros(ep.n_steps, bool)
    for day in range(ep.n_steps // STEPS_PER_DAY):
        if rng.random() >= cfg.dr_day_prob:
            continue
        sl = slice(day * STEPS_PER_DAY, (day + 1) * STEPS_PER_DAY)
        peak = int(np.argmax(ep.demand_gross_mw[sl]))
        start = min(max(peak - cfg.dr_steps // 2, 0), STEPS_PER_DAY - cfg.dr_steps)
        ev[day * STEPS_PER_DAY + start: day * STEPS_PER_DAY + start + cfg.dr_steps] = True
    return ev


def early_departures(ep: Episode, cfg: RequestConfig, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Actual availability (cut at the early departure) and a per-session flag."""
    n = len(ep.sessions)
    early = rng.random(n) < cfg.early_prob
    cut_h = rng.uniform(*cfg.early_h, n)
    avail = ep.avail.copy()
    for i in np.flatnonzero(early):
        a = avail[i]
        total = a.sum()  # plugged-in half-hours
        keep = max(total - cut_h[i] / DT_H, 0.25 * total)  # stays at least a quarter of the declared time
        cum = np.cumsum(a)
        over = cum > keep
        if not over.any():
            early[i] = False
            continue
        k = int(np.argmax(over))
        a[k] = max(keep - (cum[k] - a[k]), 0.0)
        a[k + 1:] = 0.0
    return avail, early


def add_requests(ep: Episode, cfg: RequestConfig = RequestConfig(), seed: int = 0) -> Episode:
    rng = np.random.default_rng(seed)
    s = ep.sessions.copy()
    v2g = s["v2g_capable"].to_numpy(bool)
    pref = rng.choice(cfg.soc_min_pref, size=len(s), p=cfg.soc_min_pref_p)
    s["soc_min_pref"] = np.where(v2g, pref, min(cfg.soc_min_pref))
    avail, early = early_departures(ep, cfg, rng)
    s["early_departure"] = early
    return replace(ep, sessions=s, avail=avail, avail_declared=ep.avail,
                   il_call=rng.random(ep.n_steps) < cfg.il_call_prob,
                   reg_signal=ar1(ep.n_steps, cfg.reg_rho, cfg.reg_sd, rng),
                   dr_event=dr_events(ep, cfg, rng))
