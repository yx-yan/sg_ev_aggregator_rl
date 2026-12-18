"""Synthetic market, quantile forecast and episodes for the residual tests (no research data needed)."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from sg_ev_rl.forecast.quantile import QuantileForecast
from sg_ev_rl.rl.residual_data import featurize
from sg_ev_rl.rl.residual_env import ResidualTask
from sg_ev_rl.scenarios import episodes as E

TZ = "Asia/Singapore"
START = date(2025, 3, 3)
HISTORY, AFTER = 34, 4  # days of market before and after START
ETA = 0.92


def synthetic_market(seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp(START).tz_localize(TZ) - pd.Timedelta(days=HISTORY)
    ts = pd.date_range(t0, periods=48 * (HISTORY + AFTER), freq="30min")
    slot = np.asarray(ts.hour * 2 + ts.minute // 30)
    usep = (120 + 40 * np.sin((slot / 2 - 9) / 24 * 2 * np.pi)) * np.exp(rng.normal(0, 0.2, len(ts)))
    usep[rng.random(len(ts)) < 0.01] *= 4  # a few spikes
    conres = np.maximum(1.0, 15 + 8 * np.cos(slot / 48 * 2 * np.pi) + rng.normal(0, 4, len(ts)))
    return pd.DataFrame({"interval_start": ts, "usep_price": usep, "reserve_price_CONRESA": conres,
                         "regulation_price": 10.0, "demand_gross_mw": 6000.0})


def sessions(n=40, days=2, seed=5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp(START).tz_localize(TZ)
    out = []
    for k in range(n):
        arr = rng.uniform(0, 24 * days - 1)
        dwell = rng.uniform(0.3, 14)
        kw = float(rng.choice([7.4, 11.0, 50.0]))
        need = ETA * kw * dwell * rng.uniform(0.1, 1.0)  # feasible at arrival
        out.append({"session_id": f"s{k}", "port_id": f"p{k}", "arrival_ts": t0 + pd.Timedelta(hours=arr),
                    "departure_ts": t0 + pd.Timedelta(hours=arr + dwell), "segment": "destination",
                    "zone": "central", "battery_kwh": 60.0, "soc_arrival": 0.3, "soc_target": 0.3 + need / 60,
                    "p_charge_max_kw": kw, "charger_type": "AC", "energy_kwh": need, "feasible_at_arrival": True,
                    "v2g_capable": False, "p_discharge_max_kw": 0.0})
    return pd.DataFrame(out)


@pytest.fixture(scope="session")
def market():
    return featurize(synthetic_market())


@pytest.fixture(scope="session")
def qf(market):
    return QuantileForecast(market, pd.Timestamp(START).tz_localize(TZ), max_rows=1500, origin_stride=8).fit()


def make_task(market, qf, n=40, days=2, seed=5) -> ResidualTask:
    ep = E.episode_from_sessions(sessions(n, days, seed), market, START, days, n_ports=n, fleet_kw=n * 10.0,
                                 scenario_id="residual-test")
    return ResidualTask(ep, qf)


@pytest.fixture
def task(market, qf):
    return make_task(market, qf)
