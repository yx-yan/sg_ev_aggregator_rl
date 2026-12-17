import numpy as np
import pandas as pd
import pytest

from sg_ev_rl.market.loader import TZ
from sg_ev_rl.shadow.state import PortInfo


@pytest.fixture
def ac() -> PortInfo:
    return PortInfo("AC1", "CENTRAL", "AC", 7.4)


@pytest.fixture
def dc() -> PortInfo:
    return PortInfo("DC1", "CENTRAL", "DC", 50.0)


@pytest.fixture
def market() -> pd.DataFrame:
    """20 days from 2026-09-01 of synthetic half-hourly prices with an evening peak and a day-to-day wobble."""
    idx = pd.date_range("2026-09-01", periods=20 * 48, freq="30min", tz=TZ)
    hour = idx.hour + idx.minute / 60
    usep = 120 + 80 * np.exp(-((hour - 19) ** 2) / 8) + 10 * np.sin(idx.day_of_week * 1.7)
    return pd.DataFrame({"interval_start": idx, "usep_price": usep, "reserve_price_CONRESA": np.full(len(idx), 8.0)})


@pytest.fixture
def durations() -> dict[tuple, np.ndarray]:
    """Calibrated-profile shaped duration samples (minutes): AC stays 3-5 h, DC stays 30-60 min."""
    rng = np.random.default_rng(0)
    out = {}
    for day in ("weekday", "weekend"):
        out[("AC", day)] = rng.uniform(180, 300, 200)
        out[("DC", day)] = rng.uniform(30, 60, 200)
    return out
