"""Training data for the residual: windows equal the full table, augmentation is what it says, 2025 only."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from conftest import START, synthetic_market

from sg_ev_rl.forecast.spike_scenarios import PRICE_CAP, SpikePool
from sg_ev_rl.market.splits import SPLITS
from sg_ev_rl.rl.residual_data import (
    HISTORY_DAYS,
    KINDS,
    PRICE_SCALE,
    TaskSpec,
    augment,
    build_task,
    featurize,
    overlay_spikes,
    sample_specs,
    slots_of,
    window,
)

FEATURES = ("usep_price_pct_336", "reserve_price_CONRESA_pct_336", "reserve_price_CONRESA_ratio_mean_336",
            "reserve_price_CONRESA_fc24_ratio", "usep_price_ratio_mean_336", "usep_price_fc24_ratio")


@pytest.fixture(scope="module")
def raw():
    return synthetic_market()


def episode_rows(df, start, days):
    t0 = pd.Timestamp(start).tz_localize("Asia/Singapore")
    ts = df["interval_start"]
    return df[(ts >= t0) & (ts < t0 + pd.Timedelta(days=days))].reset_index(drop=True)


def test_unaugmented_window_matches_the_full_table(raw):
    full = episode_rows(featurize(raw), START, 2)
    w, params = augment(window(raw, START, 2), "none", np.random.default_rng(0), None)
    assert params == {} and len(w) == (HISTORY_DAYS + 2) * 48
    part = episode_rows(featurize(w), START, 2)
    for c in ("usep_price", "reserve_price_CONRESA"):
        np.testing.assert_array_equal(part[c], full[c])
    for c in FEATURES:
        np.testing.assert_allclose(part[c], full[c], rtol=1e-9, atol=1e-12, err_msg=c)


def test_level_augmentation_scales_prices_and_keeps_relative_features(raw):
    w0 = window(raw, START, 2)
    w, p = augment(w0, "level", np.random.default_rng(3), None)
    for c, key in (("usep_price", "k_usep"), ("reserve_price_CONRESA", "k_conres")):
        lo, hi = PRICE_SCALE[c]
        assert lo <= p[key] <= hi
        np.testing.assert_allclose(w[c], w0[c] * p[key], rtol=1e-12)
    a, b = episode_rows(featurize(w), START, 2), episode_rows(featurize(w0), START, 2)
    np.testing.assert_allclose(a["usep_price_pct_336"], b["usep_price_pct_336"])


def test_spike_overlay_only_raises_prices():
    rng = np.random.default_rng(0)
    y = 100 * np.exp(rng.normal(0, 0.05, 48 * 20))
    y[48 * 12 + 30:48 * 12 + 33] *= 5
    slots = np.tile(np.arange(48), 20)
    pool = SpikePool.fit(y, len(y), slots)
    out = overlay_spikes(y, slots, pool, 50.0, np.random.default_rng(1))
    assert (out >= y).all() and (out <= np.maximum(y, PRICE_CAP)).all()
    assert (out > y * 1.5).sum() > 10
    assert (out[:336] == y[:336]).all()  # no trailing median yet: no onsets in the first week
    np.testing.assert_array_equal(out, overlay_spikes(y, slots, pool, 50.0, np.random.default_rng(1)))


def test_spike_augmentation_leaves_the_reserve_price(raw):
    w0 = window(raw, START, 2)
    m = raw[raw["interval_start"] < pd.Timestamp(START).tz_localize("Asia/Singapore")]
    pool = SpikePool.fit(m["usep_price"].to_numpy(), len(m), slots_of(m["interval_start"]))
    w, p = augment(w0, "spike", np.random.default_rng(2), pool)
    assert 1.0 <= p["spike_rate"] <= 3.0
    assert (w["usep_price"] >= w0["usep_price"]).all()
    np.testing.assert_array_equal(w["reserve_price_CONRESA"], w0["reserve_price_CONRESA"])
    with pytest.raises(ValueError):
        augment(w0, "spike", np.random.default_rng(2), None)


def test_specs_stay_in_2025_with_history_and_cycle_kinds():
    specs = sample_specs(300, seed=0)
    assert [s.kind for s in specs[:6]] == [*KINDS, *KINDS]
    first = SPLITS["train"][0] + timedelta(days=HISTORY_DAYS)
    for s in specs:
        assert first <= s.start and s.start + timedelta(days=6) <= SPLITS["train"][1]
    assert specs == sample_specs(300, seed=0)


def test_tasks_reaching_the_validation_split_are_refused():
    with pytest.raises(ValueError, match="validation"):
        build_task(None, None, None, TaskSpec(date(2025, 12, 27), "none", 0))
