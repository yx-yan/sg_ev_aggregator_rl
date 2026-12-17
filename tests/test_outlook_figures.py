"""The market-outlook waterfall figure only re-presents the tables; check the numbers it draws against them."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPORT = Path(__file__).resolve().parents[1] / "reports" / "9_market_outlook"


@pytest.fixture(scope="module")
def mf():
    spec = importlib.util.spec_from_file_location("outlook_make_figures", REPORT / "make_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("ctl", ["MPC_profile7", "MPC_perfect", "LP_open"])
def test_waterfall_values_match_tables(mf, ctl):
    wf = mf.load_waterfall()
    today, steps, full = mf.waterfall_values(wf, ctl)
    sub = wf[(wf.controller == ctl) & (wf.case.isin(mf.STEPS))].set_index("case").loc[mf.STEPS]
    # increments equal the published step_value column (regulation, V2G, DR, peak tariff)
    assert np.allclose(steps, sub["step_value"].to_numpy()[1:], atol=1e-3)
    # the two totals are cumulative: today + sum(steps) = full stack
    assert full == pytest.approx(today + steps.sum())
    # totals equal the saving vs uncontrolled (B1) in outlook_scenarios.csv
    out = pd.read_csv(REPORT / "tables" / "outlook_scenarios.csv")
    name = {"MPC_profile7": "MPC (profile7 forecast)", "MPC_perfect": "MPC (realised prices)",
            "LP_open": "LP (perfect foresight)"}[ctl]
    ref = out[(out.scenario == "Mid") & (out.controller == name)].set_index("case")["saving_vs_b1_per_port_day"]
    assert today == pytest.approx(ref["smart+IL"], abs=1e-6)
    assert full == pytest.approx(ref["+peak"], abs=1e-6)
