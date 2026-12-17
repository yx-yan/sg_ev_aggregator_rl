"""Choose the departure rules of the shadow engine on synthetic validation weeks (2026 Q1).

Occupancy and prices exist together only inside the real-scenario period, which may not be used for
tuning (market/splits.py). So the rule is chosen where tuning is allowed: sessions from the calibrated
generator on the validation-split weeks, turned into 5-minute occupancy, replayed with the shadow engine
(which sees occupancy only, never the generated departures or energy need) against real validation-period prices.

    python -m sg_ev_rl.experiments.shadow_departure_quantile
"""
import argparse
import itertools
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from sg_ev_rl.experiments.shadow_replay import replay
from sg_ev_rl.market.loader import TZ, load_market
from sg_ev_rl.market.paths import market_table_path
from sg_ev_rl.scenarios import public_charging as pc
from sg_ev_rl.scenarios.episodes import portfolio_of_size
from sg_ev_rl.shadow.state import PortInfo

WEEKS = (date(2026, 2, 2), date(2026, 3, 2))  # Mondays inside the validation split, no public holiday
PLAN_QUANTILES = (None,)  # None = conditional mean (0.5 gave the same result within 3 %)
SAFETY_QUANTILES = (0.25, 0.1, 0.05, 0.02)
FRAME_MIN = 5
COLUMNS = ("n_sessions", "cost_uncontrolled_sgd", "cost_mpc_sgd", "energy_saving_sgd", "il_revenue_sgd",
           "unmet_u_kwh", "unmet_mpc_kwh", "saving_sgd")


def synthetic_occupancy(profile: pc.PublicChargingProfile, ports_df: pd.DataFrame, week: date, n_ports: int,
                        seed: int) -> tuple[dict[str, PortInfo], np.ndarray, pd.DatetimeIndex]:
    """One warm-up day plus one week of generated sessions as an occupancy grid (naive SGT grid)."""
    start = pd.Timestamp(week) - pd.Timedelta(days=1)
    s = pc.generate(profile, portfolio_of_size(ports_df, n_ports), start.date(), 8, seed=seed)
    ports = {pid: PortInfo(pid, z, c, float(kw)) for pid, z, c, kw in
             s[["port_id", "zone", "current", "port_kw"]].drop_duplicates("port_id").itertuples(index=False)}
    grid = pd.date_range(start, periods=8 * 24 * 60 // FRAME_MIN, freq=f"{FRAME_MIN}min")
    occ = np.zeros((len(ports), len(grid)), dtype=bool)
    row = {pid: i for i, pid in enumerate(ports)}
    grid_ns = grid.to_numpy(dtype="datetime64[ns]")
    arrive, leave = (s[c].to_numpy(dtype="datetime64[ns]") for c in ("arrival_ts", "departure_ts"))
    lo = np.searchsorted(grid_ns, arrive, side="left")  # first frame at or after arrival
    hi = np.searchsorted(grid_ns, leave, side="left")  # first frame at or after departure
    for pid, a, d in zip(s["port_id"], lo, hi, strict=True):
        occ[row[pid], a:d] = True
    return ports, occ, grid


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ports", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="reports/12_shadow_replay/tables/departure_quantile_validation.csv")
    args = ap.parse_args()

    sessions, ports_df, snaps = pc.load_calibration_inputs()
    profile = pc.calibrate(sessions, ports_df, snaps)
    market = load_market(market_table_path())
    rows = []
    for i, week in enumerate(WEEKS):
        ports, occ, grid = synthetic_occupancy(profile, ports_df, week, args.ports, args.seed + i)  # independent weeks
        for q, qs in itertools.product(PLAN_QUANTILES, SAFETY_QUANTILES):
            res = replay(ports, occ, grid.tz_localize(TZ), pd.Timestamp(week).tz_localize(TZ), market,
                         profile.durations, "profile7", q, qs)["summary"]
            rows.append({"week": str(week), "departure_quantile": "mean" if q is None else q, "safety_quantile": qs,
                         **{k: res[k] for k in COLUMNS}})
            print(rows[-1])
    table = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    cols = ["energy_saving_sgd", "il_revenue_sgd", "unmet_mpc_kwh", "unmet_u_kwh", "saving_sgd"]
    print(table.groupby(["departure_quantile", "safety_quantile"], sort=False)[cols].sum().round(1))


if __name__ == "__main__":
    main()
