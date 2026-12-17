"""Shadow-mode historical replay: occupancy snapshots -> rolling MPC suggestions -> replay.json, then the demo page.

Reads (read-only) the processed charger tables under Research/datasets/interim/ev_charging/ and the market
table. Plans are recorded, never sent. The replay week lies inside the real-scenario period
(2026-09-04..10-25), which is for display and final evaluation only: nothing here is tuned on it, the
duration profile comes from the calibration window 2026-10-26..11-09 (scenarios/public_charging.py).

One command, replay then page (http://127.0.0.1:8765/):
    python -m sg_ev_rl.experiments.shadow_replay --serve
Page only, from an earlier replay:
    python -m sg_ev_rl.experiments.shadow_replay --serve-only
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sg_ev_rl.forecast.prices import PriceForecast
from sg_ev_rl.market.loader import TZ, load_market
from sg_ev_rl.market.paths import ev_charging_dir, market_table_path, runs_dir
from sg_ev_rl.scenarios.public_charging import load_profile
from sg_ev_rl.scheduling.mpc import RollingMPC
from sg_ev_rl.shadow.engine import ShadowEngine, select_ports
from sg_ev_rl.shadow.prices import ReplayPrices
from sg_ev_rl.shadow.server import serve
from sg_ev_rl.shadow.state import DurationModel, PortInfo, SessionTracker, occupancy_grid

DEFAULT_START = "2026-10-05"  # Monday; why this week: docs/2026-12-16_shadow_mode_design.md, section 10
MAX_SNAPSHOT_GAP_MIN = 10.0  # one missed 5-minute poll is tolerated, two are not
FRAME_MIN = 5


def check_snapshots(snaps: pd.DataFrame, lo: pd.Timestamp, hi: pd.Timestamp) -> float:
    """Largest gap (minutes) between consecutive snapshots in [lo, hi), naive SGT; raises if there are none."""
    ts = snaps.loc[(snaps["ts"] >= lo) & (snaps["ts"] < hi), "ts"].sort_values()
    if ts.empty:
        raise ValueError(f"no snapshots between {lo} and {hi}")
    edges = pd.concat([pd.Series([lo]), ts, pd.Series([hi])])
    return float(edges.diff().dropna().max() / pd.Timedelta(minutes=1))


def replay(ports: dict[str, PortInfo], occupied: np.ndarray, grid: pd.DatetimeIndex, week_start: pd.Timestamp,
           market: pd.DataFrame, durations: dict, forecast: str = "profile7",
           departure_quantile: float | None = None, safety_quantile: float = 0.05) -> dict:
    """Run the engine over an occupancy grid (tz-aware SGT); the common core of the replay and its validation."""
    engine = ShadowEngine(
        ports=ports,
        tracker=SessionTracker(ports, DurationModel(durations, departure_quantile, safety_quantile)),
        prices=ReplayPrices(market),
        mpc=RollingMPC(PriceForecast(market, forecast), control="per_ev"))
    return engine.run(occupied, grid, week_start)


def build_replay(start: str, days: int, warmup_days: int, n_ports: int, seed: int, forecast: str,
                 allow_gaps: bool = False, departure_quantile: float | None = None,
                 safety_quantile: float = 0.05) -> dict:
    week_start = pd.Timestamp(start).tz_localize(TZ)
    week_end = week_start + pd.Timedelta(days=days)
    grid_start = week_start - pd.Timedelta(days=warmup_days)
    lo, hi = grid_start.tz_localize(None), week_end.tz_localize(None)
    d = ev_charging_dir()

    gap = check_snapshots(pd.read_parquet(d / "snapshot_index.parquet"), lo, hi)
    if gap > MAX_SNAPSHOT_GAP_MIN and not allow_gaps:
        raise SystemExit(f"snapshot gap of {gap:.0f} min in {lo}..{hi}; pick another week or pass --allow-gaps")

    ports = select_ports(pd.read_parquet(d / "charger_ports.parquet"), n_ports, seed, alive_from=lo, alive_to=hi)
    events = pd.read_parquet(d / "status_events.parquet")
    events = events[events["ev_cp_id"].isin(list(ports)) & (events["ts"] < hi)]  # keep pre-window state
    grid = pd.date_range(lo, hi - pd.Timedelta(minutes=FRAME_MIN), freq=f"{FRAME_MIN}min")
    occupied = occupancy_grid(events, list(ports), grid)

    market = load_market(market_table_path())
    out = replay(ports, occupied, grid.tz_localize(TZ), week_start, market, load_profile().durations, forecast,
                 departure_quantile, safety_quantile)
    out["summary"].update({"start": str(week_start.date()), "days": days, "warmup_days": warmup_days, "seed": seed,
                           "max_snapshot_gap_min": gap, "occupied_share": round(float(occupied.mean()), 4)})
    out["ports"] = [[p.ev_cp_id, p.zone, p.current, p.power_kw] for p in ports.values()]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Shadow-mode replay over recorded occupancy snapshots, with a local page")
    ap.add_argument("--start", default=DEFAULT_START, help="first replay day (Monday 00:00), SGT")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--warmup-days", type=int, default=1, help="days before --start used only to build state")
    ap.add_argument("--ports", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261216, help="port sampling seed")
    ap.add_argument("--forecast", default="profile7", choices=("profile7", "last_day", "last_week", "perfect"),
                    help="price forecast for later steps; perfect is look-ahead, for diagnostics only")
    ap.add_argument("--departure-quantile", type=float, default=None,
                    help="quantile of the conditional remaining plug-in time used as expected departure "
                         "(default: conditional mean)")
    ap.add_argument("--safety-quantile", type=float, default=0.05,
                    help="quantile of the remaining plug-in time the safety layer protects (lower = more cautious)")
    ap.add_argument("--out", default=str(runs_dir("shadow")), help="output directory (replay.json)")
    ap.add_argument("--allow-gaps", action="store_true", help="replay even if snapshots are missing")
    ap.add_argument("--serve", action="store_true", help="after the replay, serve the page")
    ap.add_argument("--serve-only", action="store_true", help="serve an existing replay.json without recomputing")
    ap.add_argument("--http-port", type=int, default=8765)
    args = ap.parse_args()

    path = Path(args.out) / "replay.json"
    if not args.serve_only:
        print(f"replay {args.start} + {args.days} d (SGT), {args.ports} ports, forecast {args.forecast}")
        replay = build_replay(args.start, args.days, args.warmup_days, args.ports, args.seed, args.forecast,
                              args.allow_gaps, args.departure_quantile, args.safety_quantile)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(replay, separators=(",", ":")))
        print(json.dumps(replay["summary"], indent=2, ensure_ascii=False))
        print(f"wrote {path} ({len(replay['frames'])} frames, {len(replay['plans'])} decisions)")
    if args.serve or args.serve_only:
        serve(path, args.http_port)


if __name__ == "__main__":
    main()
