"""Value of departure information: how much of the IL and smart-charging value survives when the operator does
not know when each car leaves, and how much a driver-declared departure (app input) wins back.

Same setting and episodes as reports/4_final (300 public ports, 7-day episodes, smart charging + IL, seed
scenario rl_eval): the validation weeks (2026 Q1) and the test weeks (2026-04-01..09-03). For each episode and
information level (scenarios/departure_info.py) three controllers run on the same sessions and prices:

    B1_uncontrolled   charge at full power on arrival, no IL (does not use departures; the reference)
    B1_il             the same charging, plus all the IL the load can back before the believed departure
    B4_mpc            rolling MPC, profile7 price forecast, aggregate action (the 4_final MPC row)

With every departure declared and correct, B1_il and B4_mpc reproduce reports/4_final exactly (checked).

Run:  PYTHONPATH=src python -m sg_ev_rl.experiments.departure_info --out reports/14_departure_info
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from sg_ev_rl.forecast.prices import PriceForecast
from sg_ev_rl.rl.common import fixed_episodes, load_context, rl_env_config
from sg_ev_rl.scenarios.departure_info import DepartureInfo, with_departure_info
from sg_ev_rl.scenarios.episodes import seed_for
from sg_ev_rl.scheduling import fleet_rules as R
from sg_ev_rl.scheduling.mpc import RollingMPC, run_mpc
from sg_ev_rl.settlement.report import settle_episode

N_PORTS, N_DAYS = 300, 7
SHARES = (0.0, 0.25, 0.5, 0.75, 1.0)
QUANTILES = (0.05, 0.25)  # 0.05 = the shadow engine's safety quantile; 0.25 = a bolder operator
ERRORS = (0.0, 0.1)  # 0.1 = scenarios/requests.RequestConfig.early_prob
SPLITS = ("validation", "test")


def grid() -> list[DepartureInfo]:
    out = []
    for f in SHARES:
        for q in QUANTILES:
            for e in ERRORS:
                if (f == 1.0 and q != QUANTILES[0]) or (f == 0.0 and e > 0):
                    continue  # q is unused with all drivers declaring; the error is unused with none declaring
                out.append(DepartureInfo(share_declared=f, safety_quantile=q, declare_error_prob=e))
    return out


_CTX = None


def _ctx():
    global _CTX
    if _CTX is None:
        _CTX = load_context()
    return _CTX


def run_one(split: str, k: int) -> list[dict]:
    ctx = _ctx()
    ep0 = fixed_episodes(ctx, split, N_PORTS, N_DAYS)[k]
    fc = PriceForecast(ctx.market, "profile7")
    rows = []
    base = {"split": split, "episode": k, "start": str(ep0.start)}
    rows.append({**base, "info": "none_needed", "policy": "B1_uncontrolled",
                 **settle_episode(R.run(ep0, R.Uncontrolled()))})
    for info in grid():
        ep = with_departure_info(ep0, ctx.profile.durations, info, seed=seed_for("departure_info", split, k))
        tag = {**base, "info": info.label, "share_declared": info.share_declared,
               "safety_quantile": info.safety_quantile, "declare_error_prob": info.declare_error_prob}
        rows.append({**tag, "policy": "B1_il", **settle_episode(R.run(ep, R.Uncontrolled(), il_share=1.0))})
        t0 = time.perf_counter()
        core = run_mpc(ep, RollingMPC(fc, "aggregate"), rl_env_config())
        rows.append({**tag, "policy": "B4_mpc", **settle_episode(core), "wall_s": time.perf_counter() - t0})
    print(f"{split} {k} done", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("reports/14_departure_info"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="first k episodes per split (smoke test)")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    args = ap.parse_args()
    ctx = _ctx()
    jobs = [(sp, k) for sp in args.splits
            for k in range(len(fixed_episodes(ctx, sp, N_PORTS, N_DAYS, limit=args.limit)))]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for part in pool.map(run_one, *zip(*jobs)) for r in part]
    df = pd.DataFrame(rows)
    tables = args.out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables / "departure_info_episodes.csv", index=False)
    summary = summarise(df)
    summary.to_csv(tables / "departure_info_summary.csv", index=False)
    (tables / "departure_info_check.json").write_text(json.dumps(check_against_final(df), indent=2))
    print(summary.to_string())


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    ref = (df[df.policy == "B1_uncontrolled"].set_index(["split", "episode"])["net_cost_sgd"]
           .rename("ref_net_cost_sgd"))
    d = df[df.policy != "B1_uncontrolled"].join(ref, on=["split", "episode"])
    d["saving_vs_b1_sgd"] = d["ref_net_cost_sgd"] - d["net_cost_sgd"]
    keys = ["split", "policy", "info", "share_declared", "safety_quantile", "declare_error_prob"]
    agg = d.groupby(keys, sort=False).agg(
        weeks=("episode", "size"), il_revenue_sgd_week=("il_revenue_sgd", "mean"),
        energy_cost_sgd_week=("energy_cost_sgd", "mean"), net_cost_per_port_day=("net_cost_per_port_day_sgd", "mean"),
        saving_vs_b1_sgd_week=("saving_vs_b1_sgd", "mean"), unmet_kwh_week=("unmet_kwh", "mean"))
    return agg.reset_index()


def check_against_final(df: pd.DataFrame) -> dict:
    """Full, correct declaration must reproduce reports/4_final (same episodes, same controllers)."""
    out = {}
    for split in df.split.unique():
        f = Path(f"reports/4_final/tables/final_{split}_episodes.csv")
        if not f.exists():
            continue
        fin = pd.read_csv(f)
        for mine, theirs in (("B1_il", "B1_il"), ("B4_mpc", "B4_mpc_profile7_aggregate"),
                             ("B1_uncontrolled", "B1_uncontrolled")):
            a = df[(df.split == split) & (df.policy == mine) & (df["info"].isin(["f1_q0.05", "none_needed"]))]
            b = fin[fin.policy == theirs].set_index("episode").loc[a.episode]
            out[f"{split}/{mine}"] = {
                "max_abs_diff_net_cost_sgd": float((a.set_index("episode")["net_cost_sgd"] - b["net_cost_sgd"]).abs().max()),
                "max_abs_diff_il_revenue_sgd": float((a.set_index("episode")["il_revenue_sgd"] - b["il_revenue_sgd"]).abs().max())}
    return out


if __name__ == "__main__":
    main()
