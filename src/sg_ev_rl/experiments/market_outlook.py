"""Policy-value waterfall inputs: services added one at a time, in policy order, test period reported as-is.

Starting point is the bundle allowed in Singapore today (smart charging + interruptible load), then in turn:
regulation, V2G, demand response and a peak-demand tariff. Two controllers, same episodes and requests as
reports/6_services: the rolling MPC re-planned every step on realised prices (MPC_perfect) and the
perfect-foresight LP open-loop replay (LP_open). The degradation sensitivity is run on the final case only.
B1_uncontrolled (peak tariff on, no control) is kept only as a reference for the avoided peak charge.

Run:  PYTHONPATH=src python -m sg_ev_rl.experiments.market_outlook --out reports/9_market_outlook --workers 6
"""
import argparse
import json
import time
from dataclasses import asdict, replace
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from sg_ev_rl.forecast.prices import PriceForecast
from sg_ev_rl.rl.common import load_context
from sg_ev_rl.rl.service_common import env_config, service_episodes
from sg_ev_rl.scheduling.service_control import FORECAST_COLS, ServiceMPC, b1_uncontrolled, lp_perfect, run_mpc
from sg_ev_rl.sim.service_env import settle_service

N_PORTS, N_DAYS = 300, 7
DEG = (0.03, 0.10)  # besides the base 0.06 of the final case
COLS = ["net_cost_per_port_day_sgd", "energy_cost_per_port_day_sgd", "il_revenue_per_port_day_sgd",
        "dr_value_per_port_day_sgd", "reg_revenue_per_port_day_sgd", "peak_cost_per_port_day_sgd",
        "deg_cost_per_port_day_sgd", "lost_sales_per_port_day_sgd", "nondelivery_per_port_day_sgd",
        "v2g_export_per_port_day_kwh", "v2g_efc_per_v2g_session", "peak_kw", "reg_reliability", "dr_reliability",
        "il_reliability", "unmet_kwh"]

_CTX = None


def stack(cfg):
    base = replace(cfg, v2g=False, il=True, regulation=False, dr=False, peak=False)
    return [("smart+IL", base),
            ("+regulation", replace(base, regulation=True)),
            ("+V2G", replace(base, regulation=True, v2g=True)),
            ("+DR", replace(base, regulation=True, v2g=True, dr=True)),
            ("+peak", replace(base, regulation=True, v2g=True, dr=True, peak=True))]


def _init():
    global _CTX
    _CTX = load_context()


def one_episode(args):
    k, ep, want = args
    cfg = env_config()
    fc = PriceForecast(_CTX.market, "perfect", cols=FORECAST_COLS) if "MPC_perfect" in want else None
    fc7 = PriceForecast(_CTX.market, "profile7", cols=FORECAST_COLS) if "MPC_profile7" in want else None
    rows = ([{"episode": k, "case": "B1_uncontrolled", "controller": "B1",
              **settle_service(b1_uncontrolled(ep, cfg))}] if "B1" in want else [])
    cases = stack(cfg) + [(f"+peak_deg{d:g}", replace(c, deg_cost_sgd_per_kwh=d))
                          for name, c in stack(cfg) if name == "+peak" for d in DEG]
    for name, c in cases:
        if fc7 is not None:
            rows.append({"episode": k, "case": name, "controller": "MPC_profile7",
                         **settle_service(run_mpc(ep, ServiceMPC(fc7, c)))})
        if fc is not None:
            rows.append({"episode": k, "case": name, "controller": "MPC_perfect",
                         **settle_service(run_mpc(ep, ServiceMPC(fc, c)))})
        if "LP_open" in want:
            rows.append({"episode": k, "case": name, "controller": "LP_open",
                         **settle_service(lp_perfect(ep, c)[0])})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("reports/9_market_outlook"))
    ap.add_argument("--splits", nargs="+", default=["test", "validation"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--controllers", nargs="+", default=["MPC_profile7", "MPC_perfect", "LP_open"])
    args = ap.parse_args()
    tab = args.out / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    ctx = load_context()
    cfg = env_config()
    order = ["B1_uncontrolled"] + [n for n, _ in stack(cfg)] + [f"+peak_deg{d:g}" for d in DEG]
    check = {"config": asdict(cfg), "n_ports": N_PORTS, "n_days": N_DAYS, "episodes": {}, "seconds": {}}
    with Pool(args.workers, initializer=_init) as pool:
        for split in args.splits:
            eps = service_episodes(ctx, split, N_PORTS, N_DAYS)
            check["episodes"][split] = len(eps)
            t0 = time.time()
            rows = []
            for k, r in enumerate(pool.imap(one_episode, [(k, e, args.controllers) for k, e in enumerate(eps)])):
                rows += r
                print(f"{split} episode {k} done", flush=True)
            check["seconds"][split] = round(time.time() - t0, 1)
            df = pd.DataFrame(rows)
            suffix = "" if len(args.controllers) == 3 else "_profile7only"
            df.to_csv(tab / f"waterfall_{split}_episodes{suffix}.csv", index=False)
            t = df.groupby(["controller", "case"])[COLS].mean().reset_index()
            t["saving_vs_smart_il"] = t["controller"].map(
                dict(zip(t.loc[t["case"] == "smart+IL", "controller"],
                         t.loc[t["case"] == "smart+IL", "net_cost_per_port_day_sgd"], strict=True))) \
                - t["net_cost_per_port_day_sgd"]
            t["case"] = pd.Categorical(t["case"], order, ordered=True)
            t = t.sort_values(["controller", "case"])
            in_stack = t["case"].isin([n for n, _ in stack(cfg)])
            t.loc[in_stack, "step_value"] = -t[in_stack].groupby("controller")["net_cost_per_port_day_sgd"].diff()
            t.round(4).to_csv(tab / f"waterfall_{split}_summary{suffix}.csv", index=False)
            with pd.option_context("display.width", 250, "display.max_columns", 24):
                print(t[["controller", "case", "net_cost_per_port_day_sgd", "step_value",
                         "saving_vs_smart_il", "peak_cost_per_port_day_sgd",
                         "v2g_export_per_port_day_kwh"]].round(3).to_string(index=False))
    (tab / "waterfall_check.json").write_text(json.dumps(check, indent=2, default=str))
    print(json.dumps(check["seconds"]))


if __name__ == "__main__":
    main()
