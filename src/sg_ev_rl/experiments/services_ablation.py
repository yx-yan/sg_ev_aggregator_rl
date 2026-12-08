"""Value of each service and of V2G in the full-service environment, closed loop.

Services are added one at a time on the same validation and test episodes; the peak tariff and the lost-sales
charge apply throughout, so every row is priced the same way:

    smart            smart charging only
    +IL              + interruptible load           (allowed in Singapore today)
    +DR              + demand response              (allowed today; event process assumed)
    +regulation      + regulation                   (future scenario)
    +V2G             + V2G discharge = full service (future scenario)

Main controller: the rolling MPC with REALISED prices (MPC_perfect), re-planned every step, so it reacts to IL
calls, regulation deployment and early departures as they happen; it does not know future arrivals, those
requests or the departures in advance. Each case is also run as the open-loop replay of the one-shot LP
(LP_open), whose plan cannot react: the gap between the two is the cost of not re-planning (it is what made
regulation look loss-making in the first, open-loop version of this table). Degradation sensitivity is run on
the +V2G case only; cases without V2G do not depend on it.

Run:  PYTHONPATH=src python -m sg_ev_rl.experiments.services_ablation --out reports/6_services --workers 2
"""
import argparse
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from sg_ev_rl.forecast.prices import PriceForecast
from sg_ev_rl.rl.common import load_context
from sg_ev_rl.rl.service_common import env_config, service_episodes
from sg_ev_rl.scheduling.service_control import FORECAST_COLS, ServiceMPC, b1_uncontrolled, lp_perfect, run_mpc
from sg_ev_rl.sim.service_env import settle_service

N_PORTS, N_DAYS = 300, 7
DEG = (0.03, 0.10)  # besides the base 0.06 of the +V2G case
COLS = ["net_cost_per_port_day_sgd", "energy_cost_per_port_day_sgd", "il_revenue_per_port_day_sgd",
        "dr_value_per_port_day_sgd", "reg_revenue_per_port_day_sgd", "peak_cost_per_port_day_sgd",
        "deg_cost_per_port_day_sgd", "lost_sales_per_port_day_sgd", "v2g_export_per_port_day_kwh",
        "v2g_efc_per_v2g_session", "peak_kw", "reg_reliability", "dr_reliability"]

_CTX = None


def stack(cfg):
    off = replace(cfg, v2g=False, il=False, regulation=False, dr=False)
    return [("smart", off), ("+IL", replace(off, il=True)), ("+DR", replace(off, il=True, dr=True)),
            ("+regulation", replace(off, il=True, dr=True, regulation=True)), ("+V2G", cfg)]


def _init():
    global _CTX
    _CTX = load_context()


def one_episode(args):
    k, ep = args
    cfg = env_config()
    fc = PriceForecast(_CTX.market, "perfect", cols=FORECAST_COLS)
    rows = [{"episode": k, "case": "B1_uncontrolled", "controller": "B1", **settle_service(b1_uncontrolled(ep, cfg))}]
    cases = stack(cfg) + [(f"+V2G_deg{d:g}", replace(cfg, deg_cost_sgd_per_kwh=d)) for d in DEG]
    for name, c in cases:
        rows.append({"episode": k, "case": name, "controller": "MPC_perfect",
                     **settle_service(run_mpc(ep, ServiceMPC(fc, c)))})
        rows.append({"episode": k, "case": name, "controller": "LP_open", **settle_service(lp_perfect(ep, c)[0])})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("reports/6_services"))
    ap.add_argument("--splits", nargs="+", default=["validation", "test"])
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    tab = args.out / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    ctx = load_context()
    cfg = env_config()
    order = ["B1_uncontrolled"] + [n for n, _ in stack(cfg)] + [f"+V2G_deg{d:g}" for d in DEG]
    with Pool(args.workers, initializer=_init) as pool:
        for split in args.splits:
            eps = service_episodes(ctx, split, N_PORTS, N_DAYS)
            rows = []
            for k, r in enumerate(pool.imap(one_episode, enumerate(eps))):
                rows += r
                print(f"{split} episode {k} done", flush=True)
            df = pd.DataFrame(rows)
            df.to_csv(tab / f"ablation_{split}_episodes.csv", index=False)
            t = df.groupby(["controller", "case"])[COLS].mean().reset_index()
            b1 = t.loc[t["case"] == "B1_uncontrolled", "net_cost_per_port_day_sgd"].iloc[0]
            t["saving_vs_b1"] = b1 - t["net_cost_per_port_day_sgd"]
            t["case"] = pd.Categorical(t["case"], order, ordered=True)
            t = t.sort_values(["controller", "case"])
            in_stack = t["case"].isin([n for n, _ in stack(cfg)])
            t.loc[in_stack, "step_value"] = -t[in_stack].groupby("controller")["net_cost_per_port_day_sgd"].diff()
            t.round(4).to_csv(tab / f"ablation_{split}_summary.csv", index=False)
            with pd.option_context("display.width", 250, "display.max_columns", 20):
                print(t[["controller", "case", "net_cost_per_port_day_sgd", "saving_vs_b1", "step_value",
                         "reg_revenue_per_port_day_sgd", "v2g_efc_per_v2g_session"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
