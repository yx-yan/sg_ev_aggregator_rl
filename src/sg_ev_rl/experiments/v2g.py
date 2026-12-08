"""Minimal V2G + battery degradation experiment (scenario: V2G is not open to EV aggregations in Singapore today).

Same 300-port, 7-day validation and test weeks as experiments/final.py (identical sessions); half of the AC
sessions are V2G-capable (as in reports/2_env_services/2026-11-11_service_values.md). Every V2G run also offers
interruptible load, so it is compared with the charge-only + IL main line.

Controllers (all through FleetCore, so settlement is identical):
  B1_il                          uncontrolled + IL (rule reference)
  MPC_c                          rolling MPC, profile7 forecast, per-EV control, charge only + IL
  MPC_v2g_deg{c}                 the same MPC that may also discharge, degradation cost c S$/kWh out of the battery
  LP_c / LP_v2g_deg{c}           perfect-foresight LP (bounds), replayed per EV

Degradation is a throughput cost on V2G energy (c * discharged battery energy); the sweep shows how the V2G
value and the battery use (equivalent full cycles) depend on it.

Run:  PYTHONPATH=src python -m sg_ev_rl.experiments.v2g --out reports/5_v2g
"""
import argparse
import json
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sg_ev_rl.experiments.style import INK2, SERIES, style_axes
from sg_ev_rl.forecast.prices import PriceForecast
from sg_ev_rl.rl.common import fixed_episodes, load_context
from sg_ev_rl.scheduling import fleet_rules as R
from sg_ev_rl.scheduling.mpc import RollingMPC, run_mpc
from sg_ev_rl.scheduling.service_lp import ServiceConfig, solve_service_lp
from sg_ev_rl.settlement.report import settle_episode
from sg_ev_rl.sim.fleet_env import EnvConfig, FleetCore

N_PORTS, N_DAYS, V2G_SHARE = 300, 7, 0.5
SCENARIO = "rl_eval"  # the seeds of experiments/final.py
MPC_DEGS = (0.03, 0.06, 0.10)
LP_DEGS = (0.0, 0.03, 0.06, 0.10, 0.15)
BASE_DEG = 0.06
KPIS = ["net_cost_per_port_day_sgd", "cost_per_port_day_sgd", "il_revenue_sgd", "deg_cost_per_port_day_sgd",
        "v2g_export_per_port_day_kwh", "v2g_efc_per_v2g_session", "peak_kw", "min_net_kw", "il_mw_mean",
        "unmet_kwh"]


def deg_label(c: float) -> str:
    return f"{c:.2f}"


def replay_lp(ep, scfg: ServiceConfig, cfg: EnvConfig):
    lp = solve_service_lp(ep, scfg)
    core = FleetCore(ep, cfg)
    while not core.done:
        t = core.t
        core.step_schedule(lp.charge[:, t], lp.il_kw[:, t], lp.discharge[:, t] if scfg.v2g else None)
    return core


def run_split(ctx, eps) -> tuple[pd.DataFrame, dict]:
    rows, timing = [], {}
    fc = PriceForecast(ctx.market, "profile7")

    def add(k, ep, name, core, wall=None):
        rows.append({"episode": k, "start": ep.start, "policy": name, **settle_episode(core)})
        if wall is not None:
            tm = timing.setdefault(name, {"wall_s": 0.0, "decisions": 0})
            tm["wall_s"] += wall
            tm["decisions"] += ep.n_steps

    for k, ep in enumerate(eps):
        add(k, ep, "B1_il", R.run(ep, R.Uncontrolled(), il_share=1.0))
        base = EnvConfig(deg_cost_sgd_per_kwh=BASE_DEG)
        add(k, ep, "LP_c", replay_lp(ep, ServiceConfig(interruptible_load=True), base))
        for c in LP_DEGS:
            cfg = replace(base, deg_cost_sgd_per_kwh=c)
            add(k, ep, f"LP_v2g_deg{deg_label(c)}",
                replay_lp(ep, ServiceConfig(interruptible_load=True, v2g=True, deg_cost_sgd_per_kwh=c), cfg))
        for name, v2g, c in [("MPC_c", False, BASE_DEG), *((f"MPC_v2g_deg{deg_label(c)}", True, c)
                                                          for c in MPC_DEGS)]:
            t0 = time.perf_counter()
            core = run_mpc(ep, RollingMPC(fc, "per_ev", v2g=v2g), replace(base, deg_cost_sgd_per_kwh=c))
            add(k, ep, name, core, time.perf_counter() - t0)
        print(f"  episode {k} {ep.start} done", flush=True)
    for tm in timing.values():
        tm["ms_per_decision"] = round(1000 * tm["wall_s"] / tm["decisions"], 2)
    return pd.DataFrame(rows), timing


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    t = df.groupby("policy", sort=False)[KPIS].mean()
    t["unmet_kwh"] = df.groupby("policy", sort=False)["unmet_kwh"].sum()
    t["v2g_value_vs_charge_only"] = pd.NA
    for name in t.index:
        ref = "MPC_c" if name.startswith("MPC_v2g") else "LP_c" if name.startswith("LP_v2g") else None
        if ref:
            t.loc[name, "v2g_value_vs_charge_only"] = (t.loc[ref, "net_cost_per_port_day_sgd"]
                                                       - t.loc[name, "net_cost_per_port_day_sgd"])
    # per V2G-capable session and per year: the scale a driver or a contract would see
    sessions = df.groupby("policy", sort=False)["v2g_sessions"].mean()
    t["v2g_sessions_per_week"] = sessions
    return t


def plot(summary: dict[str, pd.DataFrame], out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for (split, t), color in zip(summary.items(), SERIES, strict=False):
        lp = t.loc[[f"LP_v2g_deg{deg_label(c)}" for c in LP_DEGS]]
        mpc = t.loc[[f"MPC_v2g_deg{deg_label(c)}" for c in MPC_DEGS]]
        axes[0].plot(LP_DEGS, lp["v2g_value_vs_charge_only"].astype(float), "--o", color=color,
                     label=f"{split}: perfect LP")
        axes[0].plot(MPC_DEGS, mpc["v2g_value_vs_charge_only"].astype(float), "-s", color=color,
                     label=f"{split}: rolling MPC")
        axes[1].plot(LP_DEGS, lp["v2g_efc_per_v2g_session"], "--o", color=color)
        axes[1].plot(MPC_DEGS, mpc["v2g_efc_per_v2g_session"], "-s", color=color)
    axes[0].axhline(0, color=INK2, lw=0.8)
    axes[0].set(xlabel="Degradation cost (S$/kWh out of battery)", ylabel="V2G value (S$/port/day)",
                title="Net saving of V2G over charge only (both + IL)")
    axes[1].set(xlabel="Degradation cost (S$/kWh out of battery)", ylabel="Equivalent full cycles",
                title="Extra battery cycles per V2G-capable session")
    axes[0].legend(frameon=False, fontsize=8)
    for ax in axes:
        style_axes(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("reports/5_v2g"))
    ap.add_argument("--splits", nargs="+", default=["validation", "test"])
    ap.add_argument("--limit", type=int, default=None, help="episodes per split (smoke runs)")
    args = ap.parse_args()
    tab_dir, fig_dir = args.out / "tables", args.out / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    ctx = load_context()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src"], capture_output=True, text=True).stdout)
    meta = {"n_ports": N_PORTS, "episode_days": N_DAYS, "v2g_share_of_ac_sessions": V2G_SHARE,
            "scenario_seeds": SCENARIO, "mpc_forecast": "profile7", "mpc_control": "per_ev",
            "mpc_degs": MPC_DEGS, "lp_degs": LP_DEGS, "base_deg": BASE_DEG, "env": EnvConfig().__dict__,
            "commit": commit, "src_dirty": dirty, "episodes": {}, "timing": {}}
    summary = {}
    for split in args.splits:
        eps = fixed_episodes(ctx, split, N_PORTS, N_DAYS, scenario=SCENARIO, limit=args.limit,
                             v2g_share=V2G_SHARE)
        print(split, f"({len(eps)} episodes)", flush=True)
        meta["episodes"][split] = [str(ep.start) for ep in eps]
        df, meta["timing"][split] = run_split(ctx, eps)
        df.to_csv(tab_dir / f"v2g_{split}_episodes.csv", index=False)
        t = summarise(df)
        t.round(4).to_csv(tab_dir / f"v2g_{split}_summary.csv")
        summary[split] = t
        with pd.option_context("display.width", 220, "display.max_columns", 20):
            print(t.round(3), flush=True)
    (tab_dir / "v2g_check.json").write_text(json.dumps(meta, indent=2, default=str))
    plot(summary, fig_dir / "v2g_degradation.png")


if __name__ == "__main__":
    main()
