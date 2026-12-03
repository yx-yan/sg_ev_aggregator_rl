"""Final evaluation for the dissertation: every controller on the same episodes of train, validation and test.

Frozen setting (reports/3_controllers): 300 public ports, 7-day episodes, smart charging + interruptible
load, copper plate.
  train_sample  8 fixed 2025 weeks (as in the PPO report)
  validation    the 12 fixed 2026 Q1 weeks (also used to pick PPO checkpoints, so slightly optimistic for PPO)
  test          every back-to-back week from 2026-04-01 to 2026-09-03; never used for any choice

Controllers: B1 uncontrolled (+IL), B2 price threshold p=0.9 + IL, B4 rolling MPC with the profile7 forecast
(aggregate action, same interface as PPO), PPO v2 (main) and v3 (scale-free prices + price randomisation,
ablation) with 3 seeds each, and two bounds: MPC with perfect prices (aggregate) and the per-EV LP.
Wall time per decision is recorded for the compute-cost KPI.

Run:  PYTHONPATH=src python -m sg_ev_rl.experiments.final --out reports/4_final
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import yaml
from stable_baselines3 import PPO

from sg_ev_rl.forecast.prices import PriceForecast
from sg_ev_rl.market.paths import runs_dir
from sg_ev_rl.rl.common import baselines, fixed_episodes, load_context, rl_env_config, run_policy
from sg_ev_rl.scheduling.mpc import RollingMPC, run_mpc
from sg_ev_rl.settlement.report import settle_episode

N_PORTS, N_DAYS, N_TRAIN_EPS = 300, 7, 8
PPO_RUNS = {"PPO_v2": "ppo_il_v2", "PPO_v3": "ppo_il_v3"}
MPCS = [("profile7", "aggregate"), ("perfect", "aggregate")]
ORDER = ["B1_uncontrolled", "B1_il", "B2_p0.9_il", "B4_mpc_profile7_aggregate", "PPO_v2", "PPO_v3",
         "B4_mpc_perfect_aggregate", "LP_il_per_ev"]
KPIS = {"net_per_port_day": "net_cost_per_port_day_sgd", "energy_per_port_day": "cost_per_port_day_sgd",
        "il_mw": "il_mw_mean", "peak_kw": "peak_kw", "avg_price": "avg_price_sgd_mwh"}


def load_ppo(config_dir: Path) -> dict:
    root = runs_dir("ppo")
    out = {}
    for label, stem in PPO_RUNS.items():
        cfg = yaml.safe_load((config_dir / f"{stem}.yaml").read_text())
        out[label] = {"env": rl_env_config(**cfg["env"]),
                      "models": {s: PPO.load(root / f"{stem}_seed{s}" / "best_model", device="cpu")
                                 for s in cfg["seeds"]}}
    return out


def run_split(ctx, eps, ppo) -> tuple[pd.DataFrame, dict]:
    base = baselines(eps, p_grid=(0.9,))
    base = base[base["policy"] != "LP_il_aggregate_llf"].assign(seed=pd.NA)
    rows, timing = [], {}
    env_cfg = rl_env_config()
    for method, control in MPCS:
        fc = PriceForecast(ctx.market, method)
        for k, ep in enumerate(eps):
            mpc = RollingMPC(fc, control)
            t0 = time.perf_counter()
            core = run_mpc(ep, mpc, env_cfg)
            tm = timing.setdefault(mpc.name, {"wall_s": 0.0, "decisions": 0})
            tm["wall_s"] += time.perf_counter() - t0
            tm["decisions"] += ep.n_steps
            rows.append({"episode": k, "start": ep.start, "policy": mpc.name, "seed": pd.NA,
                         **settle_episode(core)})
    for label, r in ppo.items():
        for s, m in r["models"].items():
            for k, ep in enumerate(eps):
                t0 = time.perf_counter()
                res = run_policy(lambda o, m=m: m.predict(o, deterministic=True)[0], ep, r["env"])
                tm = timing.setdefault(label, {"wall_s": 0.0, "decisions": 0})
                tm["wall_s"] += time.perf_counter() - t0
                tm["decisions"] += ep.n_steps
                rows.append({"episode": k, "start": ep.start, "policy": label, "seed": s, **res})
    for tm in timing.values():
        tm["ms_per_decision"] = round(1000 * tm["wall_s"] / tm["decisions"], 2)
    return pd.concat([base, pd.DataFrame(rows)], ignore_index=True), timing


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Mean over episodes; PPO rows averaged over seeds, with the seed spread (std of per-seed means)."""
    cols = list(KPIS.values())
    per = df.groupby(["policy", "seed"], dropna=False)[cols].mean().set_axis(list(KPIS), axis=1)
    t = per.groupby("policy").mean()
    t["net_seed_std"] = per.groupby("policy")["net_per_port_day"].std(ddof=0)
    b1 = t.loc["B1_uncontrolled", "net_per_port_day"]
    t["saving_vs_b1_pct"] = 100 * (b1 - t["net_per_port_day"]) / b1
    best_rule = t.loc[["B1_il", "B2_p0.9_il"], "net_per_port_day"].min()
    bound = t.loc["B4_mpc_perfect_aggregate", "net_per_port_day"]
    t["gap_closed_pct"] = 100 * (best_rule - t["net_per_port_day"]) / (best_rule - bound)
    t["unmet_kwh"] = df.groupby("policy")["unmet_kwh"].sum()
    return t.loc[[n for n in ORDER if n in t.index]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("reports/4_final"))
    ap.add_argument("--configs", type=Path, default=Path("configs/rl"))
    args = ap.parse_args()
    tab_dir = args.out / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)

    ctx = load_context()
    ppo = load_ppo(args.configs)
    splits = {"train_sample": fixed_episodes(ctx, "train", N_PORTS, N_DAYS, scenario="rl_train_check",
                                             limit=N_TRAIN_EPS),
              "validation": fixed_episodes(ctx, "validation", N_PORTS, N_DAYS),
              "test": fixed_episodes(ctx, "test", N_PORTS, N_DAYS)}
    meta = {"n_ports": N_PORTS, "episode_days": N_DAYS, "episodes": {}, "timing": {}}
    for name, eps in splits.items():
        meta["episodes"][name] = [str(ep.start) for ep in eps]
        df, meta["timing"][name] = run_split(ctx, eps, ppo)
        df.to_csv(tab_dir / f"final_{name}_episodes.csv", index=False)
        t = summarise(df)
        t.round(4).to_csv(tab_dir / f"final_{name}_summary.csv")
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(name, f"({len(eps)} episodes)")
            print(t.round(3), flush=True)
    (tab_dir / "final_check.json").write_text(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
