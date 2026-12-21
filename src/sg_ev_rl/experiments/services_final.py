"""Full-service scenario: every controller on the same validation and test episodes, with the KPIs of the brief.

Controllers (scheduling/service_control.py, rl/train_service.py):
    B1_uncontrolled, B2_rules, MPC_profile7 (+ a charge-only twin MPC_profile7_noV2G for the value of V2G),
    PPO_M1 / PPO_M2 / PPO_M3 / PPO_M3b (3 seeds each), LP_perfect (+ LP_perfect_noV2G)
KPIs (sim/service_env.settle_service): cost and its parts, service reliability, flexibility, battery use, driver
outcomes; plus decision time per step and training time. Test weeks are used for nothing but this table.

Run:  PYTHONPATH=src python -m sg_ev_rl.experiments.services_final --out reports/6_services
      PYTHONPATH=src python -m sg_ev_rl.experiments.services_final --out reports/6_services --methods PPO_M3b
"""
import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd
import yaml

from sg_ev_rl.forecast.prices import PriceForecast
from sg_ev_rl.market.paths import runs_dir
from sg_ev_rl.rl.common import load_context
from sg_ev_rl.rl.service_common import env_config, run_service_policy, service_episodes
from sg_ev_rl.scheduling.service_control import (
    FORECAST_COLS,
    ServiceMPC,
    b1_uncontrolled,
    b2_rules,
    lp_perfect,
    run_mpc,
)
from sg_ev_rl.sim.service_env import ServiceEnvConfig, settle_service

N_PORTS, N_DAYS = 300, 7
BASELINES = ("B1_uncontrolled", "B2_rules", "MPC_profile7", "MPC_profile7_noV2G", "LP_perfect", "LP_perfect_noV2G")
METHODS = {
    "PPO_M1": "ppo_services_m1",
    "PPO_M2": "ppo_services_m2",
    "PPO_M3": "ppo_services_m3",
    "PPO_M3b": "ppo_services_m3b",
}
EPISODE_ORDER = [*BASELINES, *METHODS]
ORDER = ["B1_uncontrolled", "B2_rules", "MPC_profile7_noV2G", "MPC_profile7", "PPO_M1", "PPO_M2", "PPO_M3", "PPO_M3b",
         "LP_perfect_noV2G", "LP_perfect"]
SHOW = ["net_cost_per_port_day_sgd", "energy_cost_per_port_day_sgd", "il_revenue_per_port_day_sgd",
        "reg_revenue_per_port_day_sgd", "dr_value_per_port_day_sgd", "peak_cost_per_port_day_sgd",
        "deg_cost_per_port_day_sgd", "nondelivery_per_port_day_sgd", "lost_sales_per_port_day_sgd",
        "il_reliability", "reg_reliability", "dr_reliability", "flex_kw", "il_mw", "reg_mw", "peak_kw",
        "cap_exceed_kwh_per_day", "v2g_export_per_port_day_kwh", "v2g_efc_per_v2g_session", "unmet_ontime_kwh",
        "unmet_early_kwh", "sessions_met_share"]


def parse_methods(methods) -> set[str] | None:
    if not methods:
        return None
    which = set(methods)
    unknown = which - set(EPISODE_ORDER)
    if unknown:
        raise ValueError(f"unknown controller(s): {sorted(unknown)}; expected subset of {EPISODE_ORDER}")
    return which


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def run_split(ctx, eps, cfg: ServiceEnvConfig, models: dict,
              which: set[str] | None = None) -> tuple[pd.DataFrame, dict]:
    rows, timing = [], {}

    def add(name, k, ep, kpis, wall, seed=pd.NA):
        rows.append({"episode": k, "start": ep.start, "policy": name, "seed": seed, **kpis})
        tm = timing.setdefault(name, {"wall_s": 0.0, "decisions": 0})
        tm["wall_s"] += wall
        tm["decisions"] += ep.n_steps

    need_mpc = which is None or bool({"MPC_profile7", "MPC_profile7_noV2G"} & which)
    fc = PriceForecast(ctx.market, "profile7", cols=FORECAST_COLS) if need_mpc else None
    no_v2g = replace(cfg, v2g=False)
    for k, ep in enumerate(eps):
        for name, fn in (("B1_uncontrolled", lambda ep=ep: b1_uncontrolled(ep, cfg)),
                         ("B2_rules", lambda ep=ep: b2_rules(ep, cfg)),
                         ("MPC_profile7", lambda ep=ep: run_mpc(ep, ServiceMPC(fc, cfg))),
                         ("MPC_profile7_noV2G", lambda ep=ep: run_mpc(ep, ServiceMPC(fc, no_v2g))),
                         ("LP_perfect", lambda ep=ep: lp_perfect(ep, cfg)[0]),
                         ("LP_perfect_noV2G", lambda ep=ep: lp_perfect(ep, no_v2g)[0])):
            if which is not None and name not in which:
                continue
            core, wall = timed(fn)
            add(name, k, ep, settle_service(core), wall)
        for label, (mcfg, seeds) in models.items():
            for s, m in seeds.items():
                kp, wall = timed(lambda m=m, ep=ep, mcfg=mcfg: run_service_policy(
                    lambda o: m.predict(o, deterministic=True)[0], ep, mcfg))
                add(label, k, ep, kp, wall, s)
        print(f"  episode {k} {ep.start} done", flush=True)
    for tm in timing.values():
        tm["ms_per_decision"] = round(1000 * tm["wall_s"] / tm["decisions"], 3)
    df = pd.DataFrame(rows)
    if "seed" in df.columns:
        df["seed"] = df["seed"].astype("Int64")
    return df, timing


def merge_episodes(existing: pd.DataFrame, new: pd.DataFrame, eps=None) -> pd.DataFrame:
    """Replace evaluated policies in an existing per-episode table without disturbing untouched controllers."""
    if eps is not None:
        expected = {k: str(ep.start) for k, ep in enumerate(eps)}
        got = {int(k): str(s) for k, s in existing[["episode", "start"]].drop_duplicates().itertuples(index=False)}
        if got != expected:
            raise ValueError(f"existing table episodes {sorted(got)} do not match evaluated {sorted(expected)}")
    ex = existing.copy()
    ex["seed"] = ex["seed"].astype("Int64")
    ex["start"] = ex["start"].astype(str)
    nw = new.copy()
    nw["seed"] = nw["seed"].astype("Int64")
    nw["start"] = nw["start"].astype(str)
    kept = ex[~ex["policy"].isin(set(nw["policy"].unique()))]
    cols = list(ex.columns) + [c for c in nw.columns if c not in ex.columns]
    merged = pd.concat([kept, nw], ignore_index=True).reindex(columns=cols)
    rank = {name: i for i, name in enumerate(EPISODE_ORDER)}
    merged = merged.assign(_p=merged["policy"].map(lambda p: rank.get(p, len(rank))))
    return (merged.sort_values(["episode", "_p", "seed"], kind="mergesort", na_position="first")
            .drop(columns="_p").reset_index(drop=True))


def merge_meta(prev: dict, cfg: ServiceEnvConfig, models: dict, train: dict, timing: dict, episodes: dict) -> dict:
    merged_models = {**prev.get("models", {}), **{k: sorted(v[1]) for k, v in models.items()}}
    merged_train = {**prev.get("train_minutes", {}), **train}
    merged_timing = {sp: dict(d) for sp, d in prev.get("timing", {}).items()}
    for sp, tm in timing.items():
        merged_timing.setdefault(sp, {}).update(tm)
    order_m = [*METHODS, *(k for k in merged_models if k not in METHODS)]
    order_t = [*METHODS, *(k for k in merged_train if k not in METHODS)]
    return {
        "env": cfg.__dict__,
        "models": {k: merged_models[k] for k in order_m if k in merged_models},
        "train_minutes": {k: merged_train[k] for k in order_t if k in merged_train},
        "timing": merged_timing,
        "episodes": {**prev.get("episodes", {}), **episodes},
    }


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Mean over episodes; PPO averaged over seeds, with the spread of the per-seed means of net cost."""
    per = df.groupby(["policy", "seed"], dropna=False)[SHOW].mean()
    t = per.groupby("policy").mean()
    t["net_seed_std"] = per.groupby("policy")["net_cost_per_port_day_sgd"].std(ddof=0).fillna(0.0)
    if "B1_uncontrolled" in t.index:
        b1 = t.loc["B1_uncontrolled", "net_cost_per_port_day_sgd"]
        t["saving_vs_b1_pct"] = 100 * (b1 - t["net_cost_per_port_day_sgd"]) / b1
    else:
        t["saving_vs_b1_pct"] = float("nan")
    return t.loc[[n for n in ORDER if n in t.index]]


def _load_ppo(path: Path):
    from stable_baselines3 import PPO

    return PPO.load(path, device="cpu")


def load_models(config_dir: Path, which: set[str] | None = None) -> dict:
    out = {}
    for label, stem in METHODS.items():
        if which is not None and label not in which:
            continue
        c = yaml.safe_load((config_dir / f"{stem}.yaml").read_text())
        seeds = {}
        for s in c["seeds"]:
            p = runs_dir("ppo") / f"{stem}_seed{s}" / "best_model.zip"
            if p.exists():
                seeds[s] = _load_ppo(p)
        if which is not None and len(seeds) < len(c["seeds"]):
            missing = [s for s in c["seeds"] if s not in seeds]
            raise FileNotFoundError(f"missing best_model.zip for {label} seed(s) {missing} in {runs_dir('ppo')}")
        if seeds:
            out[label] = (env_config(c["env"]), seeds)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("reports/6_services"))
    ap.add_argument("--configs", type=Path, default=Path("configs/rl"))
    ap.add_argument("--splits", nargs="+", default=["validation", "test"])
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first k episodes of each split")
    args = ap.parse_args()
    which = parse_methods(args.methods)
    tab = args.out / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    ctx = load_context()
    cfg = env_config()
    models = load_models(args.configs, which)
    train = {}
    for label, stem in METHODS.items():
        if which is not None and label not in which:
            continue
        mins = [json.loads(f.read_text())["train_minutes"]
                for f in sorted(runs_dir("ppo").glob(f"{stem}_seed*/train_summary.json"))]
        if mins:
            train[label] = mins
    check_path = tab / "services_check.json"
    prev = json.loads(check_path.read_text()) if which is not None and check_path.exists() else {}
    timing, episodes = {}, {}
    for split in args.splits:
        eps = service_episodes(ctx, split, N_PORTS, N_DAYS, limit=args.limit)
        episodes[split] = [str(ep.start) for ep in eps]
        print(split, len(eps), "episodes", flush=True)
        df, timing[split] = run_split(ctx, eps, cfg, models, which=which)
        ep_path = tab / f"services_{split}_episodes.csv"
        if which is not None and ep_path.exists():
            df = merge_episodes(pd.read_csv(ep_path, dtype={"seed": "Int64"}), df, eps=eps)
        df.to_csv(ep_path, index=False)
        t = summarise(df)
        t.round(4).to_csv(tab / f"services_{split}_summary.csv")
        with pd.option_context("display.width", 250, "display.max_columns", 40):
            print(t[["net_cost_per_port_day_sgd", "saving_vs_b1_pct", "net_seed_std", "unmet_ontime_kwh",
                     "dr_reliability", "peak_kw"]].round(3), flush=True)
    meta = merge_meta(prev, cfg, models, train, timing, episodes)
    check_path.write_text(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
