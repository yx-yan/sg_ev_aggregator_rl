"""Spike-robust MPC against the profile7 and qr_median rolling MPCs (charge only + IL, 300 ports; reports/11).

Same episodes, controller interface and cost accounting as reports/8_forecast_mpc (aggregate action, 7-day episodes).
Variants:

    reference  profile7, qr_median, perfect prices (upper bound); B1 + IL and B1 uncontrolled (rule baselines)
    ablation   scen8 (reports/8: 8 quantile scenarios, expected cost); the same with the spike overlay (lam = 0)
    cvar       scheduling/robust_mpc.CVaRMPC, K = 8: lam x alpha x spike-rate grid
    budget     scheduling/robust_mpc.BudgetMPC: gamma x upper-quantile grid

Splits: validation (2026 Q1) is the only data used to choose hyper-parameters (`select`, which freezes them in
tables/selected.json); test (2026-04-01..09-03) and real_validation (2026-09-04..10-25) run the references, the
ablations and the frozen choices only, and are never used to choose.

Besides the episode (week) costs, every run records the cost of each SGT calendar day, for the tail metrics:

    cvar5_day       mean net cost of the worst 5% of days (at least one day), S$/port/day
    spike_day_cost  mean net cost of spike days: days with a half-hour whose USEP is >= 3x the median of the
                    7 days up to that half-hour (the same days for every controller)

Run (stages in order, from the repository root):
    PYTHONPATH=src python -m sg_ev_rl.experiments.robust_mpc run --split validation
    PYTHONPATH=src python -m sg_ev_rl.experiments.robust_mpc select
    PYTHONPATH=src python -m sg_ev_rl.experiments.robust_mpc run --split test
    PYTHONPATH=src python -m sg_ev_rl.experiments.robust_mpc run --split real_validation
    PYTHONPATH=src python -m sg_ev_rl.experiments.robust_mpc timing
"""
import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from sg_ev_rl.experiments.forecast_mpc import N_DAYS, N_PORTS, PERFECT, REF, SEED, controller, fit_cache, policy_name
from sg_ev_rl.experiments.paired_ci import BLOCK, COST, N_BOOT, block_indices, paired
from sg_ev_rl.forecast.quantile import QuantileForecast
from sg_ev_rl.forecast.spike_scenarios import SpikePool, trailing_median
from sg_ev_rl.market.paths import runs_dir
from sg_ev_rl.rl.common import fixed_episodes, load_context, rl_env_config
from sg_ev_rl.scheduling import fleet_rules as R
from sg_ev_rl.scheduling.mpc import run_mpc
from sg_ev_rl.scheduling.robust_mpc import BudgetMPC, CVaRMPC, budget_tag, cvar_tag
from sg_ev_rl.settlement.report import settle_episode

QR_MEDIAN = policy_name("qr_median")
SCEN_REF = policy_name("scen8")
B1_IL, B1 = "B1_il", "B1_uncontrolled"
SPIKE_DAY_FACTOR = 3.0  # a spike half-hour: USEP >= this multiple of the trailing 7-day median
TAIL_SHARE = 0.05
K_SCEN = 8
STEPS_PER_DAY = 48

LAMS, ALPHAS, RATES = (0.3, 0.7), (0.5, 0.75), (1.0, 2.0)
GAMMAS, Q_HIS = (2.0, 4.0, 8.0, 16.0), ("q90", "q98")
CVAR_GRID = {f"cvar_{cvar_tag(lam, a, sp)}": {"lam": lam, "alpha": a, "rate_scale": sp}
             for lam, a, sp in product(LAMS, ALPHAS, RATES)}
BUDGET_GRID = {f"budget_{budget_tag(g, q)}": {"gamma": g, "q_hi": q} for g, q in product(GAMMAS, Q_HIS)}
ABLATION_CVAR = {f"cvar_{cvar_tag(0.0, 0.75, 1.0)}": {"lam": 0.0, "alpha": 0.75, "rate_scale": 1.0}}
REFERENCES = ("profile7", "perfect", "qr_median")
ABLATIONS = ("scen8", *ABLATION_CVAR)
FAMILIES = {"cvar": CVAR_GRID, "budget": BUDGET_GRID}
RULES = ("mean", "tail")  # selection rules, see stage_select


def _kind(variant: str) -> str:
    return variant.split("_")[0]


def make_controller(variant: str, market: pd.DataFrame, qf: QuantileForecast, pool: SpikePool):
    if variant in CVAR_GRID or variant in ABLATION_CVAR:
        return CVaRMPC(qf, pool, K_SCEN, seed=SEED, **{**CVAR_GRID, **ABLATION_CVAR}[variant])
    if variant in BUDGET_GRID:
        return BudgetMPC(qf, seed=SEED, **BUDGET_GRID[variant])
    return controller(variant, market, qf)


def variant_policy(variant: str) -> str:
    return f"B5_{variant}_aggregate" if _kind(variant) in FAMILIES or variant in ABLATION_CVAR else policy_name(variant)


# ------------------------------------------------------------------------------------------ daily accounting
def spike_flags(market: pd.DataFrame) -> pd.Series:
    """Per half-hour: USEP >= SPIKE_DAY_FACTOR x the median of the 7 days up to and including it."""
    y = market["usep_price"].to_numpy(float)
    med = trailing_median(y)
    flag = np.where(np.isnan(med), False, y >= SPIKE_DAY_FACTOR * np.where(np.isnan(med), np.inf, med))
    return pd.Series(flag, index=pd.DatetimeIndex(market["interval_start"]))


def daily_rows(core, ep, flags: pd.Series, policy: str, k: int) -> list[dict]:
    """Net cost per port of each SGT day of a finished run, with the spike steps of the day."""
    if ep.n_steps % STEPS_PER_DAY:
        raise ValueError("episodes must be whole days")
    log = core.log
    net = np.array(log.cost_sgd) - np.array(log.il_revenue_sgd) + np.array(log.deg_cost_sgd)
    energy = np.array(log.energy_kwh)
    e_min, e_max = np.array(log.e_min), np.array(log.e_max)  # forced / possible fleet energy of each step
    spike = flags.reindex(ep.timestamps).to_numpy(bool)
    days = ep.n_steps // STEPS_PER_DAY
    shape = (days, STEPS_PER_DAY)
    return [{"policy": policy, "episode": k, "day": d, "date": str(ep.timestamps[d * STEPS_PER_DAY].date()),
             "net_per_port": net.reshape(shape)[d].sum() / ep.n_ports,
             "energy_kwh": energy.reshape(shape)[d].sum(),
             "spike_steps": int(spike.reshape(shape)[d].sum()),
             "spike_energy_kwh": energy.reshape(shape)[d][spike.reshape(shape)[d]].sum(),
             "spike_emin_kwh": e_min.reshape(shape)[d][spike.reshape(shape)[d]].sum(),
             "spike_emax_kwh": e_max.reshape(shape)[d][spike.reshape(shape)[d]].sum()} for d in range(days)]


def tail_stats(cost: np.ndarray, spike_day: np.ndarray, share: float = TAIL_SHARE) -> dict:
    """cost, spike_day: (..., n_days). Mean, worst-`share` mean, spike-day mean, worst day, along the last axis."""
    n = cost.shape[-1]
    m = max(1, math.ceil(share * n))
    top = np.sort(cost, axis=-1)[..., n - m:]
    sd = spike_day.astype(float)
    return {"mean_day": cost.mean(axis=-1), "cvar5_day": top.mean(axis=-1), "worst_day": cost.max(axis=-1),
            "spike_day_cost": (cost * sd).sum(axis=-1) / np.maximum(sd.sum(axis=-1), 1)}


def day_matrix(daily: pd.DataFrame, policy: str, col: str = "net_per_port") -> np.ndarray:
    """(n_episodes, n_days) matrix of a column of the daily table for one policy."""
    d = daily[daily["policy"] == policy].sort_values(["episode", "day"])
    return d.pivot(index="episode", columns="day", values=col).to_numpy(float)


def tail_table(daily: pd.DataFrame) -> pd.DataFrame:
    """Tail statistics of every policy over all days of the split."""
    rows = []
    for p in daily["policy"].unique():
        cost = day_matrix(daily, p).ravel()
        flag = day_matrix(daily.assign(f=daily["spike_steps"] > 0), p, "f").ravel() > 0
        e = day_matrix(daily, p, "energy_kwh").sum()
        s = day_matrix(daily, p, "spike_energy_kwh").sum()
        emin, emax = day_matrix(daily, p, "spike_emin_kwh").sum(), day_matrix(daily, p, "spike_emax_kwh").sum()
        rows.append({"policy": p, **{k: float(v) for k, v in tail_stats(cost, flag).items()},
                     "spike_energy_share_pct": 100 * s / e if e else np.nan,
                     "spike_forced_share_pct": 100 * emin / emax if emax else np.nan,
                     "spike_dispatched_share_pct": 100 * s / emax if emax else np.nan, "n_days": cost.size,
                     "n_spike_days": int(flag.sum())})
    return pd.DataFrame(rows).set_index("policy")


def paired_tail(daily: pd.DataFrame, a: str, b: str, seed: int = 0) -> list[dict]:
    """Paired bootstrap of the tail statistics (a - b): weeks resampled in blocks of BLOCK, statistics recomputed
    on the resampled days of both controllers, N_BOOT draws."""
    ca, cb = day_matrix(daily, a), day_matrix(daily, b)
    flag = day_matrix(daily.assign(f=daily["spike_steps"] > 0), a, "f") > 0
    n = ca.shape[0]
    idx = block_indices(np.random.default_rng(seed), n, BLOCK, N_BOOT)
    rows = []
    full = {k: tail_stats(ca.ravel(), flag.ravel())[k] - tail_stats(cb.ravel(), flag.ravel())[k]
            for k in ("mean_day", "cvar5_day", "spike_day_cost")}
    sa = tail_stats(ca[idx].reshape(N_BOOT, -1), flag[idx].reshape(N_BOOT, -1))
    sb = tail_stats(cb[idx].reshape(N_BOOT, -1), flag[idx].reshape(N_BOOT, -1))
    for k in ("mean_day", "cvar5_day", "spike_day_cost"):
        d = sa[k] - sb[k]
        lo, hi = np.quantile(d, [0.025, 0.975])
        rows.append({"a": a, "b": b, "statistic": k, "diff": full[k], f"ci95_lo_block{BLOCK}": lo,
                     f"ci95_hi_block{BLOCK}": hi, f"p_a_not_better_block{BLOCK}": float((d >= 0).mean())})
    return rows


# --------------------------------------------------------------------------------------------- workers
_W = {}


def _init(split: str, qf_dir: str):
    ctx = load_context()
    qf = fit_cache(ctx, split, Path(qf_dir))
    _W.update(ctx=ctx, eps=fixed_episodes(ctx, split, N_PORTS, N_DAYS), env=rl_env_config(), qf=qf,
              pool=SpikePool.from_forecast(qf), flags=spike_flags(ctx.market))


def _task(args):
    variant, k = args
    ctx, ep, flags = _W["ctx"], _W["eps"][k], _W["flags"]
    if variant in (B1, B1_IL):
        t0 = time.perf_counter()
        core = R.run(ep, R.Uncontrolled(), _W["env"], il_share=0.0 if variant == B1 else 1.0)
        policy, solves, solve_s = variant, 0, 0.0
    else:
        mpc = make_controller(variant, ctx.market, _W["qf"], _W["pool"])
        t0 = time.perf_counter()
        core = run_mpc(ep, mpc, _W["env"])
        policy, solves, solve_s = variant_policy(variant), mpc.stats.solves, mpc.stats.solve_s
    wall = time.perf_counter() - t0
    row = {"episode": k, "start": ep.start, "policy": policy, "seed": pd.NA, **settle_episode(core), "wall_s": wall,
           "decisions": ep.n_steps, "solves": solves, "solve_s": solve_s}
    return row, daily_rows(core, ep, flags, policy, k)


def _cost(variant: str) -> int:
    """Rough run time rank, for scheduling the slowest first."""
    if variant in CVAR_GRID or variant in ABLATION_CVAR or variant == "scen8":
        return 2
    return 1 if variant.startswith("budget") else 0


def _selected(tab: Path) -> dict:
    return json.loads((tab / "selected.json").read_text())


def chosen_variants(tab: Path) -> list[str]:
    sel = _selected(tab)["selected"]
    return list(dict.fromkeys(v for fam in sel.values() for v in fam.values()))


def summarise(df: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    per = df.groupby("policy")[COST].mean()
    ref, perfect = per[REF], per[PERFECT]
    t = pd.DataFrame({"net_per_port_day": per})
    t["gap_to_perfect"] = per - perfect
    t["gap_closed_pct"] = 100 * (ref - per) / (ref - perfect)
    t["unmet_kwh"] = df.groupby("policy")["unmet_kwh"].sum()
    t = t.join(tail_table(daily).drop(columns="mean_day"))
    return t.sort_values("net_per_port_day")


def paired_tables(df: pd.DataFrame, daily: pd.DataFrame, policies) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, tail = [], []
    for p in policies:
        for b in (REF, QR_MEDIAN, PERFECT):
            if p != b and p in set(df["policy"]) and b in set(df["policy"]):
                rows.append(paired(df, p, b))
                tail += paired_tail(daily, p, b)
    return pd.DataFrame(rows), pd.DataFrame(tail)


def stage_run(args):
    tab = args.out / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    qf_dir = runs_dir("forecast_mpc")
    ctx = load_context()
    eps = fixed_episodes(ctx, args.split, N_PORTS, N_DAYS)
    fit_cache(ctx, args.split, qf_dir)  # fitted once here, read by the workers
    if args.split == "validation":
        variants = [*REFERENCES, *ABLATIONS, *CVAR_GRID, *BUDGET_GRID]
    else:
        variants = list(dict.fromkeys([*REFERENCES, *ABLATIONS, *chosen_variants(tab)]))
    if args.only:
        variants = [v for v in variants if v in args.only]
    rules = [B1, B1_IL]
    tasks = [(v, k) for v in [*rules, *variants] for k in range(len(eps))]
    tasks.sort(key=lambda a: -_cost(a[0]))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.split, str(qf_dir))) as pool:
        out = list(pool.map(_task, tasks, chunksize=1))
    wall = time.perf_counter() - t0
    df = pd.DataFrame([r for r, _ in out]).sort_values(["policy", "episode"]).reset_index(drop=True)
    daily = pd.DataFrame([d for _, ds in out for d in ds]).sort_values(["policy", "episode", "day"])
    df.to_csv(tab / f"rmpc_{args.split}_episodes.csv", index=False)
    daily.round(6).to_csv(tab / f"rmpc_{args.split}_daily.csv", index=False)
    summary = summarise(df, daily)
    summary.round(4).to_csv(tab / f"rmpc_{args.split}_summary.csv")
    pol = [variant_policy(v) for v in variants]
    pt, tt = paired_tables(df, daily, pol)
    pt.round(4).to_csv(tab / f"rmpc_{args.split}_paired.csv", index=False)
    tt.round(4).to_csv(tab / f"rmpc_{args.split}_tail_paired.csv", index=False)
    meta = {"split": args.split, "episodes": [str(ep.start) for ep in eps], "variants": variants, "seed": SEED,
            "k_scenarios": K_SCEN, "spike_day_factor": SPIKE_DAY_FACTOR, "tail_share": TAIL_SHARE,
            "run_wall_s": wall, "workers": args.workers}
    (tab / f"rmpc_{args.split}_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_rows", 100):
        print(summary.round(4))


def stage_select(args):
    """Freeze the hyper-parameters from the validation weeks only. Per family, two rules over the robust configurations
    (lam > 0 for cvar, gamma > 0 for budget; the lam = 0 ablation and the references are not candidates):
    `mean` = lowest mean net cost, `tail` = lowest mean cost of the worst 5% of days."""
    tab = args.out / "tables"
    path = tab / "rmpc_validation_summary.csv"
    s = pd.read_csv(path, index_col=0)
    chosen, ranking = {}, {}
    for fam, grid in FAMILIES.items():
        names = {variant_policy(v): v for v in grid}
        c = s.loc[[n for n in names if n in s.index]]
        chosen[fam] = {"mean": names[c["net_per_port_day"].idxmin()], "tail": names[c["cvar5_day"].idxmin()]}
        ranking[fam] = {names[n]: {"net_per_port_day": float(r.net_per_port_day), "cvar5_day": float(r.cvar5_day),
                                   "spike_day_cost": float(r.spike_day_cost)} for n, r in c.iterrows()}
    ref = {n: {"net_per_port_day": float(s.loc[n, "net_per_port_day"]), "cvar5_day": float(s.loc[n, "cvar5_day"])}
           for n in (REF, QR_MEDIAN, SCEN_REF, PERFECT) if n in s.index}
    out = {"selected": chosen,
           "rules": {"mean": "lowest mean net cost on the 12 validation weeks among robust configurations",
                     "tail": "lowest mean net cost of the worst 5% of the 84 validation days among them"},
           "validation_summary_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
           "validation_references": ref, "validation_ranking": ranking}
    (tab / "selected.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(chosen, indent=2))


def stage_timing(args):
    """Wall time per decision, serial: the first two test weeks, references and the frozen choices."""
    tab = args.out / "tables"
    ctx = load_context()
    eps = fixed_episodes(ctx, "test", N_PORTS, N_DAYS)[:2]
    qf = fit_cache(ctx, "test", runs_dir("forecast_mpc"))
    pool, env = SpikePool.from_forecast(qf), rl_env_config()
    rows = []
    for v in list(dict.fromkeys([*REFERENCES, "scen8", *chosen_variants(tab)])):
        wall = decisions = solves = 0
        solve_s = 0.0
        for ep in eps:
            mpc = make_controller(v, ctx.market, qf, pool)
            t0 = time.perf_counter()
            run_mpc(ep, mpc, env)
            wall += time.perf_counter() - t0
            decisions += ep.n_steps
            solves += mpc.stats.solves
            solve_s += mpc.stats.solve_s
        rows.append({"variant": v, "ms_per_decision": 1000 * wall / decisions,
                     "ms_per_lp": 1000 * solve_s / max(solves, 1), "lp_solves": solves})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).round(3).to_csv(tab / "rmpc_timing.csv", index=False)


def stage_split(args):
    """Where a controller's net cost comes from, per split: energy cost and IL revenue (S$/port/day), the average
    price paid, and how much of the spike-step energy of B1 + IL (every EV charges on arrival) it avoids."""
    tab = args.out / "tables"
    for split in ("validation", "test", "real_validation"):
        e = pd.read_csv(tab / f"rmpc_{split}_episodes.csv")
        d = pd.read_csv(tab / f"rmpc_{split}_daily.csv")
        days = (e.groupby("policy")["energy_kwh"].count() * N_DAYS).rename("days")
        g = e.groupby("policy")[["energy_kwh", "energy_cost_sgd", "il_revenue_sgd"]].sum().join(days)
        t = pd.DataFrame({"energy_cost_per_port_day": g["energy_cost_sgd"] / N_PORTS / g["days"],
                          "il_revenue_per_port_day": g["il_revenue_sgd"] / N_PORTS / g["days"],
                          "avg_price_sgd_mwh": g["energy_cost_sgd"] / g["energy_kwh"] * 1000,
                          "il_sgd_per_mwh_charged": g["il_revenue_sgd"] / g["energy_kwh"] * 1000})
        t["net_per_port_day"] = t["energy_cost_per_port_day"] - t["il_revenue_per_port_day"]
        sp = d.groupby("policy")[["spike_energy_kwh", "energy_kwh"]].sum()
        t["spike_step_energy_pct"] = 100 * sp["spike_energy_kwh"] / sp["energy_kwh"]
        t["spike_energy_avoided_vs_b1_pct"] = 100 * (1 - sp["spike_energy_kwh"] / sp.loc[B1_IL, "spike_energy_kwh"])
        t.round(4).to_csv(tab / f"rmpc_{split}_cost_split.csv")
        print(split)
        print(t.round(3).to_string())


def stage_md(args):
    """Markdown tables of a split for the report (printed; numbers come from the CSVs written by `run`)."""
    tab = args.out / "tables"
    s = pd.read_csv(tab / f"rmpc_{args.split}_summary.csv", index_col=0)
    p = pd.read_csv(tab / f"rmpc_{args.split}_paired.csv")
    t = pd.read_csv(tab / f"rmpc_{args.split}_tail_paired.csv")
    lo, hi = f"ci95_lo_block{BLOCK}", f"ci95_hi_block{BLOCK}"

    def ci(r):
        return f"[{r[lo]:+.3f}, {r[hi]:+.3f}]"

    def short(name):
        return name.removeprefix("B4_mpc_").removeprefix("B5_").removesuffix("_aggregate")

    print("| 控制器 | 净成本 | 与完全预知的差 | 最差 5% 天 | 尖峰天 | 尖峰半小时电量占比 % |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for n, r in s.iterrows():
        print(f"| {short(n)} | {r.net_per_port_day:.3f} | {r.gap_to_perfect:.3f} | {r.cvar5_day:.3f} | "
              f"{r.spike_day_cost:.3f} | {r.spike_energy_share_pct:.2f} |")
    for base in (REF, QR_MEDIAN):
        print(f"\n相对 {short(base)}（变体 − 基线，负为更便宜；3 周块 bootstrap 95% 区间）\n")
        print("| 变体 | 平均成本差 | 区间 | 更便宜的周 | Wilcoxon p | 最差 5% 天差 | 区间 | 尖峰天差 | 区间 |")
        print("| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | --- |")
        for _, r in p[p["b"] == base].iterrows():
            tt = t[(t["a"] == r["a"]) & (t["b"] == base)].set_index("statistic")
            wins = f"{round(r.a_cheaper_share * r.n_weeks)}/{r.n_weeks}"
            print(f"| {short(r['a'])} | {r.mean_diff:+.3f} | {ci(r)} | {wins} "
                  f"| {r.wilcoxon_p:.3f} | {tt.loc['cvar5_day', 'diff']:+.3f} | {ci(tt.loc['cvar5_day'])} "
                  f"| {tt.loc['spike_day_cost', 'diff']:+.3f} | {ci(tt.loc['spike_day_cost'])} |")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("run")
    r.add_argument("--split", required=True, choices=["validation", "test", "real_validation"])
    r.add_argument("--workers", type=int, default=9)
    r.add_argument("--only", nargs="*", help="restrict to these variants (debugging)")
    sub.add_parser("select")
    sub.add_parser("timing")
    sub.add_parser("split")
    sub.add_parser("md").add_argument("--split", required=True)
    for p in sub.choices.values():
        p.add_argument("--out", type=Path, default=Path("reports/11_robust_mpc"))
    args = ap.parse_args()
    {"run": stage_run, "select": stage_select, "timing": stage_timing, "md": stage_md,
                "split": stage_split}[args.stage](args)


if __name__ == "__main__":
    main()
