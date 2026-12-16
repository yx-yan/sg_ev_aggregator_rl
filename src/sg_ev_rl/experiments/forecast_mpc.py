"""Better price forecasts and a scenario MPC against the profile7 rolling MPC (charge only + IL, 300 ports).

Same episodes and controller interface as reports/4_final (aggregate action; FleetCore.step_energy). Variants:

    reference  profile7 (the MPC of the final report) and perfect prices (the ideal price reference)
    point      ewma (half-lives 2, 4, 8 days), profile7 / ewma with a level correction (tau 12 and 48 steps),
               the median and the mean of a quantile regression forecast
    scenario   expected cost over K = 4, 8, 16 USEP / reserve-price scenarios from the quantile forecast,
               first step shared (scheduling/scenario_mpc.py)

Splits and what they are used for:

    validation       2026 Q1, 12 weeks: the only data used to choose between variants (`select`)
    test             2026-04-01..09-03, 22 weeks: already revealed; reported, never used to choose
    real_validation  2026-09-04..10-25, 7 weeks: first use; the chosen variant and the references only

The quantile regression of each split is fitted on prices before the split starts (validation: 2025 only;
test: up to 2026-03-31; real: up to 2026-09-03) and cached under runs/forecast_mpc/.

Run (stages in order):
    PYTHONPATH=src python -m sg_ev_rl.experiments.forecast_mpc run --split validation
    PYTHONPATH=src python -m sg_ev_rl.experiments.forecast_mpc select
    PYTHONPATH=src python -m sg_ev_rl.experiments.forecast_mpc run --split test
    PYTHONPATH=src python -m sg_ev_rl.experiments.forecast_mpc run --split real_validation
    PYTHONPATH=src python -m sg_ev_rl.experiments.forecast_mpc timing
    PYTHONPATH=src python -m sg_ev_rl.experiments.forecast_mpc decompose   # diagnosis on the test weeks
"""
import argparse
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from sg_ev_rl.experiments.paired_ci import COST, paired
from sg_ev_rl.forecast.prices import PriceForecast
from sg_ev_rl.forecast.quantile import COLS, QuantileForecast, QuantilePoint, pinball
from sg_ev_rl.market.paths import runs_dir
from sg_ev_rl.market.splits import SPLITS
from sg_ev_rl.rl.common import baselines, fixed_episodes, load_context, rl_env_config
from sg_ev_rl.scheduling.mpc import RollingMPC, run_mpc
from sg_ev_rl.scheduling.scenario_mpc import ScenarioMPC
from sg_ev_rl.settlement.report import settle_episode

N_PORTS, N_DAYS = 300, 7
TZ = "Asia/Singapore"
REF, PERFECT = "B4_mpc_profile7_aggregate", "B4_mpc_perfect_aggregate"
SEED = 0
ERR_HORIZON, ERR_EVERY = 48, 6  # forecast error over the next 24 h, at every 6th step of the episodes
SPIKE_FACTOR = 2.0  # a USEP spike: at least this multiple of the trailing 7-day median known at the origin

# name -> (kind, params). "ref" ones are PriceForecast methods; names follow RollingMPC's `B4_mpc_<method>_aggregate`.
POINT = {
    "profile7": ("profile7", {}),
    "perfect": ("perfect", {}),
    "ewma_hl2": ("ewma", {"halflife_days": 2.0}),
    "ewma_hl4": ("ewma", {"halflife_days": 4.0}),
    "ewma_hl8": ("ewma", {"halflife_days": 8.0}),
    "profile7_level12": ("profile7_level", {"level_tau": 12.0}),
    "profile7_level48": ("profile7_level", {"level_tau": 48.0}),
    "ewma_hl4_level12": ("ewma_level", {"halflife_days": 4.0, "level_tau": 12.0}),
    "ewma_hl4_level48": ("ewma_level", {"halflife_days": 4.0, "level_tau": 48.0}),
}
QR = ("qr_median", "qr_mean")
SCEN_K = (4, 8, 16)
VARIANTS = [*POINT, *QR, *(f"scen{k}" for k in SCEN_K)]
REFERENCES = ("profile7", "perfect")


def policy_name(variant: str) -> str:
    return {"profile7": REF, "perfect": PERFECT}.get(variant, f"B4_mpc_{variant}_aggregate")


def fit_cache(ctx, split: str, out_dir: Path) -> QuantileForecast:
    """The quantile forecast for a split, fitted on prices before the split starts (cached)."""
    path = out_dir / f"qf_{split}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    start = pd.Timestamp(SPLITS[split][0]).tz_localize(TZ)
    t0 = time.perf_counter()
    qf = QuantileForecast(ctx.market, start).fit()
    qf.fit_seconds = time.perf_counter() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(qf))
    return qf


def controller(variant: str, market: pd.DataFrame, qf: QuantileForecast):
    if variant in POINT:
        method, kw = POINT[variant]
        return RollingMPC(PriceForecast(market, method, **kw))
    if variant in QR:
        return RollingMPC(QuantilePoint(qf, variant.split("_")[1]))
    return ScenarioMPC(qf, n_scenarios=int(variant[4:]), seed=SEED)


_W = {}


def _init(split: str, qf_dir: str):
    ctx = load_context()
    _W.update(ctx=ctx, eps=fixed_episodes(ctx, split, N_PORTS, N_DAYS), env=rl_env_config(),
              qf=fit_cache(ctx, split, Path(qf_dir)))


def _task(args):
    variant, k = args
    ctx, ep = _W["ctx"], _W["eps"][k]
    mpc = controller(variant, ctx.market, _W["qf"])
    t0 = time.perf_counter()
    core = run_mpc(ep, mpc, _W["env"])
    wall = time.perf_counter() - t0
    return {"episode": k, "start": ep.start, "policy": policy_name(variant), "seed": pd.NA, **settle_episode(core),
            "wall_s": wall, "decisions": ep.n_steps, "solves": mpc.stats.solves, "solve_s": mpc.stats.solve_s}


def forecast_errors(ctx, eps, qf: QuantileForecast, variants) -> pd.DataFrame:
    """MAE over steps 1..47 ahead, and the USEP spike hit rate, of each forecast at every 6th step of the episodes.

    Point variants are scored on their point forecast (qr_median: the median, qr_mean: the mean); the scenario
    variants share the quantile forecast, so they are scored with qr_median / qr_mean. Besides: pinball loss and
    80% interval coverage of the quantile forecast, and the spike hit rate when `q90 >= threshold` raises the alarm."""
    m = ctx.market.set_index("interval_start")
    truth = {c: m[c].to_numpy(float) for c in COLS}
    pos = {ts: i for i, ts in enumerate(m.index)}
    fcs = {v: (PriceForecast(ctx.market, POINT[v][0], **POINT[v][1]) if v in POINT else QuantilePoint(qf, v[3:]))
           for v in variants if v != "perfect" and (v in POINT or v in QR)}
    acc = {v: {c: [] for c in COLS} for v in fcs}
    spike = {v: [] for v in [*fcs, "qr_q90"]}
    pin = {c: [] for c in COLS}
    cover = {c: [] for c in COLS}
    for ep in eps:
        for t in range(0, ep.n_steps, ERR_EVERY):
            now = ep.timestamps[t]
            steps = pd.date_range(now, periods=ERR_HORIZON, freq="30min")
            n0 = pos[now]
            window = truth["usep_price"][n0 - 335:n0 + 1]
            thr = SPIKE_FACTOR * np.median(window)
            y = {c: truth[c][n0 + 1:n0 + ERR_HORIZON] for c in COLS}
            is_spike = y["usep_price"] >= thr
            for v, f in fcs.items():
                for c in COLS:
                    p = f.predict(c, now, steps)[1:]
                    acc[v][c].append(np.abs(p - y[c]))
                    if c == "usep_price" and is_spike.any():
                        spike[v].append(p[is_spike] >= thr)
            for c in COLS:
                q = qf.quantiles(c, now, steps)[1:]
                pin[c].append(pinball(y[c], q))
                cover[c].append(((y[c] >= q[:, 1]) & (y[c] <= q[:, 5])).mean())
                if c == "usep_price" and is_spike.any():
                    spike["qr_q90"].append(q[is_spike, 5] >= thr)
    rows = []
    for v in fcs:
        rows.append({"forecast": v, "mae_usep": np.mean(np.concatenate(acc[v]["usep_price"])),
                     "mae_conres": np.mean(np.concatenate(acc[v]["reserve_price_CONRESA"])),
                     "spike_hit_rate": np.mean(np.concatenate(spike[v])) if spike[v] else np.nan})
    rows.append({"forecast": "qr_q90_alarm", "spike_hit_rate": np.mean(np.concatenate(spike["qr_q90"]))})
    q_row = {"forecast": "qr_quantiles", "pinball_usep": np.mean(pin["usep_price"]),
             "pinball_conres": np.mean(pin["reserve_price_CONRESA"]),
             "coverage80_usep": np.mean(cover["usep_price"]),
             "coverage80_conres": np.mean(cover["reserve_price_CONRESA"])}
    return pd.DataFrame([*rows, q_row])


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Mean over weeks; gap to the perfect-price MPC, and the share of the profile7 gap that a variant closes."""
    per = df.groupby("policy")[COST].mean()
    ref, perfect = per[REF], per[PERFECT]
    t = pd.DataFrame({"net_per_port_day": per})
    t["gap_to_perfect"] = per - perfect
    t["gap_closed_pct"] = 100 * (ref - per) / (ref - perfect)
    t["unmet_kwh"] = df.groupby("policy")["unmet_kwh"].sum()
    return t.sort_values("net_per_port_day")


def paired_table(df: pd.DataFrame, policies) -> pd.DataFrame:
    rows = []
    for p in policies:
        for b in (REF, PERFECT):
            if p != b:
                rows.append(paired(df, p, b))
    return pd.DataFrame(rows)


def stage_run(args):
    out = args.out
    tab = out / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    qf_dir = runs_dir("forecast_mpc")
    ctx = load_context()
    eps = fixed_episodes(ctx, args.split, N_PORTS, N_DAYS)
    qf = fit_cache(ctx, args.split, qf_dir)
    variants = VARIANTS
    if args.split == "real_validation":
        chosen = json.loads((tab / "selected.json").read_text())["selected"]
        variants = list(dict.fromkeys([*REFERENCES, chosen]))
    elif args.split == "test" and args.only_selected:
        variants = list(dict.fromkeys([*REFERENCES, json.loads((tab / "selected.json").read_text())["selected"]]))
    tasks = [(v, k) for v in variants for k in range(len(eps))]
    tasks.sort(key=lambda a: -int(a[0][4:]) if a[0].startswith("scen") else 0)  # slowest first
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.split, str(qf_dir))) as pool:
        rows = list(pool.map(_task, tasks, chunksize=1))
    wall = time.perf_counter() - t0
    mpc = pd.DataFrame(rows)
    base = baselines(eps, p_grid=(0.9,))
    base = base[base["policy"].isin(["B1_il", "B2_p0.9_il", "LP_il_per_ev"])].assign(seed=pd.NA)
    df = pd.concat([base, mpc], ignore_index=True)
    df.to_csv(tab / f"fmpc_{args.split}_episodes.csv", index=False)
    summary = summarise(df)
    summary.round(4).to_csv(tab / f"fmpc_{args.split}_summary.csv")
    paired_table(df, [policy_name(v) for v in variants]).round(4).to_csv(
        tab / f"fmpc_{args.split}_paired.csv", index=False)
    err = forecast_errors(ctx, eps, qf, variants)
    err.round(4).to_csv(tab / f"fmpc_{args.split}_forecast_errors.csv", index=False)
    meta = {"split": args.split, "episodes": [str(ep.start) for ep in eps], "variants": variants, "seed": SEED,
            "qr_fit_seconds": getattr(qf, "fit_seconds", None), "qr_fit_end": str(qf.fit_end),
            "qr_rho_time": qf.rho_time, "qr_rho_cross": qf.rho_cross, "run_wall_s": wall, "workers": args.workers}
    (tab / f"fmpc_{args.split}_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.round(4))
        print(err.round(3))


def stage_select(args):
    tab = args.out / "tables"
    s = pd.read_csv(tab / "fmpc_validation_summary.csv", index_col=0)
    cands = s.drop(index=[PERFECT, "B1_il", "B2_p0.9_il", "LP_il_per_ev"], errors="ignore")
    best = cands["net_per_port_day"].idxmin()
    variant = next(v for v in VARIANTS if policy_name(v) == best)
    (tab / "selected.json").write_text(json.dumps(
        {"selected": variant, "policy": best,
         "rule": "lowest mean net cost on the 12 validation weeks, perfect excluded",
         "validation_net_per_port_day": float(cands.loc[best, "net_per_port_day"]),
         "validation_ranking": cands["net_per_port_day"].round(4).to_dict()}, indent=2))
    print(variant, cands["net_per_port_day"].round(4).to_dict())


def stage_timing(args):
    """Wall time per decision, serial and on an idle machine: the first two test weeks of every variant."""
    tab = args.out / "tables"
    ctx = load_context()
    eps = fixed_episodes(ctx, "test", N_PORTS, N_DAYS)[:2]
    qf = fit_cache(ctx, "test", runs_dir("forecast_mpc"))
    env = rl_env_config()
    rows = []
    for v in VARIANTS:
        wall = decisions = solves = 0
        solve_s = 0.0
        for ep in eps:
            mpc = controller(v, ctx.market, qf)
            t0 = time.perf_counter()
            run_mpc(ep, mpc, env)
            wall += time.perf_counter() - t0
            decisions += ep.n_steps
            solves += mpc.stats.solves
            solve_s += mpc.stats.solve_s
        rows.append({"variant": v, "ms_per_decision": 1000 * wall / decisions,
                     "ms_per_lp": 1000 * solve_s / max(solves, 1), "lp_solves": solves,
                     "share_lp_pct": 100 * solve_s / wall})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).round(3).to_csv(tab / "fmpc_timing.csv", index=False)


class MixedForecast:
    """One forecast per price column, to see which price's error costs how much (diagnosis only)."""

    def __init__(self, usep: PriceForecast, conres: PriceForecast):
        self.by_col = {"usep_price": usep, "reserve_price_CONRESA": conres}
        self.method = f"usep-{usep.method}+conres-{conres.method}"

    def predict(self, col, now, steps):
        return self.by_col[col].predict(col, now, steps)


DECOMPOSE = {"usep_perfect_conres_profile7": ("perfect", "profile7"),
             "usep_profile7_conres_perfect": ("profile7", "perfect")}


def _decompose_task(args):
    name, k = args
    ctx, ep = _W["ctx"], _W["eps"][k]
    u, c = DECOMPOSE[name]
    mpc = RollingMPC(MixedForecast(PriceForecast(ctx.market, u), PriceForecast(ctx.market, c)))
    core = run_mpc(ep, mpc, _W["env"])
    return {"episode": k, "start": ep.start, "policy": name, **settle_episode(core)}


def stage_decompose(args):
    """Which price's forecast error costs how much: perfect USEP with profile7 reserve price, and the reverse.
    Run on the test weeks (already revealed), as a diagnosis only."""
    tab = args.out / "tables"
    qf_dir = runs_dir("forecast_mpc")
    n = len(fixed_episodes(load_context(), "test", N_PORTS, N_DAYS))
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=("test", str(qf_dir))) as pool:
        rows = list(pool.map(_decompose_task, [(v, k) for v in DECOMPOSE for k in range(n)], chunksize=1))
    mix = pd.DataFrame(rows)
    ref = pd.read_csv(tab / "fmpc_test_episodes.csv")
    df = pd.concat([ref[ref["policy"].isin([REF, PERFECT])], mix], ignore_index=True)
    df["seed"] = pd.NA
    t = df.groupby("policy")[COST].mean().rename("net_per_port_day").to_frame()
    t["gap_to_perfect"] = t["net_per_port_day"] - t.loc[PERFECT, "net_per_port_day"]
    t.round(4).to_csv(tab / "fmpc_test_decompose.csv")
    paired_table(df, list(DECOMPOSE)).round(4).to_csv(tab / "fmpc_test_decompose_paired.csv", index=False)
    print(t.round(4))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("run")
    r.add_argument("--split", required=True, choices=["validation", "test", "real_validation"])
    r.add_argument("--workers", type=int, default=9)
    r.add_argument("--only-selected", action="store_true", help="test split: references and the selected variant only")
    sub.add_parser("select")
    sub.add_parser("timing")
    sub.add_parser("decompose").add_argument("--workers", type=int, default=9)
    for p in sub.choices.values():
        p.add_argument("--out", type=Path, default=Path("reports/8_forecast_mpc"))
    args = ap.parse_args()
    {"run": stage_run, "select": stage_select, "timing": stage_timing, "decompose": stage_decompose}[args.stage](args)


if __name__ == "__main__":
    main()
