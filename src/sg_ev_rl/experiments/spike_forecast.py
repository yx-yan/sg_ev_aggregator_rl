"""Exogenous USEP spike forecasting + rolling/scenario MPC evaluation (300 ports, smart charging + IL).

Follows the exact episode definitions, split rules and metrics of `experiments/forecast_mpc.py`:

    references   profile7 (baseline), qr_median (best price-only forecast from reports/8_forecast_mpc),
                 qr_mean (price-only QR mean), and perfect (perfect-foresight reference)
    exogenous    exqr_median, exqr_mean (linear quantile regression with pre-`now` exogenous features),
                 spike_uplift_0p5 / 1 / 1p5 (exogenous QR median uplifted by logistic spike probability),
                 spike_scen8 (K = 8 two-stage scenario MPC with spike-tail scenarios)

Selection rule:
    validation       2026 Q1, 12 weeks: the ONLY split used to pick the best exogenous/spike variant
    test             2026-04-01..09-03, 22 weeks: reported only, never used to select or tune
    real_validation  2026-09-04..10-25, 7 weeks: run ONCE on [profile7, qr_median, chosen, perfect]

Run (stages in order):
    PYTHONPATH=src python -m sg_ev_rl.experiments.spike_forecast audit
    PYTHONPATH=src python -m sg_ev_rl.experiments.spike_forecast run --split validation
    PYTHONPATH=src python -m sg_ev_rl.experiments.spike_forecast select
    PYTHONPATH=src python -m sg_ev_rl.experiments.spike_forecast run --split test
    PYTHONPATH=src python -m sg_ev_rl.experiments.spike_forecast run --split real_validation
    PYTHONPATH=src python -m sg_ev_rl.experiments.spike_forecast timing
"""
import argparse
import hashlib
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sg_ev_rl.experiments.paired_ci import COST, paired
from sg_ev_rl.forecast.prices import PriceForecast
from sg_ev_rl.forecast.quantile import COLS, QuantileForecast, QuantilePoint, pinball
from sg_ev_rl.forecast.spike import (
    SPIKE_FACTOR,
    CausalExogenousTable,
    ExogenousPoint,
    ExogenousQuantileForecast,
    SpikeClassifier,
    SpikeScenarioForecast,
    SpikeUpliftForecast,
)
from sg_ev_rl.market.paths import market_table_path, runs_dir
from sg_ev_rl.market.splits import SPLITS
from sg_ev_rl.rl.common import baselines, fixed_episodes, load_context, rl_env_config
from sg_ev_rl.scheduling.mpc import RollingMPC, run_mpc
from sg_ev_rl.scheduling.scenario_mpc import ScenarioMPC
from sg_ev_rl.settlement.report import settle_episode

N_PORTS, N_DAYS = 300, 7
TZ = "Asia/Singapore"
REF = "B4_mpc_profile7_aggregate"
QR_MED = "B4_mpc_qr_median_aggregate"
PERFECT = "B4_mpc_perfect_aggregate"
SEED = 0
ERR_HORIZON, ERR_EVERY = 48, 6
ALARM_THRESHOLDS = (0.15, 0.20, 0.30, 0.50)

PRICE_REFERENCES = ("profile7", "perfect", "qr_median", "qr_mean")
CANDIDATES = (
    "exqr_median",
    "exqr_mean",
    "spike_uplift_0p5",
    "spike_uplift_1",
    "spike_uplift_1p5",
    "spike_scen8",
)
VARIANTS = (*PRICE_REFERENCES, *CANDIDATES)
UPLIFT_ALPHA = {"spike_uplift_0p5": 0.5, "spike_uplift_1": 1.0, "spike_uplift_1p5": 1.5}


def policy_name(variant: str) -> str:
    return {"profile7": REF, "perfect": PERFECT}.get(variant, f"B4_mpc_{variant}_aggregate")


@dataclass
class SplitModels:
    qf_price: QuantileForecast
    qf_exog: ExogenousQuantileForecast
    clf_price: SpikeClassifier
    clf_exog: SpikeClassifier
    fit_seconds: dict[str, float]


def fit_cache(ctx, split: str, out_dir: Path) -> SplitModels:
    """Fit (or load cached) price-only and exogenous models strictly on data before `split` starts."""
    path = out_dir / f"models_{split}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    start = pd.Timestamp(SPLITS[split][0]).tz_localize(TZ)
    sec = {}
    t0 = time.perf_counter()
    qf_price = QuantileForecast(ctx.market, start, seed=SEED).fit()
    sec["qf_price"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    table = CausalExogenousTable(ctx.market)
    qf_exog = ExogenousQuantileForecast(ctx.market, start, seed=SEED, table=table).fit()
    sec["qf_exog"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    clf_price = SpikeClassifier(ctx.market, start, exogenous=False, seed=SEED).fit()
    sec["clf_price"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    clf_exog = SpikeClassifier(ctx.market, start, exogenous=True, seed=SEED, table=table).fit()
    sec["clf_exog"] = time.perf_counter() - t0

    bundle = SplitModels(qf_price=qf_price, qf_exog=qf_exog, clf_price=clf_price, clf_exog=clf_exog, fit_seconds=sec)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(bundle))
    return bundle


def point_forecast(variant: str, market: pd.DataFrame, models: SplitModels):
    if variant in ("profile7", "perfect"):
        return PriceForecast(market, variant)
    if variant in ("qr_median", "qr_mean"):
        return QuantilePoint(models.qf_price, variant.split("_")[1])
    if variant in ("exqr_median", "exqr_mean"):
        return ExogenousPoint(models.qf_exog, variant.split("_")[1])
    if variant in UPLIFT_ALPHA:
        return SpikeUpliftForecast(models.qf_exog, models.clf_exog, alpha=UPLIFT_ALPHA[variant])
    raise ValueError(f"not a point forecast variant: {variant!r}")


def controller(variant: str, market: pd.DataFrame, models: SplitModels):
    if variant == "spike_scen8":
        mpc = ScenarioMPC(SpikeScenarioForecast(models.qf_exog, models.clf_exog), n_scenarios=8, seed=SEED)
        mpc.name = policy_name(variant)
        return mpc
    return RollingMPC(point_forecast(variant, market, models))


_W = {}


def _init(split: str, model_dir: str):
    ctx = load_context()
    _W.update(
        ctx=ctx,
        eps=fixed_episodes(ctx, split, N_PORTS, N_DAYS),
        env=rl_env_config(),
        models=fit_cache(ctx, split, Path(model_dir)),
    )


def _task(args):
    variant, k = args
    ctx, ep = _W["ctx"], _W["eps"][k]
    mpc = controller(variant, ctx.market, _W["models"])
    t0 = time.perf_counter()
    core = run_mpc(ep, mpc, _W["env"])
    wall = time.perf_counter() - t0
    return {
        "episode": k,
        "start": ep.start,
        "policy": policy_name(variant),
        "seed": pd.NA,
        **settle_episode(core),
        "wall_s": wall,
        "decisions": ep.n_steps,
        "solves": mpc.stats.solves,
        "solve_s": mpc.stats.solve_s,
    }


def _roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    n1 = float(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(y), dtype=float)
    # Average tied ranks so constant predictions score 0.5 exactly.
    sp = p[order]
    i = 0
    while i < len(sp):
        j = i + 1
        while j < len(sp) and sp[j] == sp[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    n1 = float(y.sum())
    if n1 == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    pos_idx = np.flatnonzero(ys == 1)
    return float(np.sum(tp[pos_idx] / (pos_idx + 1)) / n1)


def _alarm_stats(is_spike: np.ndarray, alarm: np.ndarray) -> dict[str, float]:
    hit = float(alarm[is_spike].mean()) if is_spike.any() else float("nan")
    far = float(alarm[~is_spike].mean()) if (~is_spike).any() else float("nan")
    fdr = float((~is_spike[alarm]).mean()) if alarm.any() else float("nan")
    return {"spike_hit_rate": hit, "spike_false_alarm_rate": far, "spike_fdr": fdr}


def forecast_errors(ctx, eps, models: SplitModels, variants) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Point/quantile forecast errors and dedicated spike-classifier metrics over steps 1..47 ahead."""
    m = ctx.market.set_index("interval_start")
    truth = {c: m[c].to_numpy(float) for c in COLS}
    pos = {ts: i for i, ts in enumerate(m.index)}
    point_vars = [v for v in variants if v not in ("perfect", "spike_scen8")]
    fcs = {v: point_forecast(v, ctx.market, models) for v in point_vars}

    acc = {v: {c: [] for c in COLS} for v in fcs}
    pred_usep = {v: [] for v in fcs}
    q90_alarms = {"qr_q90_alarm": [], "exqr_q90_alarm": []}
    probs = {"clf_price": [], "clf_exog": []}
    y_spikes, thrs = [], []
    pin = {k: {c: [] for c in COLS} for k in ("qr", "exqr")}
    cover = {k: {c: [] for c in COLS} for k in ("qr", "exqr")}

    for ep in eps:
        for t in range(0, ep.n_steps, ERR_EVERY):
            now = ep.timestamps[t]
            steps = pd.date_range(now, periods=ERR_HORIZON, freq="30min")
            n0 = pos[now]
            thr = SPIKE_FACTOR * float(np.median(truth["usep_price"][n0 - 335 : n0 + 1]))
            y = {c: truth[c][n0 + 1 : n0 + ERR_HORIZON] for c in COLS}
            y_spikes.append(y["usep_price"] >= thr)
            thrs.append(np.full(ERR_HORIZON - 1, thr))

            for v, f in fcs.items():
                for c in COLS:
                    p = f.predict(c, now, steps)[1:]
                    acc[v][c].append(np.abs(p - y[c]))
                    if c == "usep_price":
                        pred_usep[v].append(p)

            for tag, qf, alarm_key in (
                ("qr", models.qf_price, "qr_q90_alarm"),
                ("exqr", models.qf_exog, "exqr_q90_alarm"),
            ):
                for c in COLS:
                    q = qf.quantiles(c, now, steps)[1:]
                    pin[tag][c].append(pinball(y[c], q))
                    cover[tag][c].append(((y[c] >= q[:, 1]) & (y[c] <= q[:, 5])).mean())
                    if c == "usep_price":
                        q90_alarms[alarm_key].append(q[:, 5] >= thr)

            probs["clf_price"].append(models.clf_price.predict_proba(now, steps)[1:])
            probs["clf_exog"].append(models.clf_exog.predict_proba(now, steps)[1:])

    is_sp = np.concatenate(y_spikes)
    thr_all = np.concatenate(thrs)
    rows = []
    for v in fcs:
        pu = np.concatenate(pred_usep[v])
        rows.append({
            "forecast": v,
            "mae_usep": float(np.mean(np.concatenate(acc[v]["usep_price"]))),
            "mae_conres": float(np.mean(np.concatenate(acc[v]["reserve_price_CONRESA"]))),
            **_alarm_stats(is_sp, pu >= thr_all),
        })
    for alarm_key, arrs in q90_alarms.items():
        rows.append({"forecast": alarm_key, **_alarm_stats(is_sp, np.concatenate(arrs))})
    for tag in ("qr", "exqr"):
        rows.append({
            "forecast": f"{tag}_quantiles",
            "pinball_usep": float(np.mean(pin[tag]["usep_price"])),
            "pinball_conres": float(np.mean(pin[tag]["reserve_price_CONRESA"])),
            "coverage80_usep": float(np.mean(cover[tag]["usep_price"])),
            "coverage80_conres": float(np.mean(cover[tag]["reserve_price_CONRESA"])),
        })

    clf_rows = []
    y_bin = is_sp.astype(float)
    for cname, parr in probs.items():
        pr = np.concatenate(parr)
        base_info = {
            "classifier": cname,
            "spike_base_rate": float(y_bin.mean()),
            "roc_auc": _roc_auc(y_bin, pr),
            "pr_auc": _pr_auc(y_bin, pr),
            "brier": float(np.mean((pr - y_bin) ** 2)),
        }
        for pt in ALARM_THRESHOLDS:
            clf_rows.append({**base_info, "prob_threshold": pt, **_alarm_stats(is_sp, pr >= pt)})

    return pd.DataFrame(rows), pd.DataFrame(clf_rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    per = df.groupby("policy")[COST].mean()
    ref, perfect = per[REF], per[PERFECT]
    qr = per.get(QR_MED, np.nan)
    t = pd.DataFrame({"net_per_port_day": per})
    t["gap_to_perfect"] = per - perfect
    t["gap_closed_pct"] = 100 * (ref - per) / (ref - perfect)
    t["diff_vs_profile7"] = per - ref
    t["diff_vs_qr_median"] = per - qr
    t["unmet_kwh"] = df.groupby("policy")["unmet_kwh"].sum()
    return t.sort_values("net_per_port_day")


def paired_table(df: pd.DataFrame, policies) -> pd.DataFrame:
    present = set(df["policy"].unique())
    benchmarks = [b for b in (REF, QR_MED, PERFECT) if b in present]
    rows = []
    for p in policies:
        for b in benchmarks:
            if p != b and p in present:
                rows.append(paired(df, p, b))
    return pd.DataFrame(rows)


def stage_audit(args):
    """Write a machine-readable audit table of all 41 columns in market_halfhourly.parquet."""
    tab = args.out / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    p = market_table_path()
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    raw = pd.read_parquet(p)

    dpr_lag = "t - 5 min (real-time DPR); D+6BD final CSV"
    d10_lag = "D + 10 business days (ex-post settlement)"
    ema_lag = "Weekly ex-post XLS (1-8 days lag); end-of-period metered"
    rules = {
        "timestamp": (
            "time_grid", "yes_all_steps", "0 (deterministic)",
            "Period-ending SGT timestamp (date + period*30min)", "used_grid",
        ),
        "date": ("time_grid", "yes_all_steps", "0 (deterministic)", "SGT trading date", "used_grid"),
        "period": (
            "time_grid", "yes_all_steps", "0 (deterministic)",
            "Half-hourly trading period 1..48", "used_grid",
        ),
        "day_of_week": (
            "calendar", "yes_all_steps", "0 (deterministic)",
            "0=Mon..6=Sun of trading date", "used_calendar",
        ),
        "is_weekend": ("calendar", "yes_all_steps", "0 (deterministic)", "Saturday/Sunday indicator", "used_calendar"),
        "hour_of_day": ("calendar", "yes_all_steps", "0 (deterministic)", "Hour of period end", "redundant_with_slot"),
        "usep_price": (
            "emc_dpr_usep", "le_now_only", dpr_lag,
            "Uniform Singapore Energy Price ($/MWh)", "used_le_now",
        ),
        "lcp_price": (
            "emc_dpr_usep", "le_now_only", dpr_lag,
            "Load Curtailment Price for DR ($/MWh)", "collinear_with_tcl",
        ),
        "demand_mw": (
            "emc_dpr_usep", "le_now_only", dpr_lag,
            "Net market clearing demand excl. embedded solar (MW)", "used_le_now",
        ),
        "solar_mw": (
            "emc_dpr_usep", "le_now_only", dpr_lag,
            "PSO solar output/forecast in DPR (MW)", "used_le_now",
        ),
        "tcl_mw": (
            "emc_dpr_usep", "le_now_only", dpr_lag,
            "Total Curtailed Load scheduled in DR (MW)", "used_le_now",
        ),
        "rusep_price": (
            "emc_dpr_usep", "le_now_only", dpr_lag,
            "Reference uncapped USEP under TPC ($/MWh); 10 NaNs", "excluded_sparse_nans",
        ),
        "demand_gross_mw": (
            "derived_dpr", "le_now_only", "t - 5 min (demand_mw + solar_mw)",
            "Gross market demand = demand_mw + solar_mw (MW)", "spanned_by_demand_and_solar",
        ),
        "regulation_price": (
            "emc_dpr_mfp", "le_now_only", dpr_lag,
            "Market regulation price MFP ($/MWh)", "excluded_noisy_in_2025_cv",
        ),
        "regulation_ref_price": (
            "emc_dpr_mfp", "no_missing_history", "Published only from 2026-06-23 19:00",
            "Uncapped reference regulation price ($/MWh); 81% NaN", "excluded_missing_before_2026_06",
        ),
        "reserve_price_CONRESA": (
            "emc_dpr_mrp", "le_now_only", dpr_lag,
            "Contingency reserve group A price ($/MWh)", "used_le_now",
        ),
        "nodal_price_mean": (
            "emc_dpr_mep", "le_now_only", dpr_lag,
            "Mean generator nodal energy price ($/MWh)", "collinear_with_usep",
        ),
        "nodal_price_min": (
            "emc_dpr_mep", "le_now_only", dpr_lag,
            "Min generator nodal energy price ($/MWh)", "excluded_noisy_in_2025_cv",
        ),
        "nodal_price_max": (
            "emc_dpr_mep", "le_now_only", dpr_lag,
            "Max generator nodal energy price ($/MWh)", "excluded_noisy_in_2025_cv",
        ),
        "wep_price": (
            "emc_settlement_wep", "no_ex_post_d10", d10_lag,
            "Wholesale Electricity Price incl. metered uplift ($/MWh)", "forbidden_at_now",
        ),
        "afp_price": (
            "emc_settlement_wep", "no_ex_post_d10", d10_lag,
            "Allocated Regulation Price ($/MWh)", "forbidden_at_now",
        ),
        "heur_price": (
            "emc_settlement_wep", "no_ex_post_d10", d10_lag,
            "Hourly Energy Uplift Rebate/Charge ($/MWh)", "forbidden_at_now",
        ),
        "nem_demand_actual_mw": (
            "ema_weekly_xls", "no_ex_post_weekly", ema_lag,
            "Actual demand met by GRFs (MW)", "forbidden_at_now",
        ),
        "nem_demand_forecast_mw": (
            "ema_weekly_xls", "no_ex_post_weekly", "DPR t-5min forecast archived in EMA weekly ex-post XLS",
            "Dispatch-run GRF demand forecast (MAE 42.4 MW vs actual; NOT day-ahead)",
            "forbidden_gt_now_and_weekly_lag",
        ),
        "system_demand_actual_mw": (
            "ema_weekly_xls", "no_ex_post_weekly", ema_lag,
            "Total Singapore demand incl. embedded generation (MW)", "forbidden_at_now",
        ),
    }
    for g, mult in (("B", 0.85), ("C", 0.75), ("D", 0.60), ("E", 0.25)):
        rules[f"reserve_price_CONRES{g}"] = (
            "emc_dpr_mrp", "le_now_only", "t - 5 min (real-time DPR)",
            f"Contingency reserve group {g} (= {mult} * CONRESA)", "redundant_multiple_of_CONRESA",
        )
    rules["reserve_price_PRIRESA"] = (
        "emc_dpr_mrp", "le_now_only", "t - 5 min (real-time DPR); D+6BD final CSV",
        "Primary reserve group A price ($/MWh)", "excluded_regime_drift_vs_CONRESA",
    )
    for g, mult in (("B", 0.85), ("C", 0.75), ("D", 0.60), ("E", 0.25)):
        rules[f"reserve_price_PRIRES{g}"] = (
            "emc_dpr_mrp", "le_now_only", "t - 5 min (real-time DPR)",
            f"Primary reserve group {g} (= {mult} * PRIRESA)", "redundant_multiple_of_PRIRESA",
        )
    for c in raw.columns:
        if c.startswith("gen_"):
            rules[c] = (
                "emc_metered_mg", "no_ex_post_d10", "D + 10 business days (~2 weeks lag; revenue-metered MWh)",
                f"Metered net generation injection: {c} (MWh/half-hour)", "forbidden_at_now",
            )

    audit_rows = []
    for c in raw.columns:
        src, avail, lag, desc, decision = rules[c]
        s = raw[c]
        audit_rows.append({
            "column": c,
            "dtype": str(s.dtype),
            "non_null": int(s.notna().sum()),
            "missing": int(s.isna().sum()),
            "source_feed": src,
            "legal_at_now": avail,
            "publication_lag": lag,
            "decision_in_model": decision,
            "description": desc,
        })
    out_df = pd.DataFrame(audit_rows)
    out_df.to_csv(tab / "market_column_audit.csv", index=False)
    nem_err = (raw["nem_demand_forecast_mw"] - raw["nem_demand_actual_mw"]).abs()
    nem_gross_corr = float(raw["nem_demand_forecast_mw"].corr(raw["demand_gross_mw"]))
    (tab / "market_audit_meta.json").write_text(json.dumps({
        "market_parquet": str(p),
        "sha256": sha,
        "rows": len(raw),
        "n_columns": raw.shape[1],
        "nem_forecast_vs_actual_mae_mw": round(float(nem_err.mean()), 2),
        "nem_forecast_vs_actual_mape_pct": round(float((nem_err / raw["nem_demand_actual_mw"]).mean() * 100), 3),
        "nem_forecast_vs_demand_gross_corr": round(nem_gross_corr, 4),
    }, indent=2))
    print(f"Audited {len(out_df)} columns (SHA-256 {sha[:16]}...)")


def stage_run(args):
    tab = args.out / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    model_dir = runs_dir("spike_forecast")
    ctx = load_context()
    eps = fixed_episodes(ctx, args.split, N_PORTS, N_DAYS)
    models = fit_cache(ctx, args.split, model_dir)
    variants = list(VARIANTS)
    if args.split == "real_validation":
        chosen = json.loads((tab / "selected.json").read_text())["selected"]
        variants = list(dict.fromkeys(["profile7", "perfect", "qr_median", chosen]))
    elif args.split == "test" and args.only_selected:
        chosen = json.loads((tab / "selected.json").read_text())["selected"]
        variants = list(dict.fromkeys(["profile7", "perfect", "qr_median", chosen]))

    tasks = [(v, k) for v in variants for k in range(len(eps))]
    tasks.sort(key=lambda a: -1 if a[0] == "spike_scen8" else 0)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.split, str(model_dir))) as pool:
        rows = list(pool.map(_task, tasks, chunksize=1))
    wall = time.perf_counter() - t0

    mpc = pd.DataFrame(rows)
    base = baselines(eps, p_grid=(0.9,))
    base = base[base["policy"].isin(["B1_il", "B2_p0.9_il", "LP_il_per_ev"])].assign(seed=pd.NA)
    df = pd.concat([base, mpc], ignore_index=True)
    df.to_csv(tab / f"spike_{args.split}_episodes.csv", index=False)

    summary = summarise(df)
    summary.round(4).to_csv(tab / f"spike_{args.split}_summary.csv")
    paired_table(df, [policy_name(v) for v in variants]).round(4).to_csv(
        tab / f"spike_{args.split}_paired.csv", index=False
    )
    err, clf_err = forecast_errors(ctx, eps, models, variants)
    err.round(4).to_csv(tab / f"spike_{args.split}_forecast_errors.csv", index=False)
    clf_err.round(4).to_csv(tab / f"spike_{args.split}_classifier_metrics.csv", index=False)

    meta = {
        "split": args.split,
        "episodes": [str(ep.start) for ep in eps],
        "variants": variants,
        "seed": SEED,
        "fit_end": str(models.qf_exog.fit_end),
        "fit_seconds": models.fit_seconds,
        "exqr_rho_time": models.qf_exog.rho_time,
        "exqr_rho_cross": models.qf_exog.rho_cross,
        "clf_exog_spike_ratio": models.clf_exog.spike_ratio.round(4).tolist(),
        "clf_exog_spike_p90_ratio": models.clf_exog.spike_p90_ratio.round(4).tolist(),
        "run_wall_s": wall,
        "workers": args.workers,
    }
    (tab / f"spike_{args.split}_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.round(4))
        print(err.round(4))
        print(clf_err.round(4))


def stage_select(args):
    """Select the single best exogenous/spike variant on the 12 validation weeks (2026 Q1) only."""
    tab = args.out / "tables"
    s = pd.read_csv(tab / "spike_validation_summary.csv", index_col=0)
    cand_policies = [policy_name(v) for v in CANDIDATES]
    cands = s.loc[s.index.intersection(cand_policies)]
    best = cands["net_per_port_day"].idxmin()
    variant = next(v for v in CANDIDATES if policy_name(v) == best)
    all_non_oracle = s.drop(index=[PERFECT, "B1_il", "B2_p0.9_il", "LP_il_per_ev"], errors="ignore")
    overall_best = all_non_oracle["net_per_port_day"].idxmin()
    payload = {
        "selected": variant,
        "policy": best,
        "overall_validation_best_policy": overall_best,
        "beats_qr_median_on_validation": bool(
            s.loc[best, "net_per_port_day"] < s.loc[QR_MED, "net_per_port_day"]
        ),
        "rule": "lowest mean net cost among exogenous/spike candidates on the 12 validation weeks (2026 Q1)",
        "validation_net_per_port_day": float(cands.loc[best, "net_per_port_day"]),
        "qr_median_validation_net_per_port_day": float(s.loc[QR_MED, "net_per_port_day"]),
        "profile7_validation_net_per_port_day": float(s.loc[REF, "net_per_port_day"]),
        "candidate_ranking": cands["net_per_port_day"].round(4).to_dict(),
        "all_ranking": all_non_oracle["net_per_port_day"].round(4).to_dict(),
    }
    (tab / "selected.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


def stage_timing(args):
    """Serial wall time per decision on an idle machine over the first two test weeks."""
    tab = args.out / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    ctx = load_context()
    eps = fixed_episodes(ctx, "test", N_PORTS, N_DAYS)[:2]
    models = fit_cache(ctx, "test", runs_dir("spike_forecast"))
    env = rl_env_config()
    rows = []
    for v in VARIANTS:
        wall = decisions = solves = 0
        solve_s = 0.0
        for ep in eps:
            mpc = controller(v, ctx.market, models)
            t0 = time.perf_counter()
            run_mpc(ep, mpc, env)
            wall += time.perf_counter() - t0
            decisions += ep.n_steps
            solves += mpc.stats.solves
            solve_s += mpc.stats.solve_s
        rows.append({
            "variant": v,
            "ms_per_decision": 1000 * wall / decisions,
            "ms_per_lp": 1000 * solve_s / max(solves, 1),
            "ms_forecast_overhead": 1000 * (wall - solve_s) / decisions,
            "lp_solves": solves,
            "share_lp_pct": 100 * solve_s / wall,
        })
        print(rows[-1], flush=True)
    pd.DataFrame(rows).round(3).to_csv(tab / "spike_timing.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("audit")
    r = sub.add_parser("run")
    r.add_argument("--split", required=True, choices=["validation", "test", "real_validation"])
    r.add_argument("--workers", type=int, default=9)
    r.add_argument("--only-selected", action="store_true")
    sub.add_parser("select")
    sub.add_parser("timing")
    for p in sub.choices.values():
        p.add_argument("--out", type=Path, default=Path("reports/10_spike_forecast"))
    args = ap.parse_args()
    {"audit": stage_audit, "run": stage_run, "select": stage_select, "timing": stage_timing}[args.stage](args)


if __name__ == "__main__":
    main()
