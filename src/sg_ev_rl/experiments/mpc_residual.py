"""MPC + RL residual (docs/2026-12-18_mpc_rl_residual_design.md): step 1 checks and the training pool.

Stages so far (training, selection and evaluation come in later steps):

    crossfit   fit the cross-fitted 2025 quantile models (forecast/crossfit.py) and the validation model (all of 2025,
               as reports/8); compare their USEP / reserve-price errors on random 2025 weeks (training data only)
    check      acceptance of step 1 (design note 5.4):
                 1. a = 0 on the 12 validation weeks reproduces the qr_median MPC of reports/8 week by week
                    (an equivalence check: nothing is chosen on these weeks)
                 2. random actions (rho = 1) on 2025 training tasks of every augmentation kind, with IL activation
                    probability 0 and 1: no unmet energy, setpoints inside the band
                 3. timings
    pool       training pool: task specs (2025 only) and the pure MPC's net cost per step on each (the reward
               baseline), saved under runs/mpc_residual/
    regime     step 2 (design note section 3): the regime detector's k and q95 / q99 thresholds from 2025 only
               (cross-fitted one-step forecasts), frozen in tables/step2_detector.json; then a description of how
               often it fires in 2025, the validation weeks and the test weeks (nothing is tuned on them). The
               one-step forecast in each period is the model the MPC uses there (2025: cross-fit; validation: fitted
               on 2025; test: fitted up to 2026-03-31, as in reports/8). Prices after the test period are not read.
               Also attaches the detector to a few 2025 training tasks of every augmentation kind and runs random
               actions with the q95 gate (safety, gate share per kind).

Run (repository root, conda env sgev):
    PYTHONPATH=src python -m sg_ev_rl.experiments.mpc_residual crossfit
    PYTHONPATH=src python -m sg_ev_rl.experiments.mpc_residual check
    PYTHONPATH=src python -m sg_ev_rl.experiments.mpc_residual pool --n 2000 --seed 0
    PYTHONPATH=src python -m sg_ev_rl.experiments.mpc_residual regime
"""
import argparse
import hashlib
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from sg_ev_rl.experiments.forecast_mpc import fit_cache
from sg_ev_rl.forecast.crossfit import CrossFitForecast
from sg_ev_rl.forecast.quantile import COLS
from sg_ev_rl.forecast.regime import LEVELS, SIGNALS, RegimeDetector, one_step_forecast
from sg_ev_rl.market.paths import market_table_path, runs_dir
from sg_ev_rl.market.splits import SPLITS, split_of
from sg_ev_rl.rl.common import fixed_episodes, load_context
from sg_ev_rl.rl.residual_data import (
    KINDS,
    N_DAYS,
    N_PORTS,
    TaskSpec,
    build_task,
    regime_rows,
    sample_specs,
    spike_pool_2025,
    window,
)
from sg_ev_rl.rl.residual_env import ResidualConfig, ResidualTask, mpc_step_costs, run_residual
from sg_ev_rl.settlement.report import settle_episode
from sg_ev_rl.sim.fleet_env import EnvConfig

TZ = "Asia/Singapore"
OUT = Path("reports/13_mpc_residual/tables")
REF8 = Path("reports/8_forecast_mpc/tables/fmpc_validation_episodes.csv")
QR_POLICY = "B4_mpc_qr_median_aggregate"
COST = "net_cost_per_port_day_sgd"
RUN = "mpc_residual"


def crossfit_cache(ctx) -> CrossFitForecast:
    path = runs_dir(RUN) / "qf_crossfit_2025.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    t0 = time.perf_counter()
    cf = CrossFitForecast.fit(ctx.market, pd.Timestamp(SPLITS["validation"][0]).tz_localize(TZ))
    cf.fit_seconds = time.perf_counter() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(cf))
    return cf


# ----------------------------------------------------------------------------- workers
_W = {}


def _init(with_tasks: bool, detector: dict | None = None):
    ctx = load_context()
    _W["ctx"] = ctx
    _W["qf_val"] = fit_cache(ctx, "validation", runs_dir(RUN))
    _W["detector"] = RegimeDetector.from_dict(detector) if detector else None
    if with_tasks:
        _W["cf"] = crossfit_cache(ctx)
        _W["pool"] = spike_pool_2025(ctx.market)
    else:
        _W["eps"] = fixed_episodes(ctx, "validation", N_PORTS, N_DAYS)


def _zero_action(k: int) -> dict:
    ep = _W["eps"][k]
    t0 = time.perf_counter()
    core = run_residual(ResidualTask(ep, _W["qf_val"]), lambda obs: 0.0, EnvConfig()).core
    wall = time.perf_counter() - t0
    return {"episode": k, "start": ep.start, **settle_episode(core), "wall_s": wall, "steps": ep.n_steps}


def _random_actions(args) -> dict:
    spec, il_prob = args
    t0 = time.perf_counter()
    task = build_task(_W["ctx"], _W["cf"], _W["pool"], spec)
    build_s = time.perf_counter() - t0
    rng = np.random.default_rng(spec.seed % 2**32)
    r = run_residual(task, lambda obs: float(rng.choice([-1.0, 1.0])), EnvConfig(il_activation_prob=il_prob),
                     ResidualConfig(rho=1.0), seed=0)
    sp = np.asarray(r.setpoints)
    out_of_band = int(((sp[:, 3] < sp[:, 1] - 1e-9) | (sp[:, 3] > sp[:, 2] + 1e-9)).sum())
    moved = float(np.mean(np.abs(sp[:, 3] - np.clip(sp[:, 0], sp[:, 1], sp[:, 2]))))
    core = r.core
    return {**task.meta, "il_activation_prob": il_prob, "sessions": len(task.episode.sessions),
            "unmet_kwh": float(np.sum(core.log.unmet_kwh)),
            "unmet_ontime_kwh": float(np.clip(core.remaining, 0, None).sum()),
            "il_activations": int(np.sum(core.log.il_activated)), "out_of_band_steps": out_of_band,
            "mean_abs_move_kwh": moved, "net_per_port_day": settle_episode(core)[COST], "build_s": build_s}


def _gated_random_actions(spec: TaskSpec) -> dict:
    task = build_task(_W["ctx"], _W["cf"], _W["pool"], spec, detector=_W["detector"])
    rng = np.random.default_rng(spec.seed % 2**32)
    r = run_residual(task, lambda obs: float(rng.choice([-1.0, 1.0])), EnvConfig(il_activation_prob=1.0),
                     ResidualConfig(rho=1.0, gate="q95"), seed=0)
    sp = np.asarray(r.setpoints)
    held = np.asarray(r.gated)
    moved_when_gated = np.abs(sp[held, 3] - np.clip(sp[held, 0], sp[held, 1], sp[held, 2])).max() if held.any() else 0.0
    return {**task.meta, "gate_q95_share": float(task.regime["gate_q95"].mean()),
            "gate_q99_share": float(task.regime["gate_q99"].mean()), "gated_steps": int(held.sum()),
            "max_move_when_gated_kwh": float(moved_when_gated), "unmet_kwh": float(np.sum(r.core.log.unmet_kwh)),
            "obs_finite": bool(np.isfinite(r.extra).all())}


def _pool_task(spec: TaskSpec) -> tuple[TaskSpec, np.ndarray]:
    task = build_task(_W["ctx"], _W["cf"], _W["pool"], spec)
    return spec, mpc_step_costs(task)


# ----------------------------------------------------------------------------- stages
def forecast_errors(ctx, models: dict, n_weeks: int = 20, seed: int = 0, every: int = 6, horizon: int = 48):
    """MAE (S$/MWh) over 1..47 steps ahead at every `every`-th step of random 2025 weeks, per model."""
    specs = sample_specs(n_weeks, seed)
    m = ctx.market.set_index("interval_start")
    pos = {ts: i for i, ts in enumerate(m.index)}
    truth = {c: m[c].to_numpy(float) for c in COLS}
    rows = []
    for name, f in models.items():
        err = {c: [] for c in COLS}
        for s in specs:
            t0 = pd.Timestamp(s.start).tz_localize(TZ)
            for now in pd.date_range(t0, periods=N_DAYS * 48, freq="30min")[::every]:
                steps = pd.date_range(now, periods=horizon, freq="30min")
                n0 = pos[now]
                for c in COLS:
                    err[c].append(np.abs(f.predict(c, now, steps)[1:] - truth[c][n0 + 1:n0 + horizon]))
        rows.append({"model": name, "weeks": n_weeks, "mae_usep": float(np.mean(np.concatenate(err[COLS[0]]))),
                     "mae_conres": float(np.mean(np.concatenate(err[COLS[1]])))})
    return pd.DataFrame(rows)


def stage_crossfit(args):
    ctx = load_context()
    cf = crossfit_cache(ctx)
    qf_val = fit_cache(ctx, "validation", runs_dir(RUN))
    tab = forecast_errors(ctx, {"in_sample_full_2025": qf_val, "crossfit_quarters": cf})
    OUT.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT / "step1_crossfit_errors.csv", index=False)
    print(tab.to_string(index=False))
    print(f"cross-fit seconds: {getattr(cf, 'fit_seconds', float('nan')):.0f}")


def stage_check(args):
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    # 1. a = 0 on the validation weeks against reports/8
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(False,)) as ex:
        zero = pd.DataFrame(list(ex.map(_zero_action, range(12))))
    ref = pd.read_csv(REF8)
    ref = ref[ref["policy"] == QR_POLICY].set_index("episode")
    zero["ref_net_per_port_day"] = zero["episode"].map(ref[COST])
    zero["diff"] = zero[COST] - zero["ref_net_per_port_day"]
    zero.to_csv(OUT / "step1_zero_action_validation.csv", index=False)
    meta["zero_action"] = {"weeks": len(zero), "mean_net_per_port_day": float(zero[COST].mean()),
                           "ref_mean_net_per_port_day": float(zero["ref_net_per_port_day"].mean()),
                           "max_abs_week_diff": float(zero["diff"].abs().max()),
                           "unmet_kwh": float(zero["unmet_kwh"].sum()),
                           "ms_per_step": float(1000 * zero["wall_s"].sum() / zero["steps"].sum())}
    # 2. random actions on training tasks (2025 only)
    specs = [s for s in sample_specs(30, seed=123)][:6]
    jobs = [(s, p) for s in specs for p in (0.0, 1.0)]
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(True,)) as ex:
        rnd = pd.DataFrame(list(ex.map(_random_actions, jobs)))
        # 3. a small pool, as a check of the pool stage
        t0 = time.perf_counter()
        small = list(ex.map(_pool_task, sample_specs(args.workers, seed=7)))
        pool_wall = time.perf_counter() - t0
    rnd.to_csv(OUT / "step1_random_actions_train.csv", index=False)
    meta["random_actions"] = {"tasks": len(rnd), "kinds": sorted(set(rnd["kind"])),
                              "max_unmet_kwh": float(rnd["unmet_kwh"].max()),
                              "max_unmet_ontime_kwh": float(rnd["unmet_ontime_kwh"].max()),
                              "out_of_band_steps": int(rnd["out_of_band_steps"].sum()),
                              "il_activations_when_p1": int(rnd.loc[rnd["il_activation_prob"] == 1, "il_activations"]
                                                            .sum()),
                              "mean_build_s": float(rnd["build_s"].mean())}
    meta["pool_check"] = {"tasks": len(small), "wall_s": pool_wall, "workers": args.workers,
                          "steps_per_task": [int(len(c)) for _, c in small]}
    (OUT / "step1_check.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps(meta, indent=2, default=str))


def detector_series(ctx, models: dict) -> tuple[RegimeDetector, pd.DataFrame]:
    """Detector fitted on 2025 and evaluated up to the end of the test period. `models`: split -> forecast model."""
    end = pd.Timestamp(SPLITS["test"][1] + pd.Timedelta(days=1)).tz_localize(TZ)
    m = ctx.market[ctx.market["interval_start"] < end].reset_index(drop=True)
    ts = pd.DatetimeIndex(m["interval_start"])
    split = np.array([split_of(d) for d in ts.date], dtype=object)
    origin_split = np.r_[None, split[:-1]]  # the forecast of step t is made at t - 1
    f = np.full(len(m), np.nan)
    for name, model in models.items():
        fs = one_step_forecast(model.with_series(m))
        f = np.where(origin_split == name, fs, f)
    y = m["usep_price"].to_numpy(float)
    det = RegimeDetector.fit(y, f, split == "train")
    ev = det.evaluate(y, f)
    ev.insert(0, "interval_start", ts)
    ev.insert(1, "split", split)
    ev["usep_price"] = y
    ev["forecast"] = f
    return det, ev


def spells(gate: np.ndarray) -> tuple[int, float]:
    g = np.asarray(gate, int)
    onsets = int(((g[1:] == 1) & (g[:-1] == 0)).sum() + g[0])
    return onsets, float(g.sum() / onsets / 2) if onsets else 0.0


def alarm_tables(det: RegimeDetector, ev: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, monthly = [], []
    for split in ("train", "validation", "test"):
        d = ev[ev["split"] == split]
        defined = d[list(SIGNALS)].notna().all(axis=1)
        for level in LEVELS:
            raw = det.raw_alarms(d.reset_index(drop=True), level)
            gate = d[f"gate_{level}"].to_numpy()
            n_sp, mean_h = spells(gate)
            rows.append({"period": split, "level": level, "steps": len(d), "defined_share": float(defined.mean()),
                         **{f"raw_{s}": float(raw[s].mean()) for s in SIGNALS},
                         "raw_any": float(raw.any(axis=1).mean()), "gated": float(gate.mean()),
                         "spells": n_sp, "mean_spell_h": mean_h})
        mon = d.assign(month=pd.DatetimeIndex(d["interval_start"]).strftime("%Y-%m"))
        for month, g in mon.groupby("month"):
            monthly.append({"period": split, "month": month, "mean_usep": float(g["usep_price"].mean()),
                            "gated_q95": float(g["gate_q95"].mean()), "gated_q99": float(g["gate_q99"].mean())})
    return pd.DataFrame(rows), pd.DataFrame(monthly)


def stage_regime(args):
    ctx = load_context()
    models = {"train": crossfit_cache(ctx), "validation": fit_cache(ctx, "validation", runs_dir(RUN)),
              "test": fit_cache(ctx, "test", runs_dir(RUN))}
    det, ev = detector_series(ctx, models)
    OUT.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(market_table_path().read_bytes()).hexdigest()
    (OUT / "step2_detector.json").write_text(json.dumps({
        **det.to_dict(), "fitted_on": "2025 (train split), cross-fitted one-step forecasts",
        "levels": LEVELS, "market_sha256": sha}, indent=2))
    share, monthly = alarm_tables(det, ev)
    share.to_csv(OUT / "step2_alarm_share.csv", index=False)
    monthly.to_csv(OUT / "step2_alarm_monthly.csv", index=False)
    ev.to_parquet(runs_dir(RUN) / "regime_series.parquet")
    # the detector on an unaugmented 37-day training window equals the full-year series at the episode's steps
    full = ev.set_index("interval_start")
    consistency = []
    for spec in [s for s in sample_specs(30, seed=321) if s.kind == "none"][:3]:
        rows = regime_rows(det, window(ctx.market, spec.start, N_DAYS), models["train"], N_DAYS * 48)
        ref = full.loc[pd.Timestamp(spec.start).tz_localize(TZ):].iloc[:N_DAYS * 48].reset_index(drop=True)
        consistency.append({"start": str(spec.start), **{f"max_abs_diff_{c}": float(np.nanmax(np.abs(
            rows[c].to_numpy(float) - ref[c].to_numpy(float)))) for c in [*SIGNALS, "gate_q95", "gate_q99"]}})
    (OUT / "step2_window_consistency.json").write_text(json.dumps(consistency, indent=2))
    print(json.dumps(consistency, indent=2))
    print(json.dumps(det.to_dict(), indent=2))
    print(share.round(4).to_string(index=False))
    print(monthly.round(3).to_string(index=False))
    # detector on training tasks (2025 only) with random actions and the q95 gate
    specs = sample_specs(30, seed=321)[:9]
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(True, det.to_dict())) as ex:
        tasks = pd.DataFrame(list(ex.map(_gated_random_actions, specs)))
    tasks.to_csv(OUT / "step2_gated_random_actions_train.csv", index=False)
    print(tasks.drop(columns=["seed"]).round(4).to_string(index=False))


def stage_pool(args):
    specs = sample_specs(args.n, args.seed)
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(True,)) as ex:
        res = list(ex.map(_pool_task, specs, chunksize=4))
    path = runs_dir(RUN) / f"pool_n{args.n}_s{args.seed}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps({"specs": [s for s, _ in res], "mpc_cost": [c for _, c in res],
                                   "kinds": KINDS}))
    print(f"wrote {path} ({len(res)} tasks)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["crossfit", "check", "pool", "regime"])
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"crossfit": stage_crossfit, "check": stage_check, "pool": stage_pool, "regime": stage_regime}[args.stage](args)


if __name__ == "__main__":
    main()
