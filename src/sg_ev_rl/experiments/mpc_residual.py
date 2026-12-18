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
    evaluate   step 3: score every saved checkpoint of every run (rho x seed, rl/train_residual.py) on the 12
               validation weeks, deterministic actions, no gate
    select     step 3, the rules fixed in the design note (sections 3.2, 4, 5.1), validation weeks only:
                 1. per run, the checkpoint with the lowest mean validation net cost (ties: the earlier one)
                 2. rho with the lowest 3-seed mean at those checkpoints
                 3. gate among {none, q99, q95}: lowest 3-seed mean; among candidates within 0.005 of the best, the
                    most conservative (q95, then q99, then none)
                 4. the step-3 threshold for the chosen configuration against qr_median: 3-seed mean improvement
                    >= 0.010 S$/port/day, 3-week block bootstrap upper bound < 0, every seed's mean <= qr_median's,
                    no unmet energy
               writes tables/selected.json and the validation tables; test and real-scenario weeks are not run

Run (repository root, conda env sgev):
    PYTHONPATH=src python -m sg_ev_rl.experiments.mpc_residual crossfit
    PYTHONPATH=src python -m sg_ev_rl.experiments.mpc_residual check
    PYTHONPATH=src python -m sg_ev_rl.experiments.mpc_residual pool --n 2000 --seed 0
    PYTHONPATH=src python -m sg_ev_rl.experiments.mpc_residual regime
    PYTHONPATH=src python -m sg_ev_rl.experiments.mpc_residual evaluate --workers 8
    PYTHONPATH=src python -m sg_ev_rl.experiments.mpc_residual select --workers 8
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
from sg_ev_rl.experiments.paired_ci import paired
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


# ----------------------------------------------------------------------------- step 3: evaluate and select
CFG = Path("configs/rl/residual.yaml")
REF11 = Path("reports/11_robust_mpc/tables/rmpc_validation_episodes.csv")
REFERENCES = {"B4_mpc_qr_median_aggregate": REF8, "B4_mpc_profile7_aggregate": REF8,
              "B4_mpc_perfect_aggregate": REF8, "B1_il": REF8, "B5_budget_g2_q90_aggregate": REF11}
GATES = (None, "q99", "q95")  # least to most conservative
TIE_SGD = 0.005
THRESHOLD_SGD = 0.010
OBS_NAMES = {11: "usep_pct_7d"}
EXTRA_NAMES = ("plan_position", "plan_0p5_4h", "plan_4_12h", "fc_median_rel", "fc_spread_rel", "err_last",
               "err_mean6", "err_mean48", "cusum_rel", "spike_count_rel", "level_ratio_rel")


def _init_eval():
    import torch

    torch.set_num_threads(1)
    ctx = load_context()
    eps = fixed_episodes(ctx, "validation", N_PORTS, N_DAYS)
    ev = pd.read_parquet(runs_dir(RUN) / "regime_series.parquet").set_index("interval_start")
    regime = []
    for ep in eps:
        rows = ev.loc[ep.timestamps].reset_index(drop=True)
        if len(rows) != ep.n_steps:
            raise ValueError("regime series does not cover a validation episode")
        regime.append(rows)
    _W.update(ctx=ctx, eps=eps, regime=regime, qf_val=fit_cache(ctx, "validation", runs_dir(RUN)), models={})


def _model(path: str):
    from stable_baselines3 import PPO

    if path not in _W["models"]:
        _W["models"] = {path: PPO.load(path, device="cpu")}  # one model per worker at a time
    return _W["models"][path]


def _eval(job: dict) -> dict:
    k, rho, gate = job["episode"], job["rho"], job["gate"]
    model = _model(job["ckpt"])
    ep = _W["eps"][k]
    task = ResidualTask(ep, _W["qf_val"], regime=_W["regime"][k])
    obs_log, act = [], []

    def policy(obs):
        a = float(np.clip(model.predict(obs, deterministic=True)[0][0], -1, 1))
        obs_log.append(obs)
        act.append(a)
        return a

    r = run_residual(task, policy, EnvConfig(relative_prices=True), ResidualConfig(rho=rho, gate=gate))
    a = np.asarray(act)
    gated = np.asarray(r.gated)
    applied = np.where(gated, 0.0, a)
    sp = np.asarray(r.setpoints)
    kpi = settle_episode(r.core)
    row = {**{x: job[x] for x in ("run", "rho", "seed", "timesteps", "episode")}, "gate": gate or "none",
           "start": ep.start, **kpi,
           "il_revenue_per_port_day_sgd": kpi["il_revenue_sgd"] / ep.n_ports / (ep.n_steps / 48),
           "a_mean": float(applied.mean()), "a_abs_mean": float(np.abs(applied).mean()),
           "a_abs_gt_0p5": float((np.abs(applied) > 0.5).mean()), "gated_share": float(gated.mean()),
           "move_abs_kwh": float(np.abs(sp[:, 3] - np.clip(sp[:, 0], sp[:, 1], sp[:, 2])).mean()),
           "band_kwh": float((sp[:, 2] - sp[:, 1]).mean())}
    if job.get("log_steps"):
        o = np.asarray(obs_log)
        n_base = o.shape[1] - len(EXTRA_NAMES)
        row["_steps"] = pd.DataFrame({"episode": k, "seed": job["seed"], "a": applied, "gated": gated,
                                      **{name: o[:, i] for i, name in OBS_NAMES.items()},
                                      **{name: o[:, n_base + j] for j, name in enumerate(EXTRA_NAMES)}})
    return row


def checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    out = [(int(p.stem.split("_")[1]), p) for p in sorted((run_dir / "checkpoints").glob("model_*_steps.zip"))]
    final = run_dir / "final_model.zip"
    if final.exists():
        cfg = json.loads((run_dir / "config.json").read_text())
        n = cfg["n_envs"] * cfg["ppo"]["n_steps"]
        out.append((-(-cfg["total_timesteps"] // n) * n, final))
    return sorted(out)


def _runs() -> list[tuple[str, float, int, Path]]:
    import yaml

    from sg_ev_rl.rl.train_residual import run_name

    cfg = yaml.safe_load(CFG.read_text())
    return [(run_name(r, s), r, s, runs_dir(RUN) / run_name(r, s)) for r in cfg["rhos"] for s in cfg["seeds"]]


def _run_jobs(jobs: list[dict], workers: int) -> list[dict]:
    with ProcessPoolExecutor(workers, initializer=_init_eval) as ex:
        return list(ex.map(_eval, jobs, chunksize=1))


def stage_evaluate(args):
    jobs = []
    for name, rho, seed, d in _runs():
        cks = checkpoints(d)
        if not cks:
            raise FileNotFoundError(f"no checkpoints in {d}")
        jobs += [{"run": name, "rho": rho, "seed": seed, "timesteps": ts, "ckpt": str(p), "episode": k, "gate": None}
                 for ts, p in cks for k in range(12)]
    t0 = time.perf_counter()
    rows = _run_jobs(jobs, args.workers)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "step3_validation_checkpoints_episodes.csv", index=False)
    curve = (df.groupby(["run", "rho", "seed", "timesteps"])
             .agg(net_per_port_day=(COST, "mean"), unmet_kwh=("unmet_kwh", "sum"), a_abs_mean=("a_abs_mean", "mean"))
             .reset_index())
    curve.to_csv(OUT / "step3_validation_curves.csv", index=False)
    print(curve.round(4).to_string(index=False))
    print(f"{len(jobs)} episode runs in {(time.perf_counter() - t0) / 60:.1f} min")


def reference_rows() -> pd.DataFrame:
    out = []
    for policy, path in REFERENCES.items():
        d = pd.read_csv(path)
        d = d[d["policy"] == policy]
        if len(d) != 12:
            raise ValueError(f"{policy}: expected 12 validation weeks in {path}")
        out.append(d.assign(seed=np.nan))
    return pd.concat(out, ignore_index=True)


def choose_checkpoints(curve: pd.DataFrame) -> pd.DataFrame:
    """Per run, the checkpoint with the lowest mean validation net cost; ties go to the earlier one."""
    return (curve.sort_values(["run", "net_per_port_day", "timesteps"]).groupby("run").head(1)
            .sort_values(["rho", "seed"]).reset_index(drop=True))


def choose_gate(gate_mean: pd.Series, order: list[str], tie: float = TIE_SGD) -> str:
    """Lowest mean; among the candidates within `tie` of it, the most conservative (last in `order`)."""
    near = [g for g in order if gate_mean[g] <= gate_mean.min() + tie]
    return near[-1]


def stage_select(args):
    curve = pd.read_csv(OUT / "step3_validation_curves.csv")
    best = choose_checkpoints(curve)  # 1
    by_rho = best.groupby("rho")["net_per_port_day"].mean()  # 2
    rho = float(by_rho.idxmin())
    chosen = best[best["rho"] == rho]
    runs = {r.run: (int(r.seed), int(r.timesteps)) for r in chosen.itertuples()}
    ckpt_path = {}
    for name, _, _, d in _runs():
        for ts, p in checkpoints(d):
            if name in runs and ts == runs[name][1]:
                ckpt_path[name] = str(p)
    # 3. gate: re-run the chosen checkpoints with each gate (none is re-run too, with per-step logs)
    jobs = [{"run": name, "rho": rho, "seed": seed, "timesteps": ts, "ckpt": ckpt_path[name], "episode": k,
             "gate": g, "log_steps": True} for name, (seed, ts) in runs.items() for g in GATES for k in range(12)]
    rows = _run_jobs(jobs, args.workers)
    steps = pd.concat([r.pop("_steps").assign(gate=r["gate"]) for r in rows], ignore_index=True)
    gdf = pd.DataFrame(rows)
    gate_mean = gdf.groupby("gate")[COST].mean()
    order = [g or "none" for g in GATES]
    gate = choose_gate(gate_mean, order)
    # 4. threshold, against qr_median
    final = gdf[gdf["gate"] == gate].copy()
    policy = f"RES_rho{rho:g}_{gate}"
    final["policy"] = policy
    refs = reference_rows()
    table = pd.concat([final, refs], ignore_index=True)
    table["il_revenue_per_port_day_sgd"] = table["il_revenue_sgd"] / N_PORTS / N_DAYS
    qr = "B4_mpc_qr_median_aggregate"
    ci = paired(table, policy, qr)
    qr_mean = float(refs.loc[refs["policy"] == qr, COST].mean())
    seed_means = final.groupby("seed")[COST].mean()
    unmet = float(final["unmet_kwh"].sum())
    improvement = qr_mean - float(final[COST].mean())
    checks = {"mean_improvement_ge_0.010": bool(improvement >= THRESHOLD_SGD),
              "block3_ci_upper_lt_0": bool(ci["ci95_hi_block3"] < 0),
              "every_seed_not_worse": bool((seed_means <= qr_mean).all()),
              "no_unmet": bool(unmet < 1e-3)}
    passed = all(checks.values())
    # tables
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "step3_validation_episodes.csv", index=False)
    gdf.to_csv(OUT / "step3_validation_gate_episodes.csv", index=False)
    steps.to_csv(runs_dir(RUN) / "step3_validation_steps.csv.gz", index=False)  # 2 MB: kept out of Git
    pairs = [paired(table, policy, b) for b in REFERENCES]
    pd.DataFrame(pairs).to_csv(OUT / "step3_validation_paired.csv", index=False)
    summary = table.groupby("policy").agg(net_per_port_day=(COST, "mean"),
                                          energy_per_port_day=("cost_per_port_day_sgd", "mean"),
                                          il_revenue_per_port_day=("il_revenue_per_port_day_sgd", "mean"),
                                          unmet_kwh=("unmet_kwh", "sum")).sort_values("net_per_port_day")
    summary.to_csv(OUT / "step3_validation_summary.csv")
    stats = action_stats(steps[steps["gate"] == gate])
    stats.to_csv(OUT / "step3_action_stats.csv", index=False)
    sel = {
        "rules": {"checkpoint": "per run, lowest mean validation net cost (no gate); ties -> earlier",
                  "rho": "lowest 3-seed mean at those checkpoints",
                  "gate": f"lowest 3-seed mean among {order}; within {TIE_SGD} of the best -> most conservative",
                  "threshold": f"3-seed mean improvement vs qr_median >= {THRESHOLD_SGD}, 3-week block bootstrap "
                               "upper < 0, every seed's mean <= qr_median, no unmet energy"},
        "checkpoints": {r.run: {"timesteps": int(r.timesteps), "val_net_per_port_day": float(r.net_per_port_day)}
                        for r in best.itertuples()},
        "rho_means": {f"{k:g}": float(v) for k, v in by_rho.items()},
        "selected": {"rho": rho, "gate": gate, "policy": policy,
                     "checkpoints": {name: {"seed": s, "timesteps": ts, "path": ckpt_path[name]}
                                     for name, (s, ts) in runs.items()}},
        "gate_means": {k: float(v) for k, v in gate_mean.items()},
        "validation": {"net_per_port_day": float(final[COST].mean()), "qr_median": qr_mean,
                       "improvement": improvement, "seed_means": {int(k): float(v) for k, v in seed_means.items()},
                       "ci95_block3": [float(ci["ci95_lo_block3"]), float(ci["ci95_hi_block3"])],
                       "ci95_iid": [float(ci["ci95_lo_iid"]), float(ci["ci95_hi_iid"])],
                       "cheaper_weeks_share": float(ci["a_cheaper_share"]), "wilcoxon_p": float(ci["wilcoxon_p"]),
                       "unmet_kwh": unmet},
        "threshold_checks": checks, "threshold_passed": passed,
        "next": "test / real-scenario runs only if threshold_passed (design note 5.1); not run in this step",
    }
    (OUT / "selected.json").write_text(json.dumps(sel, indent=2, default=str))
    print(json.dumps(sel, indent=2, default=str))
    print(summary.round(4).to_string())
    print(stats.round(3).to_string(index=False))


def action_stats(steps: pd.DataFrame) -> pd.DataFrame:
    """Per seed: how much the residual acts, and how its action moves with the observed features."""
    rows = []
    feats = ["usep_pct_7d", *EXTRA_NAMES]
    for seed, d in steps.groupby("seed"):
        live = d[~d["gated"]]
        row = {"seed": seed, "steps": len(d), "gated_share": float(d["gated"].mean()),
               "a_mean": float(live["a"].mean()), "a_abs_mean": float(live["a"].abs().mean()),
               "a_std": float(live["a"].std()), "a_abs_gt_0p5": float((live["a"].abs() > 0.5).mean()),
               "a_at_bound": float((live["a"].abs() > 0.99).mean())}
        for f in feats:
            x = live[f]
            row[f"corr_{f}"] = float(np.corrcoef(live["a"], x)[0, 1]) if x.std() > 0 and live["a"].std() > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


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
    ap.add_argument("stage", choices=["crossfit", "check", "pool", "regime", "evaluate", "select"])
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"crossfit": stage_crossfit, "check": stage_check, "pool": stage_pool, "regime": stage_regime,
     "evaluate": stage_evaluate, "select": stage_select}[args.stage](args)


if __name__ == "__main__":
    main()
