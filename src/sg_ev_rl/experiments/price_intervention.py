"""Price intervention: is it the intraday price *shape* or the price *level* that breaks PPO?

The trained models are frozen (no retraining, no choice is made on any result). Each cell re-prices the
same episodes (same sessions, same seeds) with a counterfactual USEP and contingency reserve price:

    p'(t) = p(t) * r(h) * k

    r(h) = S_tgt(h) / S_src(h)     shape swap, h = half-hour of the day
    S_P(h)                         slot mean over split P of the price winsorised at the split's 99th
                                   percentile, divided by the mean over slots (so mean_h S_P = 1)
    k                              first renormalises so that the mean over the source split is unchanged by
                                   the shape swap, then multiplies by L_tgt / L_src (level swap), where
                                   L_P = raw mean price over split P

USEP and the reserve price are transformed together (the earlier stress test scaled the reserve price
only). The transform is applied to the whole market series and every trailing feature (7-day
percentiles, ratios, profile forecasts) is recomputed, so the observation, the B2 rule and the MPC
forecast all see the counterfactual market consistently. Day-to-day variation and price spikes of the
base weeks are kept: only the mean daily shape and the mean level change.

Base sets:
  train_sample  the 8 fixed 2025 weeks of the final table; shape x level over {train, validation, test}
  validation    the 12 fixed 2026 Q1 weeks; shape x level over {validation, train}
  test          the 22 fixed test weeks; shape x level over {test, train} (diagnosis of frozen models only)
The cell with source = target reproduces the final table (checked).

Run:  PYTHONPATH=src python -m sg_ev_rl.experiments.price_intervention --out reports/7_diagnosis
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sg_ev_rl.experiments.final import N_DAYS, N_PORTS, N_TRAIN_EPS, load_ppo
from sg_ev_rl.forecast.prices import PriceForecast
from sg_ev_rl.market.features import add_regime_features, add_relative_price_features
from sg_ev_rl.market.loader import load_market
from sg_ev_rl.market.splits import SPLITS
from sg_ev_rl.rl.common import Context, baselines, fixed_episodes, load_context, rl_env_config, run_policy
from sg_ev_rl.scheduling.mpc import RollingMPC, run_mpc
from sg_ev_rl.settlement.report import settle_episode

PRICES = ("usep_price", "reserve_price_CONRESA")
MPCS = [("profile7", "aggregate"), ("perfect", "aggregate")]
BASES = {"train_sample": ("train", ["train", "validation", "test"]),
         "validation": ("validation", ["validation", "train"]),
         "test": ("test", ["test", "train"])}
WINSOR_Q = 0.99


def split_mask(market: pd.DataFrame, split: str) -> np.ndarray:
    lo, hi = SPLITS[split]
    d = pd.DatetimeIndex(market["interval_start"]).date
    return (d >= lo) & (d <= hi)


def slot_of(market: pd.DataFrame) -> np.ndarray:
    ts = pd.DatetimeIndex(market["interval_start"])
    return (ts.hour * 2 + ts.minute // 30).to_numpy()


def shape_and_level(market: pd.DataFrame, col: str, split: str) -> tuple[np.ndarray, float]:
    m = split_mask(market, split)
    p = market.loc[m, col].to_numpy(float)
    pw = np.minimum(p, np.quantile(p, WINSOR_Q))
    prof = pd.Series(pw).groupby(slot_of(market)[m]).mean().reindex(range(48)).to_numpy()
    return prof / prof.mean(), float(p.mean())


def counterfactual(raw: pd.DataFrame, src: str, shape_tgt: str, level_tgt: str) -> tuple[pd.DataFrame, dict]:
    """Raw market table with both price columns re-shaped and re-levelled; features recomputed."""
    out, info = raw.copy(), {}
    slots, m_src = slot_of(raw), split_mask(raw, src)
    for col in PRICES:
        s_src, l_src = shape_and_level(raw, col, src)
        s_tgt, _ = shape_and_level(raw, col, shape_tgt)
        _, l_tgt = shape_and_level(raw, col, level_tgt)
        p = raw[col].to_numpy(float) * (s_tgt / s_src)[slots]
        k_norm = l_src / p[m_src].mean()
        k = k_norm * l_tgt / l_src
        out[col] = p * k
        info[col] = {"level_factor": l_tgt / l_src, "src_mean": l_src,
                     "new_src_mean": float(out.loc[m_src, col].mean()),
                     "shape_ratio_min": float((s_tgt / s_src).min()), "shape_ratio_max": float((s_tgt / s_src).max())}
    out = add_relative_price_features(out)
    for col in PRICES:
        out = add_regime_features(out, col)
    return out, info


def evaluate(ctx: Context, eps, ppo) -> pd.DataFrame:
    base = baselines(eps, p_grid=(0.9,)).assign(seed=pd.NA)
    rows, env_cfg = [], rl_env_config()
    for method, control in MPCS:
        fc = PriceForecast(ctx.market, method)
        for k, ep in enumerate(eps):
            core = run_mpc(ep, RollingMPC(fc, control), env_cfg)
            rows.append({"episode": k, "start": ep.start, "policy": f"B4_mpc_{method}_{control}", "seed": pd.NA,
                         **settle_episode(core)})
    for label, r in ppo.items():
        for s, m in r["models"].items():
            for k, ep in enumerate(eps):
                res = run_policy(lambda o, m=m: m.predict(o, deterministic=True)[0], ep, r["env"])
                rows.append({"episode": k, "start": ep.start, "policy": label, "seed": s, **res})
    return pd.concat([base, pd.DataFrame(rows)], ignore_index=True)


def cell_summary(df: pd.DataFrame) -> dict:
    per = df.groupby(["policy", "seed"], dropna=False)["net_cost_per_port_day_sgd"].mean()
    t = per.groupby("policy").mean()
    out = t.to_dict()
    best_real = t[["B1_il", "B2_p0.9_il", "B4_mpc_profile7_aggregate"]].min()
    for p in ("PPO_v2", "PPO_v3"):
        out[f"{p}_minus_mpc"] = t[p] - t["B4_mpc_profile7_aggregate"]
        out[f"{p}_minus_best_nonrl"] = t[p] - best_real
        out[f"{p}_seed_std"] = float(per[p].std(ddof=0))
    out["B2_minus_B1il"] = t["B2_p0.9_il"] - t["B1_il"]
    out["unmet_kwh_total"] = float(df["unmet_kwh"].sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("reports/7_diagnosis"))
    ap.add_argument("--configs", type=Path, default=Path("configs/rl"))
    ap.add_argument("--bases", nargs="*", default=list(BASES))
    args = ap.parse_args()
    tab_dir = args.out / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)

    ctx0 = load_context()
    raw = load_market()
    ppo = load_ppo(args.configs)
    summary, meta = [], {"winsor_q": WINSOR_Q, "cells": {}}
    for base, (src, targets) in BASES.items():
        if base not in args.bases:
            continue
        for shape_tgt in targets:
            for level_tgt in targets:
                t0 = time.perf_counter()
                market, info = counterfactual(raw, src, shape_tgt, level_tgt)
                ctx = Context(market, ctx0.profile, ctx0.ports)
                split = "train" if base == "train_sample" else base
                kw = {"scenario": "rl_train_check", "limit": N_TRAIN_EPS} if base == "train_sample" else {}
                eps = fixed_episodes(ctx, split, N_PORTS, N_DAYS, **kw)
                df = evaluate(ctx, eps, ppo).assign(base=base, shape=shape_tgt, level=level_tgt)
                name = f"{base}__shape-{shape_tgt}__level-{level_tgt}"
                df.to_csv(tab_dir / f"intervention_{name}_episodes.csv", index=False)
                row = {"base": base, "shape": shape_tgt, "level": level_tgt, "n_episodes": len(eps), **cell_summary(df)}
                summary.append(row)
                meta["cells"][name] = {"transform": info, "episodes": [str(ep.start) for ep in eps],
                                       "wall_s": round(time.perf_counter() - t0, 1)}
                print(name, f"{meta['cells'][name]['wall_s']}s",
                      {k: round(v, 4) for k, v in row.items() if isinstance(v, float)}, flush=True)
                pd.DataFrame(summary).round(4).to_csv(tab_dir / "intervention_summary.csv", index=False)
                (tab_dir / "intervention_check.json").write_text(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
