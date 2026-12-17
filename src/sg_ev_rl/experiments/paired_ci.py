"""Paired interval estimates of cost differences between controllers, from existing per-episode tables.

No controller is re-run. Every controller was scored on the same episodes, so differences are paired by
episode. For a pair (a, b) the statistic is mean over episodes of [cost_a - cost_b] in S$/port/day
(negative = a is cheaper). Uncertainty:

  * weeks: bootstrap over episodes, either i.i.d. or a moving-block bootstrap with blocks of 3 consecutive
    weeks (the test weeks are back to back and price spikes cluster, so i.i.d. weeks are optimistic);
  * PPO seeds: in every draw the seeds of each PPO policy are also resampled with replacement, so the
    interval covers both week-to-week and training-seed variation (3 seeds only, so the seed part is crude).

Also reported: the share of weeks in which a is cheaper (PPO averaged over seeds) and a two-sided Wilcoxon
signed-rank p-value on the per-week differences (seed-averaged), as a check that does not resample.

Run:  PYTHONPATH=src python -m sg_ev_rl.experiments.paired_ci --out reports/7_diagnosis
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

COST = "net_cost_per_port_day_sgd"
MPC, MPC_P, LP = "B4_mpc_profile7_aggregate", "B4_mpc_perfect_aggregate", "LP_il_per_ev"
B1, B1IL, B2 = "B1_uncontrolled", "B1_il", "B2_p0.9_il"
PAIRS = [(B1IL, B1), (B2, B1IL), (MPC, B1IL), (MPC, B2),
         ("PPO_v2", MPC), ("PPO_v3", MPC), ("PPO_v2", B1IL), ("PPO_v3", B1IL), ("PPO_v2", B2), ("PPO_v3", B2),
         ("PPO_v3", "PPO_v2"), (MPC, MPC_P), (MPC_P, LP)]
INTERVENTION_PAIRS = [("PPO_v2", MPC), ("PPO_v3", MPC), ("PPO_v2", B1IL), (B2, B1IL), (MPC, B1IL)]
N_BOOT, BLOCK = 10_000, 3


def cost_matrix(df: pd.DataFrame, policy: str) -> np.ndarray:
    """(n_seeds, n_episodes); one row for controllers without seeds."""
    d = df[df["policy"] == policy]
    if d["seed"].isna().all():
        return d.sort_values("episode")[COST].to_numpy(float)[None, :]
    return d.pivot(index="seed", columns="episode", values=COST).sort_index(axis=1).to_numpy(float)


def block_indices(rng: np.random.Generator, n: int, block: int, n_boot: int) -> np.ndarray:
    if block <= 1:
        return rng.integers(n, size=(n_boot, n))
    n_blocks = -(-n // block)
    starts = rng.integers(n - block + 1, size=(n_boot, n_blocks))
    return (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]


def seed_mean_draws(rng: np.random.Generator, m: np.ndarray, n_boot: int) -> np.ndarray:
    """(n_boot, n_episodes) per-episode cost averaged over resampled seeds."""
    if m.shape[0] == 1:
        return np.broadcast_to(m, (n_boot, m.shape[1]))
    pick = rng.integers(m.shape[0], size=(n_boot, m.shape[0]))
    return m[pick].mean(axis=1)


def paired(df: pd.DataFrame, a: str, b: str, seed: int = 0) -> dict:
    ma, mb = cost_matrix(df, a), cost_matrix(df, b)
    diff_week = ma.mean(axis=0) - mb.mean(axis=0)
    n = diff_week.size
    out = {"a": a, "b": b, "n_weeks": n, "mean_diff": diff_week.mean(), "a_cheaper_share": (diff_week < 0).mean()}
    for label, block in (("iid", 1), (f"block{BLOCK}", BLOCK)):
        rng = np.random.default_rng(seed)
        da, db = seed_mean_draws(rng, ma, N_BOOT), seed_mean_draws(rng, mb, N_BOOT)
        idx = block_indices(rng, n, block, N_BOOT)
        stat = np.take_along_axis(da - db, idx, axis=1).mean(axis=1)
        out[f"ci95_lo_{label}"], out[f"ci95_hi_{label}"] = np.quantile(stat, [0.025, 0.975])
        out[f"p_a_not_cheaper_{label}"] = (stat >= 0).mean()
    out["wilcoxon_p"] = wilcoxon(diff_week).pvalue if np.any(diff_week != 0) else 1.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", type=Path, default=Path("reports/4_final/tables"))
    ap.add_argument("--out", type=Path, default=Path("reports/7_diagnosis"))
    args = ap.parse_args()
    tab = args.out / "tables"
    tab.mkdir(parents=True, exist_ok=True)

    rows = []
    for split in ("train_sample", "validation", "test"):
        df = pd.read_csv(args.final / f"final_{split}_episodes.csv")
        rows += [{"split": split, **paired(df, a, b)} for a, b in PAIRS]
    t = pd.DataFrame(rows)
    t.round(4).to_csv(tab / "paired_ci_final.csv", index=False)

    irows = []
    for f in sorted(tab.glob("intervention_*__shape-*__level-*_episodes.csv")):
        base, shape, level = re.match(r"intervention_(.+)__shape-(.+)__level-(.+)_episodes", f.stem).groups()
        df = pd.read_csv(f)
        irows += [{"base": base, "shape": shape, "level": level, **paired(df, a, b)} for a, b in INTERVENTION_PAIRS]
    if irows:
        pd.DataFrame(irows).round(4).to_csv(tab / "paired_ci_intervention.csv", index=False)

    cols = ["split", "a", "b", "mean_diff", "ci95_lo_iid", "ci95_hi_iid", f"ci95_lo_block{BLOCK}",
            f"ci95_hi_block{BLOCK}", "a_cheaper_share", "wilcoxon_p"]
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_rows", 100):
        print(t[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
