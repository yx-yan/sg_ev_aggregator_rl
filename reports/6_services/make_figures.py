"""Figures and diagnostic tables for reports/6_services/2026-12-21_m3b_dual_fix.md.

1. m3b_dual_curves.png      2x2 comparison of old M3 (plain dual step, lr=0.5, lam0=0) vs M3b (budget-normalised
                            bounded dual step, lr=0.25, lam0=1): multipliers lambda_unmet, lambda_shortfall and
                            per-step constraint costs over 5M training steps.
2. m3b_train_eval_gap.png   Why training rollouts stay near/below the 0.05 kWh/step budget while deterministic
                            validation exceeds it: late-training trajectories (left) and a controlled 2x3
                            stochastic-vs-deterministic decomposition across 2025 train, 2025 price-scaled train
                            and 2026 Q1 validation episodes (right).

When the trained runs exist under runs_dir("ppo"), their logs and the stochastic-vs-deterministic diagnostic are
first exported to committed CSVs in reports/6_services/tables/; plotting reads only those committed CSVs.

Run from the repository root:
    PYTHONPATH=src python reports/6_services/make_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sg_ev_rl.market.paths import runs_dir  # noqa: E402

HERE = Path(__file__).resolve().parent
TAB, FIG = HERE / "tables", HERE / "figures"
NAVY, BLUE, ORANGE, TEAL = "#1B365D", "#0F6CBD", "#D55E00", "#1BAF7A"
INK, INK2, MUTED, GRID = "#1A1A1A", "#4D4D4D", "#8C8C8C", "#E6E5E0"
METHOD_COLOR = {"M3": ORANGE, "M3b": BLUE}
SEED_STYLE = {0: "-", 1: "--", 2: ":"}
BUDGET = 0.05
LAM_MAX = 20.0
plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "none", "axes.unicode_minus": True})


def style(ax, fs=10):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=fs - 1)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def export_training_logs():
    root = runs_dir("ppo")
    need = [root / f"{stem}_seed{s}" / fn
            for stem in ("ppo_services_m3", "ppo_services_m3b")
            for s in (0, 1, 2)
            for fn in ("lagrange_log.csv", "validation_log.csv")]
    if not all(p.exists() for p in need):
        return
    dual_rows, val_rows = [], []
    for tag, stem in (("M3", "ppo_services_m3"), ("M3b", "ppo_services_m3b")):
        for s in (0, 1, 2):
            d = root / f"{stem}_seed{s}"
            ll = pd.read_csv(d / "lagrange_log.csv")
            dual_rows.append(ll.assign(method=tag, seed=s))
            vl = pd.read_csv(d / "validation_log.csv").drop(columns=["wall_s"], errors="ignore")
            val_rows.append(vl.assign(method=tag, seed=s))
    cols_d = ["method", "seed", "timesteps", "unmet_per_step", "lambda_unmet", "shortfall_per_step", "lambda_shortfall"]
    pd.concat(dual_rows, ignore_index=True)[cols_d].round(6).to_csv(TAB / "m3_dual_curves.csv", index=False)
    cols_v = ["method", "seed", "timesteps", "val_net_per_port_day",
              "val_unmet_ontime_per_step", "val_shortfall_per_step"]
    pd.concat(val_rows, ignore_index=True)[cols_v].round(6).to_csv(TAB / "m3_validation_curves.csv", index=False)


def export_gap_decomposition(force: bool = False):
    out_csv = TAB / "m3_gap_decomposition.csv"
    root = runs_dir("ppo")
    models_exist = all((root / f"{stem}_seed{s}" / f"{ck}.zip").exists()
                       for stem in ("ppo_services_m3", "ppo_services_m3b")
                       for s in (0, 1, 2) for ck in ("best_model", "final_model"))
    if out_csv.exists() and not force:
        return
    if not models_exist:
        return

    import torch
    from stable_baselines3 import PPO

    from sg_ev_rl.rl.common import load_context
    from sg_ev_rl.rl.service_common import env_config, service_episodes, service_sampler
    from sg_ev_rl.sim.service_env import ServiceEnv, settle_service

    ctx = load_context()
    cfg = env_config({"method": "M3", "reward_scale_sgd": 20.0,
                      "unmet_penalty_sgd_per_kwh": 0.0, "shortfall_penalty_sgd_per_kwh": 0.0})
    trn_eps = service_episodes(ctx, "train", 300, 7)[::2]  # 26 biweekly weeks across all of 2025
    sampler = service_sampler(ctx, 300, 7, price_scale={"usep": [0.7, 1.6], "conres": [0.4, 2.5]})
    rng = np.random.default_rng(20261221)
    trn_sampled = [sampler(rng) for _ in range(24)]  # exact training rollout distribution
    val_eps = service_episodes(ctx, "validation", 300, 7)
    episode_sets = [("train_2025_year", trn_eps), ("train_sampler_scaled", trn_sampled), ("validation_2026Q1", val_eps)]

    def run_eval(model, eps, deterministic: bool, draws: int):
        steps = sum(ep.n_steps for ep in eps)
        nets, unmets, shorts, ilmws = [], [], [], []
        for d in range(draws):
            torch.manual_seed(200 + d)
            np.random.seed(200 + d)
            kpis = []
            for ep in eps:
                env = ServiceEnv([ep], cfg)
                obs, _ = env.reset(seed=0, options={"episode": ep})
                done, sh = False, 0.0
                while not done:
                    act, _ = model.predict(obs, deterministic=deterministic)
                    obs, _, done, _, info = env.step(act)
                    sh += info["shortfall_kwh"]
                kpis.append({**settle_service(env.core), "shortfall_kwh": sh})
            nets.append(np.mean([r["net_cost_per_port_day_sgd"] for r in kpis]))
            unmets.append(np.sum([r["unmet_ontime_kwh"] for r in kpis]) / steps)
            shorts.append(np.sum([r["shortfall_kwh"] for r in kpis]) / steps)
            ilmws.append(np.mean([r["il_mw"] for r in kpis]))
        return {
            "net_cost_per_port_day_sgd": float(np.mean(nets)),
            "unmet_per_step_kwh": float(np.mean(unmets)),
            "shortfall_per_step_kwh": float(np.mean(shorts)),
            "il_mw": float(np.mean(ilmws)),
        }

    rows = []
    for tag, stem in (("M3", "ppo_services_m3"), ("M3b", "ppo_services_m3b")):
        for ckpt in ("best_model", "final_model"):
            for s in (0, 1, 2):
                model = PPO.load(root / f"{stem}_seed{s}" / ckpt, device="cpu")
                std = np.exp(model.policy.log_std.detach().cpu().numpy())
                for ep_name, eps in episode_sets:
                    for det, mode, draws in ((False, "stochastic", 2), (True, "deterministic", 1)):
                        res = run_eval(model, eps, deterministic=det, draws=draws)
                        rows.append({
                            "method": tag, "checkpoint": ckpt, "seed": s,
                            "dataset": ep_name, "policy_mode": mode,
                            **res,
                            "std_u": float(std[0]), "std_w": float(std[1]),
                            "std_v": float(std[2]), "std_g": float(std[3]),
                        })
    pd.DataFrame(rows).round(6).to_csv(out_csv, index=False)


def fig_dual_curves():
    dual = pd.read_csv(TAB / "m3_dual_curves.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), facecolor="white", sharex=True)
    fig.subplots_adjust(left=0.075, right=0.97, top=0.84, bottom=0.10, wspace=0.22, hspace=0.24)
    fs = 10.5

    lam0 = {"M3": 0.0, "M3b": 1.0}
    for col, (lcol, title) in enumerate([
        ("lambda_unmet", "a) Dual multiplier $\\lambda_{\\mathrm{unmet}}$ (on-time departure unmet energy)"),
        ("lambda_shortfall", "b) Dual multiplier $\\lambda_{\\mathrm{shortfall}}$ (IL + regulation shortfall)"),
    ]):
        ax = axes[0, col]
        for method in ("M3", "M3b"):
            sub = dual[dual["method"] == method]
            for s, d in sub.groupby("seed"):
                x = np.r_[0.0, d["timesteps"].to_numpy() / 1e6]
                y = np.r_[lam0[method], d[lcol].to_numpy()]
                lbl = ("Old M3 (plain, lr=0.5, $\\lambda_0$=0)" if method == "M3"
                       else "M3b (normalized, lr=0.25, $\\lambda_0$=1)") if (s == 0 and col == 0) else None
                ax.plot(x, y, color=METHOD_COLOR[method], linestyle=SEED_STYLE[s], linewidth=1.8, alpha=0.9, label=lbl)
        ax.axhline(LAM_MAX, color=MUTED, linewidth=1.0, linestyle=(0, (3, 2)))
        ax.text(0.08, LAM_MAX - 1.3, "ceiling $\\lambda_{\\max}$ = 20", fontsize=fs - 2, color=INK2)
        ax.set_ylim(-0.6, 21.4)
        ax.set_ylabel("Multiplier (S$ / kWh)", fontsize=fs, color=INK)
        ax.set_title(title, fontsize=fs, color=NAVY, fontweight="bold", loc="left", pad=6)
        style(ax, fs)

    axes[0, 0].legend(frameon=False, fontsize=fs - 1, loc="lower right")

    for col, (vcol, title) in enumerate([
        ("unmet_per_step", "c) Training rollout on-time unmet energy (10-rollout rolling mean)"),
        ("shortfall_per_step", "d) Training rollout IL + regulation shortfall (10-rollout rolling mean)"),
    ]):
        ax = axes[1, col]
        for method in ("M3", "M3b"):
            sub = dual[dual["method"] == method]
            for s, d in sub.groupby("seed"):
                x = d["timesteps"].to_numpy() / 1e6
                y = d[vcol].rolling(10, min_periods=1).mean().to_numpy()
                ax.plot(x, np.maximum(y, 1e-3), color=METHOD_COLOR[method], linestyle=SEED_STYLE[s],
                        linewidth=1.7, alpha=0.9)
        ax.axhline(BUDGET, color=NAVY, linewidth=1.2, linestyle="--")
        ax.text(0.10, BUDGET * 0.52, "budget = 0.05 kWh / step (~16.8 kWh / week)",
                fontsize=fs - 2, color=NAVY, fontweight="bold")
        ax.set_yscale("log")
        ax.set_ylim(0.01, 60.0)
        ax.set_xlim(0.0, 5.05)
        ax.set_xlabel("PPO training steps (millions)", fontsize=fs, color=INK)
        ax.set_ylabel("Violation (kWh / step, log scale)", fontsize=fs, color=INK)
        ax.set_title(title, fontsize=fs, color=NAVY, fontweight="bold", loc="left", pad=6)
        style(ax, fs)

    fig.text(0.015, 0.965, "PPO-Lagrangian dual dynamics: bounded budget-normalised update (M3b) vs plain update (M3)",
             fontsize=13.5, color=NAVY, fontweight="bold", va="top")
    fig.text(0.015, 0.915,
             "Old M3 hits $\\lambda_{\\max}$ = 20 in 2–3 rollouts (<50k steps) and stays pinned. M3b ramps linearly "
             "over 1.25M steps and brings $\\lambda_{\\mathrm{unmet}}$ down to 14.0–14.6 once unmet < budget.",
             fontsize=9.5, color=INK2, va="top")
    fig.text(0.015, 0.015,
             "Line style = seed (solid 0, dashed 1, dotted 2); 300 ports, 7-day episodes, 8 parallel envs.",
             fontsize=8.5, color=INK2)
    fig.savefig(FIG / "m3b_dual_curves.png", dpi=200, facecolor="white")
    plt.close(fig)


def fig_train_eval_gap():
    dual = pd.read_csv(TAB / "m3_dual_curves.csv")
    val = pd.read_csv(TAB / "m3_validation_curves.csv")
    gap = pd.read_csv(TAB / "m3_gap_decomposition.csv")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.8, 5.1), facecolor="white",
                                 gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.subplots_adjust(left=0.065, right=0.975, top=0.77, bottom=0.15, wspace=0.25)
    fs = 10.5

    # Left: M3b 1M-5M training rollout (stochastic) vs validation (deterministic), 3-seed mean + min-max band
    d_m3b = dual[(dual["method"] == "M3b") & (dual["timesteps"] >= 1_000_000)].copy()
    d_m3b["u_smooth"] = d_m3b.groupby("seed")["unmet_per_step"].transform(lambda s: s.rolling(10, min_periods=1).mean())
    d_m3b["s_smooth"] = d_m3b.groupby("seed")["shortfall_per_step"].transform(
        lambda s: s.rolling(10, min_periods=1).mean()
    )
    v_m3b = val[(val["method"] == "M3b") & (val["timesteps"] >= 1_000_000)]

    for df_src, col, color, ls, lbl in [
        (d_m3b, "u_smooth", BLUE, "--", "Unmet: train rollout (stochastic, 2025 scaled)"),
        (v_m3b, "val_unmet_ontime_per_step", BLUE, "-", "Unmet: validation eval (deterministic, 2026 Q1)"),
        (d_m3b, "s_smooth", ORANGE, "--", "Shortfall: train rollout (stochastic, 2025 scaled)"),
        (v_m3b, "val_shortfall_per_step", ORANGE, "-", "Shortfall: validation eval (deterministic, 2026 Q1)"),
    ]:
        g = df_src.groupby("timesteps")[col].agg(["mean", "min", "max"]).reset_index()
        x = g["timesteps"].to_numpy() / 1e6
        a1.plot(x, g["mean"], color=color, linestyle=ls, linewidth=2.0, label=lbl)
        a1.fill_between(x, g["min"], g["max"], color=color, alpha=0.10 if ls == "--" else 0.16)

    a1.axhline(BUDGET, color=NAVY, linewidth=1.2, linestyle=":")
    a1.text(1.05, BUDGET - 0.012, "budget 0.05 kWh/step", fontsize=fs - 1.5, color=NAVY, fontweight="bold")
    a1.set_xlim(1.0, 5.02)
    a1.set_ylim(0.0, 0.30)
    a1.set_xlabel("PPO training steps (millions)", fontsize=fs, color=INK)
    a1.set_ylabel("Constraint cost (kWh / step)", fontsize=fs, color=INK)
    a1.set_title("a) M3b late-training gap (3-seed mean & range)", fontsize=fs, color=NAVY,
                 fontweight="bold", loc="left", pad=6)
    a1.legend(frameon=False, fontsize=8.3, loc="upper right")
    style(a1, fs)

    # Right: Controlled decomposition on M3b selected checkpoints (best_model)
    sub = gap[(gap["method"] == "M3b") & (gap["checkpoint"] == "best_model")]
    datasets = [("train_2025_year", "2025 full year\n(26w, raw)"),
                ("train_sampler_scaled", "2025 sampler\n(24w, scaled)"),
                ("validation_2026Q1", "2026 Q1 val\n(12w, raw)")]
    x_base = np.arange(len(datasets))
    specs = [
        ("unmet_per_step_kwh", "stochastic", -0.27, 0.16, "#87B6E5", "Unmet (stochastic)"),
        ("unmet_per_step_kwh", "deterministic", -0.10, 0.16, BLUE, "Unmet (deterministic)"),
        ("shortfall_per_step_kwh", "stochastic", 0.10, 0.16, "#F0A574", "Shortfall (stochastic)"),
        ("shortfall_per_step_kwh", "deterministic", 0.27, 0.16, ORANGE, "Shortfall (deterministic)"),
    ]
    for metric, mode, offset, width, color, lbl in specs:
        means, los, his = [], [], []
        for ds_key, _ in datasets:
            vals = sub[(sub["dataset"] == ds_key) & (sub["policy_mode"] == mode)][metric].to_numpy()
            means.append(vals.mean())
            los.append(vals.mean() - vals.min())
            his.append(vals.max() - vals.mean())
        a2.bar(x_base + offset, means, width=width, color=color, label=lbl, zorder=3)
        a2.errorbar(x_base + offset, means, yerr=[los, his], fmt="none", ecolor=INK, elinewidth=1.1,
                    capsize=2.5, zorder=4)

    a2.axhline(BUDGET, color=NAVY, linewidth=1.2, linestyle=":")
    a2.text(0.47, BUDGET + 0.006, "budget 0.05", fontsize=fs - 1.5, color=NAVY, fontweight="bold", ha="center")
    a2.set_xticks(x_base, [lbl for _, lbl in datasets])
    a2.set_ylim(0.0, 0.22)
    a2.set_ylabel("Constraint cost (kWh / step)", fontsize=fs, color=INK)
    a2.set_title("b) Same M3b checkpoints: policy mode vs market period", fontsize=fs, color=NAVY,
                 fontweight="bold", loc="left", pad=6)
    a2.legend(frameon=False, fontsize=8.3, loc="upper left")
    style(a2, fs)

    fig.text(0.015, 0.96, "Why training satisfies the budget while deterministic validation violates it",
             fontsize=13.5, color=NAVY, fontweight="bold", va="top")
    fig.text(0.015, 0.90,
             "On the same episodes, deterministic actions violate LESS than stochastic ones (clipping removes "
             "Gaussian tail offers).\nThe breach comes from 2025 → 2026 reserve-price regime shift "
             "(CONRESA > 100 S$/MWh: 1.5% in 2025 → 5.2% in 2026 Q1).",
             fontsize=9.3, color=INK2, va="top")
    fig.text(0.015, 0.02,
             "Right panel: M3b best_model (3 seeds; bars = seed mean, whiskers = seed min–max) evaluated without "
             "retraining.",
             fontsize=8.5, color=INK2)
    fig.savefig(FIG / "m3b_train_eval_gap.png", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    export_training_logs()
    export_gap_decomposition()
    fig_dual_curves()
    fig_train_eval_gap()


if __name__ == "__main__":
    main()
