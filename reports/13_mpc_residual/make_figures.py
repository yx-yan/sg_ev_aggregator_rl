"""Figures for reports/13_mpc_residual (validation weeks only; no test-period data).

1. checkpoint_curves.png       validation net cost of every checkpoint of the 6 runs, with qr_median and the
                               perfect-price MPC as horizontal references
2. residual_actions.png        distribution of the chosen residual's actions, and the mean action by the 7-day
                               USEP percentile (outside fallback steps)
3. mpc_residual_slide.png/.svg both panels side by side, 16:9, larger type, for PPT v4

Colours and font follow reports/9_market_outlook/make_figures.py (the PPT palette; BLUE / ORANGE pass the
categorical palette check, CVD dE 24). The step-level action log is in runs/mpc_residual/ (not in Git); when it
exists, it is first summarised into tables/step3_action_hist.csv and tables/step3_action_by_price_decile.csv, and
the figures read only the committed tables.

Run from the repository root:  PYTHONPATH=src python reports/13_mpc_residual/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
TAB, FIG = HERE / "tables", HERE / "figures"
STEPS = HERE.parents[1] / "runs" / "mpc_residual" / "step3_validation_steps.csv.gz"
NAVY, BLUE, ORANGE = "#1B365D", "#0F6CBD", "#D55E00"
INK, INK2, MUTED, GRID = "#1A1A1A", "#4D4D4D", "#8C8C8C", "#E6E5E0"
RHO_COLOR = {0.25: BLUE, 0.5: ORANGE}
SEED_STYLE = {0: "-", 1: "--", 2: ":"}
plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "none", "axes.unicode_minus": True})

HIST_EDGES = np.round(np.arange(-0.6, 0.6001, 0.04), 2)
DECILES = np.linspace(0, 1, 11)


def summarise_steps():
    """Small committed tables from the step log of the chosen configuration."""
    if not STEPS.exists():
        return
    sel = json.loads((TAB / "selected.json").read_text())["selected"]
    s = pd.read_csv(STEPS)
    s = s[(s["gate"] == sel["gate"]) & (~s["gated"])]
    rows = []
    for seed, d in s.groupby("seed"):
        counts, _ = np.histogram(d["a"], HIST_EDGES)
        rows += [{"seed": seed, "lo": lo, "hi": hi, "count": int(c)}
                 for lo, hi, c in zip(HIST_EDGES[:-1], HIST_EDGES[1:], counts, strict=True)]
    pd.DataFrame(rows).to_csv(TAB / "step3_action_hist.csv", index=False)
    s = s.assign(decile=np.clip(np.digitize(s["usep_pct_7d"], DECILES[1:-1]), 0, 9))
    dec = (s.groupby(["seed", "decile"]).agg(mean_a=("a", "mean"), steps=("a", "size")).reset_index())
    dec.to_csv(TAB / "step3_action_by_price_decile.csv", index=False)


def style(ax, fs):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=fs - 1)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def references():
    s = pd.read_csv(TAB / "step3_validation_summary.csv").set_index("policy")["net_per_port_day"]
    return s["B4_mpc_qr_median_aggregate"], s["B4_mpc_perfect_aggregate"]


def curves_panel(ax, fs):
    c = pd.read_csv(TAB / "step3_validation_curves.csv")
    qr, perfect = references()
    for (rho, seed), d in c.groupby(["rho", "seed"]):
        x = np.r_[0, d["timesteps"].to_numpy() / 1e6]
        y = np.r_[qr, d["net_per_port_day"].to_numpy()]  # 0 steps: zero-initialised policy = pure qr_median MPC
        ax.plot(x, y, color=RHO_COLOR[rho], linestyle=SEED_STYLE[seed], linewidth=2)
    ax.axhline(qr, color=NAVY, linewidth=1.0)
    ax.axhline(perfect, color=MUTED, linewidth=1.2, linestyle=(0, (1, 2)))
    ax.text(1.02, qr, f"qr_median MPC {qr:.3f}", color=INK, fontsize=fs - 1, va="center",
            transform=ax.get_yaxis_transform())
    ax.text(1.02, perfect, f"perfect-price MPC {perfect:.3f}", color=INK2, fontsize=fs - 1, va="center",
            transform=ax.get_yaxis_transform())
    last = c[c["timesteps"] == c["timesteps"].max()].groupby("rho")["net_per_port_day"].mean()
    for rho, y in last.items():
        ax.text(1.02, y, f"ρ = {rho:g} (3 seeds)", color=INK, fontsize=fs - 1, va="center", fontweight="bold",
                transform=ax.get_yaxis_transform())
        ax.plot([1.005, 1.015], [y, y], color=RHO_COLOR[rho], linewidth=3, transform=ax.get_yaxis_transform(),
                clip_on=False)
    ax.set_xlim(0, 1.01)
    ax.set_xlabel("PPO training steps (millions)", fontsize=fs, color=INK)
    ax.set_ylabel("Validation net cost (S$ / port / day)", fontsize=fs, color=INK)
    style(ax, fs)


def actions_panel(ax, fs):
    dec = pd.read_csv(TAB / "step3_action_by_price_decile.csv")
    x = np.arange(10) + 0.5
    for seed, d in dec.groupby("seed"):
        ax.plot(x[d["decile"]], d["mean_a"], color=BLUE, linestyle=SEED_STYLE[seed], linewidth=2, marker="o",
                markersize=5)
    ax.axhline(0, color=NAVY, linewidth=1.0)
    ax.text(10.15, 0, "pure MPC", color=INK, fontsize=fs - 1, va="center")
    ax.set_xlim(0, 10)
    ax.set_xticks(range(0, 11, 2), [f"{v:.1f}" for v in DECILES[::2]])
    ax.set_xlabel("USEP percentile within the last 7 days", fontsize=fs, color=INK)
    ax.set_ylabel("Mean residual action a (chosen model)", fontsize=fs, color=INK)
    style(ax, fs)


def hist_panel(ax, fs):
    h = pd.read_csv(TAB / "step3_action_hist.csv")
    tot = h.groupby(["lo", "hi"])["count"].sum().reset_index()
    share = tot["count"] / tot["count"].sum() * 100
    ax.bar(tot["lo"], share, width=0.04 * 0.9, align="edge", color=BLUE)
    ax.axvline(0, color=NAVY, linewidth=1.0)
    ax.set_xlim(-0.6, 0.6)
    ax.set_xlabel("Residual action a (share of ±ρ · band)", fontsize=fs, color=INK)
    ax.set_ylabel("Share of steps (%)", fontsize=fs, color=INK)
    style(ax, fs)


def seed_note(fig, fs, y, actions=True):
    extra = "; steps under the q95 fallback are excluded from the action panels" if actions else ""
    note = "Line style = seed (solid 0, dashed 1, dotted 2). Validation weeks only (2026 Q1, 12 weeks)"
    fig.text(0.01, y, f"{note}{extra}.", fontsize=fs - 2, color=INK2)


def main():
    FIG.mkdir(exist_ok=True)
    summarise_steps()
    qr, _ = references()

    fig, ax = plt.subplots(figsize=(9, 5), facecolor="white")
    fig.subplots_adjust(left=0.1, right=0.7, top=0.85, bottom=0.13)
    curves_panel(ax, 11)
    fig.text(0.01, 0.97, "Validation net cost of each saved checkpoint", fontsize=14, color=NAVY,
             fontweight="bold", va="top")
    fig.text(0.01, 0.915, "6 runs: ρ = 0.25 or 0.5, × 3 seeds; step 0 is the zero-initialised policy (= qr_median MPC)",
             fontsize=10, color=INK2, va="top")
    seed_note(fig, 11, 0.015, actions=False)
    fig.savefig(FIG / "checkpoint_curves.png", dpi=200, facecolor="white")
    plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8), facecolor="white")
    fig.subplots_adjust(left=0.07, right=0.88, top=0.83, bottom=0.15, wspace=0.3)
    hist_panel(a1, 11)
    actions_panel(a2, 11)
    fig.text(0.01, 0.97, "Actions of the chosen residual (ρ = 0.25, 100k-step checkpoints, q95 fallback)",
             fontsize=14, color=NAVY, fontweight="bold", va="top")
    fig.text(0.01, 0.915, "Left: all 3 seeds pooled. Right: mean action by how high the current price is "
             "for the last 7 days (a < 0: charge less than the MPC plans)", fontsize=10, color=INK2, va="top")
    seed_note(fig, 11, 0.015)
    fig.savefig(FIG / "residual_actions.png", dpi=200, facecolor="white")
    plt.close(fig)

    # slide: 16:9
    fs = 13
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.33, 7.5), facecolor="white",
                                 gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.07, right=0.89, top=0.8, bottom=0.14, wspace=0.62)
    curves_panel(a1, fs)
    actions_panel(a2, fs)
    a1.set_title("Training longer made it worse", fontsize=fs + 1, color=NAVY, fontweight="bold", loc="left",
                 pad=10)
    a2.set_title("Small moves, against the price: less when cheap", fontsize=fs + 1, color=NAVY, fontweight="bold",
                 loc="left", pad=10)
    sel = json.loads((TAB / "selected.json").read_text())["validation"]
    fig.text(0.01, 0.97, "MPC + RL residual: no gain over the MPC on the validation weeks", fontsize=fs + 7,
             color=NAVY, fontweight="bold", va="top")
    lo, hi = sel["ci95_block3"]
    fig.text(0.01, 0.9, f"Chosen residual {sel['net_per_port_day']:.4f} vs qr_median MPC {qr:.4f} S$/port/day "
             f"(+{-sel['improvement']:.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}]); threshold was −0.010. "
             "Test weeks not run, by design.", fontsize=fs - 1, color=INK2, va="top")
    seed_note(fig, fs, 0.02)
    fig.savefig(FIG / "mpc_residual_slide.png", dpi=300, facecolor="white")
    fig.savefig(FIG / "mpc_residual_slide.svg", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
