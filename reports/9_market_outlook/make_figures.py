"""Figures for the market outlook report. English labels, PPT palette, style from experiments/style.py.

Primary controller: MPC (profile7 forecast), the realistic controller from reports/6_services.
Reference controllers: MPC (realised prices) and the perfect-foresight LP.

Run: PYTHONPATH=src python reports/9_market_outlook/make_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sg_ev_rl.experiments.style import INK, INK2, MUTED, style_axes

NAVY, BLUE, RED = "#1B365D", "#0F6CBD", "#C0504D"
HERE = Path(__file__).resolve().parent
TAB, FIG = HERE / "tables", HERE / "figures"
plt.rcParams["font.family"] = "Arial"

STEPS = ["smart+IL", "+regulation", "+V2G", "+DR", "+peak"]
LABELS = ["Smart charging\n+ IL (today)", "+ Regulation", "+ V2G", "+ DR", "Full stack\n(+ peak tariff)"]
PANELS = [("MPC_profile7", "MPC (profile7 forecast)"), ("MPC_perfect", "MPC (realised prices)"),
          ("LP_open", "Perfect-foresight LP")]


def load_waterfall():
    a = pd.read_csv(TAB / "waterfall_test_summary.csv")
    b = pd.read_csv(TAB / "waterfall_test_summary_profile7only.csv")
    return pd.concat([a, b], ignore_index=True)


def waterfall():
    wf = load_waterfall()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=False)
    for ax, (ctl, title) in zip(axes, PANELS, strict=True):
        sub = wf[(wf.controller == ctl) & (wf.case.isin(STEPS))].copy()
        sub["case"] = pd.Categorical(sub["case"], STEPS, ordered=True)
        vals = sub.sort_values("case")["net_cost_per_port_day_sgd"].values
        lo = vals.min() - 0.25
        ax.bar(0, vals[0] - lo, bottom=lo, color=NAVY, width=0.62)
        ax.text(0, vals[0] + 0.03, f"{vals[0]:.2f}", ha="center", fontsize=11, color=INK, fontweight="bold")
        for i in range(1, 5):
            d = vals[i - 1] - vals[i]  # positive = saving
            bottom = min(vals[i], vals[i - 1])
            ax.bar(i, max(abs(d), 0.004), bottom=bottom, color=BLUE if d >= 0 else RED, width=0.62)
            y = max(vals[i], vals[i - 1]) + 0.03
            ax.text(i, y, f"{d:+.3f}", ha="center", fontsize=10.5, color=INK, fontweight="bold")
            ax.plot([i - 0.69, i - 0.31], [vals[i - 1]] * 2, color=MUTED, lw=1.2, ls="--")
        ax.plot([4.31, 4.62], [vals[-1]] * 2, color=MUTED, lw=1.2, ls="--")
        ax.text(4, vals[4] - 0.09, f"{vals[4]:.2f}", ha="center", fontsize=11, color=INK, fontweight="bold")
        ax.set_xticks(range(5), LABELS, fontsize=9, color=INK2)
        ax.set_title(title, fontsize=13, color=NAVY, fontweight="bold", loc="left")
        ax.set_ylim(lo, vals.max() + 0.22)
        ax.set_xlim(-0.62, 4.68)
        style_axes(ax)
    axes[0].set_ylabel("Net cost (S$ / port / day)", fontsize=10, color=INK2)
    fig.suptitle("Value of opening each service, in policy order (test period, 300 ports)",
                 fontsize=14, color=NAVY, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIG / "policy_waterfall.png", dpi=200)
    plt.close(fig)


def island_scenarios():
    out = pd.read_csv(TAB / "outlook_scenarios.csv")
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    for sc, color in zip(["Low", "Mid", "High"], ["#8EAADB", BLUE, NAVY], strict=True):
        sub = out[(out.scenario == sc) & (out.controller == "MPC (profile7 forecast)")].copy()
        sub["case"] = pd.Categorical(sub["case"], STEPS, ordered=True)
        sub = sub.sort_values("case")
        y = sub["island_value_public_ports_sgd_mn_yr"].values
        ax.plot(range(5), y, marker="o", lw=2.4, color=color, label=f"{sc} scenario (profile7 MPC)")
        ax.annotate(f"{y[-1]:.1f}", (4, y[-1]), textcoords="offset points", xytext=(8, 3),
                    fontsize=11, color=color, fontweight="bold")
    sub = out[(out.scenario == "Mid") & (out.controller == "MPC (realised prices)")].copy()
    sub["case"] = pd.Categorical(sub["case"], STEPS, ordered=True)
    sub = sub.sort_values("case")
    ax.plot(range(5), sub["island_value_public_ports_sgd_mn_yr"].values, marker="s", ms=4, lw=1.4,
            ls="--", color=MUTED, label="Mid scenario (realised-price MPC, reference)")
    ax.set_xticks(range(5), LABELS, fontsize=9, color=INK2)
    ax.set_ylabel("Saving vs smart+IL (M S$ / year)", fontsize=10, color=INK2)
    ax.set_title("Singapore 2030: cumulative value of opening services (public ports)",
                 fontsize=12, color=NAVY, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=9.5)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIG / "island_2030_scenarios.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    waterfall()
    island_scenarios()
    print("figures written")
