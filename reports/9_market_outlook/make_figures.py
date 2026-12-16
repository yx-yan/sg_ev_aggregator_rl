"""Figures for the market outlook report. English labels, PPT palette, style from experiments/style.py.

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
LABELS = ["Smart charging\n+ IL (today)", "+ Regulation", "+ V2G", "+ DR", "+ Peak tariff"]


def waterfall():
    wf = pd.read_csv(TAB / "waterfall_test_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    panels = [("MPC_perfect", "Rolling MPC"), ("LP_open", "Perfect-foresight LP")]
    for ax, (ctl, title) in zip(axes, panels, strict=True):
        sub = wf[(wf.controller == ctl) & (wf.case.isin(STEPS))].copy()
        sub["case"] = pd.Categorical(sub["case"], STEPS, ordered=True)
        sub = sub.sort_values("case")
        vals = sub["net_cost_per_port_day_sgd"].values
        steps_v = -(vals[1:] - vals[:-1])  # positive = saving
        cum = vals[0] - vals[1:]
        for i, d in enumerate(steps_v):
            ax.bar(i, d, color=BLUE if d >= 0 else RED, width=0.58)
            ax.text(i, d + (0.012 if d >= 0 else -0.012), f"{d:+.3f}", ha="center",
                    va="bottom" if d >= 0 else "top", fontsize=11, color=INK, fontweight="bold")
        ax.plot(range(4), cum, color=NAVY, lw=2.2, marker="o", ms=6, label="Cumulative saving")
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(range(4), [lab.replace("\n", " ") for lab in LABELS[1:]], fontsize=10, color=INK2)
        ax.set_title(f"{title}\n{vals[0]:.2f} → {vals[-1]:.2f} S$/port/day", fontsize=12, color=NAVY,
                     fontweight="bold", loc="left")
        ax.set_ylim(-0.06, 0.24)
        ax.legend(frameon=False, fontsize=10, loc="upper left")
        style_axes(ax)
    axes[0].set_ylabel("Saving vs previous step (S$ / port / day)", fontsize=10, color=INK2)
    fig.suptitle("Value of opening each service, in policy order (test period, 300 ports)",
                 fontsize=13, color=NAVY, fontweight="bold", x=0.015, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIG / "policy_waterfall.png", dpi=200)
    plt.close(fig)


def island_scenarios():
    out = pd.read_csv(TAB / "outlook_scenarios.csv")
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    for sc, color in zip(["Low", "Mid", "High"], ["#8EAADB", BLUE, NAVY], strict=True):
        sub = out[(out.scenario == sc) & (out.controller == "MPC")].copy()
        sub["case"] = pd.Categorical(sub["case"], STEPS, ordered=True)
        sub = sub.sort_values("case")
        y = sub["island_value_public_ports_sgd_mn_yr"].values
        ax.plot(range(5), y, marker="o", lw=2.2, color=color, label=f"{sc} scenario")
        ax.annotate(f"{y[-1]:.1f}", (4, y[-1]), textcoords="offset points", xytext=(8, 3),
                    fontsize=11, color=color, fontweight="bold")
    ax.set_xticks(range(5), LABELS, fontsize=9, color=INK2)
    ax.set_ylabel("Saving vs smart+IL (M S$ / year)", fontsize=10, color=INK2)
    ax.set_title("Singapore 2030: cumulative value of opening services (MPC, public ports)",
                 fontsize=12, color=NAVY, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=10)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIG / "island_2030_scenarios.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    waterfall()
    island_scenarios()
    print("figures written")
