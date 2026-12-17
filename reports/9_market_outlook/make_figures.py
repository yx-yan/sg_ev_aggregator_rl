"""Figures for the market outlook report. English labels, PPT palette (Arial, white background).

Primary controller: MPC (profile7 forecast), the realistic controller from reports/6_services.
Reference controllers: MPC (realised prices) and the perfect-foresight LP.

Run: PYTHONPATH=src python reports/9_market_outlook/make_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

NAVY, BLUE, ORANGE = "#1B365D", "#0F6CBD", "#D55E00"  # totals / adds value / reduces value (CVD-safe)
INK, INK2, MUTED = "#1A1A1A", "#4D4D4D", "#8C8C8C"
HERE = Path(__file__).resolve().parent
TAB, FIG = HERE / "tables", HERE / "figures"
plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "none", "axes.unicode_minus": True})

STEPS = ["smart+IL", "+regulation", "+V2G", "+DR", "+peak"]
# row labels: today (total), four increments, full stack (total)
ROWS = ["Today:\nsmart charging + IL", "+ Regulation", "+ V2G", "+ DR", "+ Peak tariff", "Full stack"]
# island x ticks
LABELS = ["Smart charging\n+ IL (today)", "+ Regulation", "+ V2G", "+ DR", "Full stack\n(+ peak tariff)"]
PANELS = [("MPC_profile7", "MPC (profile7 forecast)", "main case"),
          ("MPC_perfect", "MPC (realised prices)", "reference"),
          ("LP_open", "Perfect-foresight LP", "reference")]
MINUS = "−"


def load_waterfall():
    a = pd.read_csv(TAB / "waterfall_test_summary.csv")
    b = pd.read_csv(TAB / "waterfall_test_summary_profile7only.csv")
    return pd.concat([a, b], ignore_index=True)


def waterfall_values(wf, controller):
    """Value to the aggregator vs uncontrolled charging (B1), S$/port/day; positive = adds value.

    Returns (today, steps, full): `today` is the value of smart charging + IL, steps[k] is the value added by opening
    regulation, V2G, DR, peak tariff in turn, and `full` = today + sum(steps) is the full-stack value.
    """
    b1 = wf.loc[wf.controller == "B1", "net_cost_per_port_day_sgd"].iloc[0]
    sub = wf[(wf.controller == controller) & (wf.case.isin(STEPS))].copy()
    sub["case"] = pd.Categorical(sub["case"], STEPS, ordered=True)
    levels = b1 - sub.sort_values("case")["net_cost_per_port_day_sgd"].to_numpy()
    return levels[0], levels[1:] - levels[:-1], levels[-1]


def fmt_step(d):
    return f"{d:+.3f}".replace("-", MINUS)


def waterfall(path, figsize, dpi, fs, svg=False):
    """Horizontal waterfall: one panel per controller, category labels and value axis shared across panels."""
    wf = load_waterfall()
    b1 = wf.loc[wf.controller == "B1", "net_cost_per_port_day_sgd"].iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=figsize, sharey=True, sharex=True, facecolor="white")
    h, nrow = 0.6, len(ROWS)
    for ax, (ctl, title, role) in zip(axes, PANELS, strict=True):
        today, steps, full = waterfall_values(wf, ctl)
        ax.barh(0, today, height=h, color=NAVY, zorder=3)
        ax.text(today + 0.03, 0, f"{today:.3f}", va="center", fontsize=fs, fontweight="bold", color=INK)
        run = today
        for i, d in enumerate(steps, start=1):
            ax.barh(i, max(abs(d), 0.006), left=min(run, run + d), height=h, color=BLUE if d >= 0 else ORANGE, zorder=3)
            ax.text(max(run, run + d) + 0.03, i, fmt_step(d), va="center", fontsize=fs, fontweight="bold", color=INK)
            ax.plot([run, run], [i - 1 + h / 2, i - h / 2], color=MUTED, lw=0.9, ls=(0, (2, 2)), zorder=2)
            run += d
        ax.plot([run, run], [nrow - 2 + h / 2, nrow - 1 - h / 2], color=MUTED, lw=0.9, ls=(0, (2, 2)), zorder=2)
        ax.barh(nrow - 1, full, height=h, color=NAVY, zorder=3)
        ax.text(full + 0.03, nrow - 1, f"{full:.3f}", va="center", fontsize=fs, fontweight="bold", color=INK)
        ax.axvline(0, color=INK2, lw=1.0, zorder=4)
        ax.set_title(title, fontsize=fs + 1, color=NAVY, fontweight="bold", loc="left", pad=fs + 8)
        ax.set_xlim(-0.02, 1.5)
        ax.set_ylim(nrow - 0.4, -0.6)
        ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1.0"])
        ax.set_yticks(range(nrow), ROWS, fontsize=fs, color=INK)
        ax.tick_params(axis="x", labelsize=fs - 1, colors=INK2, length=0)
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
        ax.set_facecolor("white")
        ax.text(0.0, 1.01, role, transform=ax.transAxes, fontsize=fs - 2, color=INK2, ha="left", va="bottom")
    fig.supxlabel(f"Value to the aggregator vs uncontrolled charging (S$ / port / day).  Positive = adds value; "
                  f"{MINUS} = reduces value.", fontsize=fs, color=INK2, x=0.55, y=0.02)
    handles = [Patch(color=NAVY, label="Cumulative total"), Patch(color=BLUE, label="Opening this service adds value"),
               Patch(color=ORANGE, label="Opening this service reduces value")]
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False, fontsize=fs - 1, labelcolor=INK2,
               bbox_to_anchor=(0.995, 0.865), handlelength=1.1, columnspacing=1.6)
    fig.text(0.005, 0.985, "Value of opening each service, in policy order", fontsize=fs + 4, color=NAVY,
             fontweight="bold", ha="left", va="top")
    fig.text(0.005, 0.93, f"Test period, 300 ports. Totals are measured against uncontrolled charging "
             f"(net cost S${b1:.2f} / port / day).", fontsize=fs - 1, color=INK2, ha="left", va="top")
    fig.subplots_adjust(left=0.15, right=0.99, top=0.74, bottom=0.13, wspace=0.06)
    fig.savefig(path, dpi=dpi, facecolor="white")
    if svg:
        fig.savefig(path.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


def island_scenarios(path, figsize, dpi, fs, svg=False):
    out = pd.read_csv(TAB / "outlook_scenarios.csv")
    ports = pd.read_csv(TAB / "scenario_assumptions.csv").set_index("scenario")["public_ports"]
    col = "island_value_public_ports_sgd_mn_yr"
    fig, ax = plt.subplots(figsize=figsize, facecolor="white")

    def series(sc, ctl):
        sub = out[(out.scenario == sc) & (out.controller == ctl)].copy()
        sub["case"] = pd.Categorical(sub["case"], STEPS, ordered=True)
        return sub.sort_values("case")[col].to_numpy()

    ref = series("Mid", "MPC (realised prices)")
    ax.plot(range(5), ref, marker="s", ms=5, lw=1.6, ls=(0, (4, 2)), color=MUTED, zorder=2)
    # Low / Mid / High are ordered, so one hue light -> dark (Low lighter, High = PPT navy)
    ends = [(ref[-1], f"Mid, realised-price MPC\n(reference)  {ref[-1]:.1f}", INK2, False)]
    for sc, color in zip(["Low", "Mid", "High"], ["#5B9BD5", BLUE, NAVY], strict=True):
        y = series(sc, "MPC (profile7 forecast)")
        ax.plot(range(5), y, marker="o", ms=7, lw=2.6, color=color, zorder=3, markeredgecolor="white",
                markeredgewidth=1.2)
        ends.append((y[-1], f"{sc} ({ports[sc] / 1000:.0f}k public ports)  {y[-1]:.1f}", INK, True))
    for y, text, color, bold in ends:
        ax.annotate(text, (4, y), textcoords="offset points", xytext=(12, 0), va="center", fontsize=fs,
                    color=color, fontweight="bold" if bold else "normal", annotation_clip=False)
    ax.axhline(0, color=INK2, lw=1.0, zorder=1)
    ax.set_xticks(range(5), LABELS, fontsize=fs, color=INK)
    ax.set_xlim(-0.25, 4.1)
    ax.set_ylim(-0.3, 3.3)
    ax.tick_params(axis="y", labelsize=fs - 1, colors=INK2, length=0)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Value vs smart charging + IL today\n(M S$ / year; positive = adds value)",
                  fontsize=fs, color=INK2)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title("Singapore 2030: cumulative value of opening services (public ports)", fontsize=fs + 3, color=NAVY,
                 fontweight="bold", loc="left", pad=12, x=-0.08)
    fig.text(0.005, 0.015, "Solid lines: profile7-forecast MPC, test-period value per port extrapolated to each "
             "scenario's port count.", fontsize=fs - 2, color=INK2, ha="left", va="bottom")
    fig.subplots_adjust(left=0.1, right=0.72, top=0.88, bottom=0.2)
    fig.savefig(path, dpi=dpi, facecolor="white")
    if svg:
        fig.savefig(path.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    waterfall(FIG / "policy_waterfall.png", figsize=(12, 5.4), dpi=200, fs=11)
    # slide version: 16:9 content area, 300 dpi PNG + SVG
    waterfall(FIG / "policy_waterfall_slide.png", figsize=(12, 6.75), dpi=300, fs=13, svg=True)
    island_scenarios(FIG / "island_2030_scenarios.png", figsize=(11, 5.4), dpi=200, fs=11)
    print("figures written")
