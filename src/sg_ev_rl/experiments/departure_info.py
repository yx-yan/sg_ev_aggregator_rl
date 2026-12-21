"""Value of departure information: how much of the IL and smart-charging value survives when the operator does
not know when each car leaves, and how much a driver-declared departure (app input) wins back.

Same setting and episodes as reports/4_final (300 public ports, 7-day episodes, smart charging + IL, seed
scenario rl_eval): the validation weeks (2026 Q1) and the test weeks (2026-04-01..09-03). For each episode and
information level (scenarios/departure_info.py) three controllers run on the same sessions and prices:

    B1_uncontrolled   charge at full power on arrival, no IL (does not use departures; the reference)
    B1_il             the same charging, plus all the IL the load can back before the believed departure
    B4_mpc            rolling MPC, profile7 price forecast, aggregate action (the 4_final MPC row)

Value unmet battery energy relative to the reference at 1.0 or 0.6 SGD/kWh. In the all-declared, 10% error
case also test earlier planning deadlines. Check full, correct declarations against reports/4_final.

Run:  PYTHONPATH=src python -m sg_ev_rl.experiments.departure_info --out reports/14_departure_info
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from sg_ev_rl.forecast.prices import PriceForecast
from sg_ev_rl.rl.common import load_context, rl_env_config
from sg_ev_rl.scenarios.departure_info import DepartureInfo, declarations, with_departure_info
from sg_ev_rl.scenarios.episodes import DT_H, build_episode, episode_starts, seed_for
from sg_ev_rl.scheduling import fleet_rules as R
from sg_ev_rl.scheduling.mpc import RollingMPC, run_mpc
from sg_ev_rl.settlement.report import settle_episode
from sg_ev_rl.sim.fleet_env import TOL, FleetCore
from sg_ev_rl.sim.service_env import ServiceEnvConfig

N_PORTS, N_DAYS = 300, 7
SHARES = (0.0, 0.25, 0.5, 0.75, 1.0)
QUANTILES = (0.05, 0.25)  # 0.05 = the shadow engine's safety quantile; 0.25 = a bolder operator
ERRORS = (0.0, 0.1)  # 0.1 = scenarios/requests.RequestConfig.early_prob
SPLITS = ("validation", "test")


def grid() -> list[DepartureInfo]:
    out = []
    for f in SHARES:
        for q in QUANTILES:
            for e in ERRORS:
                if (f == 1.0 and q != QUANTILES[0]) or (f == 0.0 and e > 0):
                    continue  # q is unused with all drivers declaring; the error is unused with none declaring
                out.append(DepartureInfo(share_declared=f, safety_quantile=q, declare_error_prob=e))
    out.extend(DepartureInfo(declare_error_prob=0.1, margin_h=h) for h in (0.5, 1.5, 3.0))
    return out


_CTX = None


def _ctx():
    global _CTX
    if _CTX is None:
        _CTX = load_context()
    return _CTX


def diagnose(core: FleetCore) -> dict:
    """Post-run only. At the first loss of feasibility, was future plug time overestimated?"""
    miss = np.flatnonzero(core.remaining > TOL)
    if not len(miss):
        return {"unmet_sessions": 0, "over_at_arrival": 0, "over_at_loss": 0}
    avail = core.avail[miss]
    actual = np.cumsum(avail[:, ::-1], axis=1)[:, ::-1] - avail
    remaining = core.ep.need_kwh[miss, None] - core.cfg.eta_charge * core.schedule[miss].cumsum(axis=1)
    lost = remaining > core.cfg.eta_charge * core.p_max[miss, None] * DT_H * actual + TOL
    over = core.avail_after[miss] > actual + 1e-9
    rows = np.arange(len(miss))
    return {"unmet_sessions": len(miss), "over_at_arrival": int(over[rows, (avail > 0).argmax(axis=1)].sum()),
            "over_at_loss": int(over[rows, lost.argmax(axis=1)].sum())}


def run_one(split: str, k: int) -> list[dict]:
    ctx = _ctx()
    start = episode_starts(split, N_DAYS)[k]
    ep0 = build_episode(ctx.profile, ctx.market, start, N_DAYS, N_PORTS, ctx.ports,
                        seed=seed_for("rl_eval", split, k), scenario="rl_eval")
    seed = seed_for("departure_info", split, k)
    fc = PriceForecast(ctx.market, "profile7")
    rows = []
    base = {"split": split, "episode": k, "start": str(ep0.start)}
    rows.append({**base, "info": "none_needed", "policy": "B1_uncontrolled",
                 **settle_episode(R.run(ep0, R.Uncontrolled()))})
    for info in grid():
        ep = with_departure_info(ep0, ctx.profile.durations, info, seed)
        declared, late = declarations(len(ep.sessions), info, seed)
        tag = {**base, "info": info.label, "share_declared": info.share_declared,
               "safety_quantile": info.safety_quantile, "declare_error_prob": info.declare_error_prob,
               "declared": int(declared.sum()), "wrong": int((late > 0).sum()), "margin_h": info.margin_h}
        full = R.run(ep, R.Uncontrolled(), il_share=1.0)
        rows.append({**tag, "policy": "B1_il", **settle_episode(full), **diagnose(full)})
        t0 = time.perf_counter()
        core = run_mpc(ep, RollingMPC(fc, "aggregate"), rl_env_config())
        rows.append({**tag, "policy": "B4_mpc", **settle_episode(core), **diagnose(core),
                     "wall_s": time.perf_counter() - t0})
        print(f"{split} {k} {info.label} {rows[-1]['wall_s']:.2f}s", flush=True)
    print(f"{split} {k} done", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("reports/14_departure_info"))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None, help="first k episodes per split (smoke test)")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    args = ap.parse_args()
    jobs = [(sp, k) for sp in args.splits
            for k in range(len(episode_starts(sp, N_DAYS)[:args.limit]))]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for part in pool.map(run_one, *zip(*jobs, strict=True)) for r in part]
    df = add_savings(pd.DataFrame(rows))
    write_results(df, args.out)


def write_results(df: pd.DataFrame, out: Path) -> None:
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables / "departure_info_episodes.csv", index=False)
    summary = summarise(df)
    summary.to_csv(tables / "departure_info_summary.csv", index=False)
    (tables / "departure_info_check.json").write_text(json.dumps(check_against_final(df), indent=2) + "\n")
    plot(summary, out / "figures")
    print(f"Wrote {len(df)} weekly results and {len(summary)} summary rows to {out}")


def add_savings(df: pd.DataFrame) -> pd.DataFrame:
    """Pair on the same week, including any unmet energy of the reference. The two rates are alternatives."""
    keys = ["split", "episode"]
    ref = df[df.policy == "B1_uncontrolled"].set_index(keys)[["net_cost_sgd", "unmet_kwh"]]
    d = df.join(ref.add_prefix("ref_"), on=keys, validate="many_to_one")
    d["saving_vs_b1_sgd"] = d.ref_net_cost_sgd - d.net_cost_sgd
    extra = d.unmet_kwh - d.ref_unmet_kwh
    cfg = ServiceEnvConfig()
    d["penalised_saving_sgd"] = d.saving_vs_b1_sgd - cfg.nondelivery_sgd_per_kwh * extra
    d["retail_saving_sgd"] = d.saving_vs_b1_sgd - cfg.lost_sales_sgd_per_kwh * extra
    return d.drop(columns=["ref_net_cost_sgd", "ref_unmet_kwh"])


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Average weekly savings. Divide total gain over no declarations by the actual number declared."""
    d = df[df.policy != "B1_uncontrolled"]
    keys = ["split", "policy", "info", "share_declared", "safety_quantile", "declare_error_prob", "margin_h"]
    agg = d.groupby(keys, sort=False).agg(
        weeks=("episode", "size"), penalised_saving_sgd_week=("penalised_saving_sgd", "mean"),
        retail_saving_sgd_week=("retail_saving_sgd", "mean"), il_revenue_sgd_week=("il_revenue_sgd", "mean"),
        unmet_kwh_week=("unmet_kwh", "mean"), unmet_sessions_week=("unmet_sessions", "mean"),
        sessions=("sessions", "sum"), declared=("declared", "sum"), wrong=("wrong", "sum"),
        energy_cost_sgd_week=("energy_cost_sgd", "mean"), saving_vs_b1_sgd_week=("saving_vs_b1_sgd", "mean"))
    a = agg.reset_index()
    group = ["split", "policy", "safety_quantile"]
    zero = a[a.share_declared == 0].set_index(group).penalised_saving_sgd_week
    gain = a.penalised_saving_sgd_week - a.join(zero.rename("zero"), on=group).zero
    a["gain_per_declaration_sgd"] = gain * a.weeks / a.declared.replace(0, np.nan)
    return a


def plot(summary: pd.DataFrame, out: Path) -> None:
    """Compare the same declaration draws under the two error assumptions. No buffers."""
    import matplotlib as mpl
    from matplotlib import font_manager
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    from sg_ev_rl.experiments.style import INK, MUTED, SERIES, SURFACE, style_axes

    data = summary[(summary.safety_quantile == 0.05) & (summary.margin_h == 0)]
    panels = [("il_revenue_sgd_week", "IL 收入（S$/周）"), ("unmet_kwh_week", "未满足电量（kWh/周）"),
              ("penalised_saving_sgd_week", "扣罚后节省（S$/周）")]
    lines = [("B4_mpc", 0, "MPC，填写准确", "o-", SERIES[0]),
             ("B4_mpc", 0.1, "MPC，10% 填错", "s--", SERIES[1]),
             ("B1_il", 0, "到站即充 + IL，填写准确", "^:", SERIES[2])]
    labels = {"validation": "验证期", "test": "测试期"}
    splits = data.split.unique()
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", "Arial Unicode MS")
                 if f in fonts), "DejaVu Sans")
    with mpl.rc_context({"font.family": ["DejaVu Sans", font]}):
        fig = Figure(figsize=(11, 2.75 * len(splits) + 1.1), facecolor=SURFACE)
        FigureCanvasAgg(fig)
        axes = fig.subplots(len(splits), len(panels), squeeze=False)
        for row, split in enumerate(splits):
            block = data[data.split == split]
            for col, (metric, title) in enumerate(panels):
                ax = axes[row, col]
                style_axes(ax)
                if row == 0:
                    ax.set_title(title, color=INK, pad=12, fontsize=12)
                if col == 0:
                    ax.set_ylabel(labels.get(split, split), color=INK, fontsize=12, labelpad=10)
                ax.axhline(0, color=MUTED, lw=0.9)
                for policy, error, label, fmt, color in lines:
                    if policy == "B1_il" and metric == "unmet_kwh_week":
                        continue  # immediate charging always meets the target
                    d = block[(block.policy == policy) & ((block.declare_error_prob == error)
                                                         | (block.share_declared == 0))]
                    d = d.sort_values("share_declared")
                    ax.plot(d.share_declared, d[metric], fmt, color=color, label=label, lw=2, ms=5)
                ax.set_xticks(SHARES)
                ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
                ax.margins(y=0.1)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
        fig.supxlabel("司机填写离开时间的会话比例", fontsize=11)
        fig.tight_layout(rect=(0, 0.025, 1, 1 - 0.48 / fig.get_figheight()), w_pad=2, h_pad=2)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "departure_info.png", dpi=180)


def check_against_final(df: pd.DataFrame) -> dict:
    """Full, correct declaration must reproduce reports/4_final (same episodes, same controllers)."""
    out = {}
    metrics = ("net_cost_sgd", "il_revenue_sgd", "energy_kwh", "unmet_kwh")
    for split in df.split.unique():
        f = Path(f"reports/4_final/tables/final_{split}_episodes.csv")
        if not f.exists():
            continue
        fin = pd.read_csv(f, converters=dict.fromkeys(metrics, float))
        for mine, theirs in (("B1_il", "B1_il"), ("B4_mpc", "B4_mpc_profile7_aggregate"),
                             ("B1_uncontrolled", "B1_uncontrolled")):
            a = df[(df.split == split) & (df.policy == mine) & (df["info"].isin(["f1_q0.05", "none_needed"]))]
            a = a.set_index("episode")
            b = fin[fin.policy == theirs].set_index("episode").loc[a.index]
            if not a.start.equals(b.start):
                raise ValueError(f"mismatched weeks for {split}/{mine}")
            out[f"{split}/{mine}"] = {
                f"max_abs_diff_{col}": float((a[col] - b[col]).abs().max())
                for col in metrics
            }
    return out


if __name__ == "__main__":
    main()
