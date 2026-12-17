"""2030 island-wide scenarios and V2G business-model arithmetic (no new model training).

Inputs: waterfall summary tables (test period). Primary controller is MPC_profile7 (realistic forecast,
same configuration as reports/6_services); MPC_perfect and LP_open are reference rows.
Outputs tables/outlook_scenarios.csv, tables/business_model.csv, tables/business_model_split.csv.

Run: PYTHONPATH=src python reports/9_market_outlook/compute_outlook.py
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TAB = HERE / "tables"
STEPS = ["smart+IL", "+regulation", "+V2G", "+DR", "+peak"]
LABELS = {"MPC_profile7": "MPC (profile7 forecast)", "MPC_perfect": "MPC (realised prices)",
          "LP_open": "LP (perfect foresight)"}


def load_waterfall():
    a = pd.read_csv(TAB / "waterfall_test_summary.csv")
    b = pd.read_csv(TAB / "waterfall_test_summary_profile7only.csv")
    return pd.concat([a, b], ignore_index=True)


def main():
    wf = load_waterfall()

    # Official anchors: 60,000 charging points by 2030 (40,000 public + 20,000 private), LTA factsheet
    # 2021-03-04, reaffirmed in the 2026-05-06 parliamentary debate. Electric cars 80,323 of 648,481
    # cars at 2026-11-30 (LTA Monthly Vehicle Statistics M09). Low/high port counts and EV shares are
    # assumptions (see report section 2 and the source-verification section).
    scenarios = pd.DataFrame([
        ("Low", 30_000, 45_000, 165_000, "ports below target; EVs ~25% of car fleet (assumption)"),
        ("Mid", 40_000, 60_000, 265_000, "official 60,000-point target; EVs ~40% of fleet (assumption)"),
        ("High", 55_000, 75_000, 365_000, "ports above target; EVs ~55% of fleet (assumption)"),
    ], columns=["scenario", "public_ports", "all_ports", "ev_cars_2030", "note"])
    scenarios.to_csv(TAB / "scenario_assumptions.csv", index=False)

    b1 = wf[wf.case == "B1_uncontrolled"]["net_cost_per_port_day_sgd"].iloc[0]
    rows = []
    for ctl, label in LABELS.items():
        sub = wf[(wf.controller == ctl) & (wf.case.isin(STEPS))].copy()
        sub["case"] = pd.Categorical(sub["case"], STEPS, ordered=True)
        sub = sub.sort_values("case")
        for _, s in scenarios.iterrows():
            base = sub.iloc[0]["net_cost_per_port_day_sgd"]
            for _, r in sub.iterrows():
                saving = base - r["net_cost_per_port_day_sgd"]
                rows.append({
                    "scenario": s["scenario"], "controller": label, "case": r["case"],
                    "net_cost_per_port_day_sgd": r["net_cost_per_port_day_sgd"],
                    "saving_vs_smart_il_per_port_day": saving,
                    "saving_vs_b1_per_port_day": b1 - r["net_cost_per_port_day_sgd"],
                    "island_value_public_ports_sgd_mn_yr": saving * s["public_ports"] * 365 / 1e6,
                    "island_value_all_ports_sgd_mn_yr": saving * s["all_ports"] * 365 / 1e6,
                    "island_value_vs_b1_public_ports_sgd_mn_yr": (b1 - r["net_cost_per_port_day_sgd"])
                    * s["public_ports"] * 365 / 1e6,
                })
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "outlook_scenarios.csv", index=False)
    print(out.round(3).to_string(index=False))

    # Business model: the V2G step nets out degradation at the assumed cost. Gross margin before
    # degradation = step value + degradation cost incurred; divide by discharged energy.
    bm = []
    for ctl, label in LABELS.items():
        g = wf[wf.controller == ctl].set_index("case")
        r = g.loc["+V2G"]  # peak and DR still off: clean V2G step vs +regulation
        step = g.loc["+regulation", "net_cost_per_port_day_sgd"] - r["net_cost_per_port_day_sgd"]
        gross = step + r["deg_cost_per_port_day_sgd"]
        export = r["v2g_export_per_port_day_kwh"]
        bm.append({
            "controller": label, "case": "+V2G (deg 0.06)", "deg_cost_sgd_per_kwh_assumed": 0.06,
            "step_value_sgd_per_port_day": step,
            "gross_margin_before_deg_sgd_per_port_day": gross,
            "export_kwh_per_port_day": export,
            "gross_margin_sgd_per_kwh_discharged": gross / export,
            "owner_breakeven_comp_sgd_per_kwh": r["deg_cost_per_port_day_sgd"] / export,
            "pool_after_owner_breakeven_sgd_per_port_day": step,
            "efc_per_v2g_session": r["v2g_efc_per_v2g_session"],
            # linear breakeven degradation cost (no re-optimisation); labelled as an approximation
            "breakeven_deg_cost_sgd_per_kwh_linear": (gross / export)
            / (r["deg_cost_per_port_day_sgd"] / export / 0.06),
            "saving_vs_smart_il_at_deg0.03": g.loc["smart+IL", "net_cost_per_port_day_sgd"]
            - g.loc["+peak_deg0.03", "net_cost_per_port_day_sgd"],
            "saving_vs_smart_il_at_deg0.06": g.loc["smart+IL", "net_cost_per_port_day_sgd"]
            - g.loc["+peak", "net_cost_per_port_day_sgd"],
            "saving_vs_smart_il_at_deg0.10": g.loc["smart+IL", "net_cost_per_port_day_sgd"]
            - g.loc["+peak_deg0.1", "net_cost_per_port_day_sgd"],
        })
    bm = pd.DataFrame(bm)
    bm.to_csv(TAB / "business_model.csv", index=False)
    print(bm.round(4).to_string(index=False))

    split = []
    for _, r in bm.iterrows():
        for agg_share in (0.0, 0.25, 0.5, 0.75, 1.0):
            split.append({
                "controller": r["controller"],
                "aggregator_share_of_pool": agg_share,
                "aggregator_sgd_per_port_day": agg_share * r["pool_after_owner_breakeven_sgd_per_port_day"],
                "cpo_and_owner_topup_sgd_per_port_day": (1 - agg_share)
                * r["pool_after_owner_breakeven_sgd_per_port_day"],
                "owner_topup_sgd_per_kwh_if_all_to_owner": (1 - agg_share)
                * r["pool_after_owner_breakeven_sgd_per_port_day"] / r["export_kwh_per_port_day"],
            })
    pd.DataFrame(split).to_csv(TAB / "business_model_split.csv", index=False)


if __name__ == "__main__":
    main()
