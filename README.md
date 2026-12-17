# sg_ev_aggregator_rl

[![CI](https://github.com/yx-yan/sg_ev_aggregator_rl/actions/workflows/ci.yml/badge.svg)](https://github.com/yx-yan/sg_ev_aggregator_rl/actions/workflows/ci.yml)

Reinforcement learning-based coordination of electric vehicle aggregators for grid service provision in Singapore (NTU dissertation, work in progress).

An EV aggregator schedules fleet charging and discharging to balance electricity cost, battery degradation and travel needs while providing frequency regulation, peak shaving and demand response. RL agents are compared against rule-based and optimisation (MPC) baselines in the same simulator and with the same KPIs.

## Thesis coordination update (2026-12-04)

The final train/validation/test evaluation already exists in `reports/4_final/tables/` (8/12/22 weekly episodes). Older status rows and dated report next-step lists below describe earlier stages: MPC, relative-feature/price-randomisation trials, and final test evaluation have already been run. A validated shift fix has **not** been achieved. The final-test net cost is S$6.3315/port/day for profile7 aggregate MPC, versus S$6.6281 for PPO v2 and S$6.5094 for PPO v3; these are stored results, not a new run in this onboarding.

The canonical Chinese project context, plan, progress, decisions and file index live in [Master Thesis/docs](</Users/yyx/Library/CloudStorage/OneDrive-NanyangTechnologicalUniversity/Master Thesis/docs/PROJECT_CONTEXT.md>). The sole manuscript is `Master Thesis/Thesis.docx`; its body still contains template examples. The user confirmed the current smart-charging + IL scope (supervisor acceptance pending), with a 9 December progress draft and an end-of-December complete draft target. This repository's `AGENTS.md` routes future agents to that context.

## Approach

- **Aggregate action, rule-based dispatch.** The agent sets one fleet-level power setpoint per 30-minute market period; a dispatch layer (least-laxity-first) splits it across vehicles. This keeps the action space independent of fleet size.
- **Safety layer.** Policies propose power and the simulator enforces charger and battery limits. A feasibility layer for the RL agents (planned) will also keep each vehicle's departure energy reachable.
- **Singapore market data.** Prices, reserve and regulation come from the half-hourly Uniform Singapore Energy Price (USEP) data published by EMC, with a chronological train / validation / test split.
- **Baselines from the literature.** Uncontrolled (charge on arrival), EDF and LLF rules, price-threshold + LLF, MPC and a perfect-foresight LP, against PPO / SAC agents.

## Status

| Part | State |
| --- | --- |
| Package layout, fleet simulator, rule baselines, settlement, CI | Done |
| Market data loader with raw-file cross-check (0 mismatches across 79,488 cells) | Done |
| USEP price diagnosis and data split | Done |
| V2G arbitrage and regulation revenue screen | Done |
| Literature survey of comparable EV aggregator RL papers | Done |
| Public-charger EV session generator calibrated to 5-minute charger occupancy | Done |
| Charge-only Gymnasium environment, rule baselines and perfect-foresight LP (HiGHS) with replay check | Done |
| Service-value LP: interruptible load, V2G, regulation and peak shaving (scenario study) | Done |
| Interruptible load inside the environment, with LP replay and activation stress test | Done |
| Rolling MPC baseline (B4) with past-price forecasts | Done |
| Demand response | Planned |
| PPO agent (Stable-Baselines3) with safety layer on smart charging + interruptible load | First results |
| Distribution-shift fix, test-period evaluation | Planned |
| Dispatch service API | Planned |

## Findings so far

- **The price regime shifted mid-dataset.** USEP rose from a median of about S$100/MWh in the training period to about S$188/MWh in the test period. The March 2026 step matches EMC's fuel-price explanation; the cause of the spikes from July 2026 is not yet known. Agents therefore use relative price features, and results are reported separately for spike and normal weeks.
- **V2G arbitrage is thin at training-period prices.** With perfect foresight it is worth roughly S$100–300 per vehicle per year for home or workplace plug-in windows. On more than half of all days it earns nothing, and 10% of days provide most of the profit. Battery degradation cost matters more than round-trip efficiency.
- **Regulation capacity is the larger revenue stream** (scenario estimate about S$440–550 per vehicle per year), and regulation prices did not follow the energy price rise.
- **Public charging sessions can be generated from occupancy data alone.** Calibrated on two weeks of 5-minute port status (11,880 public ports) and checked on six other weeks, the generator matches the observed session count within 0.3%, half-hourly occupancy within 0.6 percentage points on average, and plug-in durations with a KS statistic of at most 0.05. Battery size and state of charge are assumptions.
- **Smart charging alone saves little at public chargers, and an aggregate action costs about 1% more.** For 100 public ports, charge only, the perfect-foresight LP cuts the 2025 energy bill by 8% against uncontrolled charging (a price-threshold rule gets 4.5%). Replaying the LP's fleet profile through least-laxity-first dispatch meets every departure target but costs 1.3% more than the per-EV LP, which bounds what an aggregate-action agent can reach.
- **Interruptible load is the service open to EV aggregations today, and it pays about as much as smart charging.** Singapore has no framework yet for aggregated loads to provide regulation (only a VPP sandbox), but loads may offer interruptible load at the contingency reserve price, and EV charging stations are now eligible for demand response. In a perfect-foresight scenario study over 65 weeks, smart charging plus interruptible load saves S$0.51 per port per day against uncontrolled charging (smart charging alone S$0.34; regulation with V2G, a future scenario, S$0.74). Sources are in [`reports/2_env_services/2026-11-11_sg_service_eligibility.md`](reports/2_env_services/2026-11-11_sg_service_eligibility.md).
- **PPO beats the rules on training weeks but not on validation, because reserve prices shifted.** On 300 public ports, PPO closes 36% of the gap between the best rule and the LP bound on 2025 weeks, and is the only controller that lowers the fleet peak (by 6%). On the 2026 Q1 validation weeks contingency reserve prices are 1.6 times the 2025 level, so offering maximum interruptible load without shifting wins (S$3.70 vs PPO S$3.75 net per port per day). Scale-free price features and price-level randomisation did not fix this (S$3.74–3.77), and PPO trained on 2025 still beats the rules when 2025 reserve prices are doubled: the 2026 Q1 loss comes from a change in the daily price shape, not the level.
- **A rolling MPC with a naive price forecast matches the best rule on validation and beats PPO there, but PPO beats it on training weeks.** Re-solving the LP every step with the 7-day same-slot average as the price forecast costs S$3.70 per port per day on 2026 Q1 (uncontrolled + IL S$3.70, PPO S$3.75) and S$3.16 on 2025 weeks (PPO S$3.13). Forecast error costs about S$0.09–0.11 per port per day, four to five times what the aggregate action costs (S$0.02). The closed-loop MPC with perfect prices is a tighter bound for aggregate-action agents than the open-loop LP replay; against it PPO closes 27% of the rule-to-bound gap on training weeks, not 36%.

Details, figures and tables are in `reports/`, numbered in reading order; the write-ups are in Chinese.

| Folder | Reports |
| --- | --- |
| [`reports/1_data_market/`](reports/1_data_market/) | Literature survey, USEP price diagnosis and data split, V2G screen, public session generator |
| [`reports/2_env_services/`](reports/2_env_services/) | Charge-only environment and LP bound, service values, Singapore service eligibility, interruptible load in the environment |
| [`reports/3_controllers/`](reports/3_controllers/) | PPO, the price-shift fix attempt, rolling MPC |
| [`reports/4_final/`](reports/4_final/) | Every controller on the same train, validation and test weeks |

## Layout

The package follows the workflow of a virtual power plant: assets → forecasts → scheduling → dispatch → settlement.

| Module | Role |
| --- | --- |
| `sg_ev_rl.assets` | EV sessions, chargers, battery degradation |
| `sg_ev_rl.scenarios` | Public-charger session generator calibrated to Singapore occupancy data, toy scenario |
| `sg_ev_rl.forecast` | Arrival, price and load forecasts |
| `sg_ev_rl.market` | Singapore wholesale market data and rules (USEP, reserve, regulation) |
| `sg_ev_rl.scheduling` | Rule-based policies and MPC baselines |
| `sg_ev_rl.rl` | RL agents and the feasibility (safety) layer |
| `sg_ev_rl.dispatch` | Splitting aggregate setpoints into per-vehicle power |
| `sg_ev_rl.settlement` | Cost, revenue, degradation and service KPIs |
| `sg_ev_rl.sim` | Fleet simulator; policies propose power, the simulator enforces limits |
| `sg_ev_rl.api` | Service interface for dispatch decisions (planned) |
| `sg_ev_rl.shadow` | Shadow-mode demo: replay recorded charger occupancy through the rolling MPC, local one-page viewer (suggestions only, nothing is sent to chargers); see `docs/2026-12-16_shadow_mode_design.md`, section 10 |
| `sg_ev_rl.experiments` | One script per report: `python -m sg_ev_rl.experiments.<name> --out reports/<folder>` |

Experiment settings live in `configs/`. Trained models and cached grids go to `runs/ppo/` and `runs/market/` (ignored by Git).

## Setup

```bash
conda env create -f environment.yml   # creates env "sgev" and installs the package in editable mode
conda activate sgev
pre-commit install
pytest
python -m sg_ev_rl.demo --config configs/demo.yaml
```

The demo runs one synthetic day for 50 vehicles and needs no external data:

```text
                  energy_kwh  energy_cost_sgd  avg_price_sgd_mwh  peak_kw  unmet_kwh
uncontrolled           979.8           184.83             188.64   256.21        0.0
cheapest_periods       979.8           183.55             187.34   294.52        0.0
```

## Data

Input data comes from the verified tables in the research workspace (`datasets/processed/`) and charging-occupancy snapshots collected by [SGPowerPage](https://github.com/zhichuanma/SGPowerPage). This repository reads those data and does not modify them. The raw data is not redistributed here. Set `SG_RESEARCH_ROOT` to point at the workspace; tests that need it skip when it is missing. All times are SGT (UTC+8).

## License

Code is released under the [MIT License](LICENSE). Market data remains subject to the terms of its original publishers (EMC, EMA).
