"""Shadow mode: replay recorded occupancy through the real rolling MPC, suggestions only.

Round 1 scope: historical replay of one week of 5-minute occupancy snapshots for 300 public
ports, prices from the historical market table (current step realised, later steps the
`profile7` forecast), control by `scheduling.mpc.RollingMPC` (per_ev). Nothing is sent to any
charger. PPO comparison and live data/price feeds are later rounds. See
docs/2026-12-16_shadow_mode_design.md.
"""
