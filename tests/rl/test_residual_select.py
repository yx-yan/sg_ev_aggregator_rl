"""Step-3 selection rules (design note 3.2 and 4): checkpoint per run, gate tie rule, checkpoint files."""
import json

import pandas as pd

from sg_ev_rl.experiments.mpc_residual import checkpoints, choose_checkpoints, choose_gate

ORDER = ["none", "q99", "q95"]


def test_checkpoint_is_the_lowest_and_ties_go_to_the_earlier():
    curve = pd.DataFrame({"run": ["a"] * 3 + ["b"] * 3, "rho": [0.25] * 3 + [0.5] * 3, "seed": [0] * 3 + [0] * 3,
                          "timesteps": [1, 2, 3] * 2, "net_per_port_day": [3.70, 3.65, 3.66, 3.60, 3.60, 3.61]})
    best = choose_checkpoints(curve).set_index("run")
    assert best.loc["a", "timesteps"] == 2 and best.loc["b", "timesteps"] == 1


def test_gate_tie_rule_prefers_the_most_conservative():
    assert choose_gate(pd.Series({"none": 3.650, "q99": 3.650, "q95": 3.654}), ORDER) == "q95"
    assert choose_gate(pd.Series({"none": 3.640, "q99": 3.640, "q95": 3.646}), ORDER) == "q99"
    assert choose_gate(pd.Series({"none": 3.660, "q99": 3.660, "q95": 3.640}), ORDER) == "q95"


def test_checkpoint_files(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    for n in (99995, 199990):
        (tmp_path / "checkpoints" / f"model_{n}_steps.zip").touch()
    (tmp_path / "final_model.zip").touch()
    (tmp_path / "config.json").write_text(json.dumps({"n_envs": 7, "ppo": {"n_steps": 2048},
                                                      "total_timesteps": 200000}))
    assert [t for t, _ in checkpoints(tmp_path)] == [99995, 199990, 200704]
