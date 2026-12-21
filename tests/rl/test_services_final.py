"""Incremental evaluation and table merging in experiments/services_final.py (including PPO_M3b)."""
import json
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import sessions

from sg_ev_rl.experiments import services_final as SF
from sg_ev_rl.rl.service_common import env_config
from sg_ev_rl.scenarios import episodes as E
from sg_ev_rl.scenarios.requests import RequestConfig, add_requests
from sg_ev_rl.sim.service_env import ServiceEnvConfig


class _ConstPolicy:
    """Minimal SB3-like policy wrapper so tests do not need to train a PyTorch PPO model."""

    def __init__(self, action):
        self.action = np.asarray(action, dtype=np.float32)

    def predict(self, obs, deterministic=True):
        assert deterministic
        return self.action, None


def _episodes(mkt, n_eps=2):
    out = []
    for k in range(n_eps):
        start = date(2025, 3, 3) + timedelta(days=k)
        s = sessions(n=12, days=1, seed=10 + k).assign(v2g_capable=True, p_discharge_max_kw=7.4)
        s["arrival_ts"] = s["arrival_ts"] + pd.Timedelta(days=k)
        s["departure_ts"] = s["departure_ts"] + pd.Timedelta(days=k)
        ep = E.episode_from_sessions(s, mkt, start, 1, n_ports=12, fleet_kw=120.0, scenario_id="svc-test")
        out.append(add_requests(ep, RequestConfig(il_call_prob=0.1, dr_day_prob=1.0), seed=20 + k))
    return SimpleNamespace(market=mkt), out


def test_m3b_registered_and_config_matches():
    assert SF.METHODS["PPO_M3b"] == "ppo_services_m3b"
    assert SF.ORDER.index("PPO_M3b") == SF.ORDER.index("PPO_M3") + 1
    cfg = yaml.safe_load(Path("configs/rl/ppo_services_m3b.yaml").read_text())
    ec = env_config(cfg["env"])
    assert ec.method == "M3"


def test_parse_methods_validation():
    assert SF.parse_methods(None) is None
    assert SF.parse_methods([]) is None
    assert SF.parse_methods(["PPO_M3b"]) == {"PPO_M3b"}
    assert SF.parse_methods(["B1_uncontrolled", "PPO_M3"]) == {"B1_uncontrolled", "PPO_M3"}
    with pytest.raises(ValueError, match="unknown controller"):
        SF.parse_methods(["PPO_M99"])


def test_run_split_selected_method_skips_baselines(market, monkeypatch):
    ctx, eps = _episodes(market, 2)
    cfg = ServiceEnvConfig()
    for fn_name in ("b1_uncontrolled", "b2_rules", "run_mpc", "lp_perfect"):
        monkeypatch.setattr(
            SF, fn_name, lambda *a, _n=fn_name, **kw: (_ for _ in ()).throw(AssertionError(f"{_n} called"))
        )
    mcfg = ServiceEnvConfig(method="M3", unmet_penalty_sgd_per_kwh=0.0, shortfall_penalty_sgd_per_kwh=0.0)
    models = {"PPO_M3b": (mcfg, {0: _ConstPolicy([0.0, -1.0, -1.0, -1.0]), 1: _ConstPolicy([0.5, -1.0, 0.0, 0.0])})}

    df, timing = SF.run_split(ctx, eps, cfg, models, which={"PPO_M3b"})
    assert set(df["policy"].unique()) == {"PPO_M3b"}
    assert len(df) == 4  # 2 episodes * 2 seeds
    assert str(df["seed"].dtype) == "Int64"
    assert "shortfall_kwh" in df.columns
    assert set(timing) == {"PPO_M3b"}
    assert timing["PPO_M3b"]["decisions"] == sum(ep.n_steps for ep in eps) * 2

    # Standalone summary without B1_uncontrolled does not crash
    lone = SF.summarise(df)
    assert list(lone.index) == ["PPO_M3b"]
    assert np.isnan(lone.loc["PPO_M3b", "saving_vs_b1_pct"])


def test_merge_episodes_and_meta_preserve_existing_controllers(market):
    ctx, eps = _episodes(market, 2)
    cfg = ServiceEnvConfig()
    m3_cfg = ServiceEnvConfig(method="M3", unmet_penalty_sgd_per_kwh=0.0, shortfall_penalty_sgd_per_kwh=0.0)

    # Initial table with B1_uncontrolled and PPO_M3
    df_init, tm_init = SF.run_split(
        ctx, eps, cfg, {"PPO_M3": (m3_cfg, {0: _ConstPolicy([-0.2, -1.0, -1.0, -1.0])})},
        which={"B1_uncontrolled", "PPO_M3"},
    )
    # Incremental evaluation of PPO_M3b only
    df_m3b, tm_m3b = SF.run_split(
        ctx, eps, cfg,
        {"PPO_M3b": (m3_cfg, {0: _ConstPolicy([0.2, -1.0, -1.0, -1.0]), 1: _ConstPolicy([0.4, -1.0, -1.0, -1.0])})},
        which={"PPO_M3b"},
    )

    merged = SF.merge_episodes(df_init, df_m3b, eps=eps)
    assert list(merged[merged["episode"] == 0]["policy"]) == ["B1_uncontrolled", "PPO_M3", "PPO_M3b", "PPO_M3b"]
    # Untouched rows match exactly
    pd.testing.assert_frame_equal(
        merged[merged["policy"].isin(["B1_uncontrolled", "PPO_M3"])].reset_index(drop=True),
        df_init.assign(start=df_init["start"].astype(str)).reset_index(drop=True),
    )
    # Re-merging is idempotent
    merged_again = SF.merge_episodes(merged, df_m3b, eps=eps)
    pd.testing.assert_frame_equal(merged, merged_again)

    summary = SF.summarise(merged)
    assert list(summary.index) == ["B1_uncontrolled", "PPO_M3", "PPO_M3b"]
    assert summary.loc["B1_uncontrolled", "saving_vs_b1_pct"] == pytest.approx(0.0)
    assert np.isfinite(summary.loc["PPO_M3b", "saving_vs_b1_pct"])
    assert summary.loc["PPO_M3b", "net_seed_std"] > 0.0

    # Partial episode list refuses to overwrite a full table
    with pytest.raises(ValueError, match="do not match"):
        SF.merge_episodes(merged, df_m3b[df_m3b["episode"] == 0], eps=eps[:1])

    prev = {
        "env": cfg.__dict__,
        "models": {"PPO_M3": [0, 1, 2]},
        "train_minutes": {"PPO_M3": [305.5, 306.0, 305.2]},
        "timing": {"validation": tm_init, "test": {"B1_uncontrolled": {"wall_s": 1.0}}},
        "episodes": {"validation": [str(ep.start) for ep in eps], "test": ["2026-04-01"]},
    }
    meta = SF.merge_meta(prev, cfg, {"PPO_M3b": (m3_cfg, {0: None, 1: None})},
                         {"PPO_M3b": [80.1, 80.4]}, {"validation": tm_m3b},
                         {"validation": [str(ep.start) for ep in eps]})
    assert list(meta["models"]) == ["PPO_M3", "PPO_M3b"]
    assert meta["models"]["PPO_M3"] == [0, 1, 2]
    assert meta["models"]["PPO_M3b"] == [0, 1]
    assert meta["train_minutes"]["PPO_M3"] == [305.5, 306.0, 305.2]
    assert meta["train_minutes"]["PPO_M3b"] == [80.1, 80.4]
    assert set(meta["timing"]["validation"]) == {"B1_uncontrolled", "PPO_M3", "PPO_M3b"}
    assert meta["episodes"]["test"] == ["2026-04-01"]


def test_load_models_raises_when_requested_seed_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("SG_RUNS_ROOT", str(tmp_path / "runs"))
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    (cfg_dir / "ppo_services_m3b.yaml").write_text(yaml.safe_dump({"seeds": [0, 1], "env": {"method": "M3"}}))
    with pytest.raises(FileNotFoundError, match="PPO_M3b"):
        SF.load_models(cfg_dir, which={"PPO_M3b"})


def test_cli_incremental_merge_end_to_end(market, tmp_path, monkeypatch):
    ctx, eps = _episodes(market, 2)
    out = tmp_path / "report"
    tab = out / "tables"
    tab.mkdir(parents=True)
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    (cfg_dir / "ppo_services_m3b.yaml").write_text(
        yaml.safe_dump({"seeds": [0, 1], "env": {"method": "M3", "unmet_penalty_sgd_per_kwh": 0.0}})
    )
    runs = tmp_path / "runs" / "ppo"
    for s in (0, 1):
        d = runs / f"ppo_services_m3b_seed{s}"
        d.mkdir(parents=True)
        (d / "best_model.zip").write_bytes(b"placeholder")
        (d / "train_summary.json").write_text(json.dumps({"train_minutes": 75.0 + s}))

    # Seed existing validation table with B1_uncontrolled
    init_df, init_tm = SF.run_split(ctx, eps, ServiceEnvConfig(), {}, which={"B1_uncontrolled"})
    init_df.to_csv(tab / "services_validation_episodes.csv", index=False)
    (tab / "services_check.json").write_text(json.dumps({
        "models": {"PPO_M3": [0, 1, 2]},
        "train_minutes": {"PPO_M3": [305.0, 305.0, 305.0]},
        "timing": {"validation": init_tm},
        "episodes": {"validation": [str(ep.start) for ep in eps]},
    }))

    monkeypatch.setenv("SG_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setattr(SF, "load_context", lambda: ctx)
    monkeypatch.setattr(SF, "service_episodes", lambda c, split, n_ports, n_days, limit=None: eps[:limit])
    monkeypatch.setattr(SF.PPO, "load", lambda path, device="cpu": _ConstPolicy(
        [0.1 if "seed0" in str(path) else 0.3, -1.0, -1.0, -1.0]
    ))
    monkeypatch.setattr("sys.argv", [
        "services_final", "--out", str(out), "--configs", str(cfg_dir),
        "--splits", "validation", "--methods", "PPO_M3b",
    ])
    SF.main()

    merged = pd.read_csv(tab / "services_validation_episodes.csv", dtype={"seed": "Int64"})
    assert set(merged["policy"]) == {"B1_uncontrolled", "PPO_M3b"}
    summary = pd.read_csv(tab / "services_validation_summary.csv").set_index("policy")
    assert list(summary.index) == ["B1_uncontrolled", "PPO_M3b"]
    check = json.loads((tab / "services_check.json").read_text())
    assert check["models"] == {"PPO_M3": [0, 1, 2], "PPO_M3b": [0, 1]}
    assert check["train_minutes"]["PPO_M3b"] == [75.0, 76.0]
    assert set(check["timing"]["validation"]) == {"B1_uncontrolled", "PPO_M3b"}
