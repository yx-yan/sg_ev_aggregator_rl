"""Train PPO on the full-service environment (sim/service_env.py) with constraint handling M1, M2 or M3.

    M1  penalty only, fixed weights (config env.unmet_penalty / shortfall_penalty)
    M2  safety layer (projection onto the feasible envelope and capped offers)
    M3  PPO-Lagrangian: the M1 interface; after every rollout the multipliers are updated by dual ascent,
            lambda_k <- clip(lambda_k + lr_k * (mean constraint cost per step - budget_k), 0, lambda_max)
        on on-time unmet energy and IL / regulation shortfall (kWh per step, from the rollout infos).
        With lagrange.update = "normalized" (M3b, configs/rl/ppo_services_m3b.yaml) the step is scaled by the
        budget and bounded,
            lambda_k <- clip(lambda_k + lr_k * clip(cost_k / budget_k - 1, -1, 1), 0, lambda_max),
        so one rollout moves lambda by at most lr_k S$/kWh. The plain rule above sent lambda to lambda_max at the
        first update (early violations are ~800 times the budget) and it stayed there (reports/6_services).

Model selection uses the fixed validation episodes only: lowest net cost among checkpoints whose on-time unmet
energy and shortfall per step are within budget (else the lowest constraint violation). No test data is used.

Run:  PYTHONPATH=src python -m sg_ev_rl.rl.train_service --config configs/rl/ppo_services_m2.yaml --seed 0
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from sg_ev_rl.market.paths import runs_dir
from sg_ev_rl.sim.service_env import ServiceEnv

from .common import load_context
from .service_common import env_config, run_service_policy, service_episodes, service_sampler


def dual_step(lam: float, cost: float, budget: float, lr: float, lam_max: float, update: str = "plain") -> float:
    """One dual-ascent step on a penalty weight (see the module docstring for the two rules)."""
    g = cost - budget if update == "plain" else float(np.clip(cost / budget - 1.0, -1.0, 1.0))
    return float(np.clip(lam + lr * g, 0.0, lam_max))


class LagrangeCallback(BaseCallback):
    """Dual ascent on the penalty weights of every training env (M3)."""

    def __init__(self, budgets: dict, lr: dict, lam_max: float, lam0: dict, update: str = "plain"):
        super().__init__()
        if update not in ("plain", "normalized"):
            raise ValueError(f"unknown lagrange update {update!r}")
        self.budgets, self.lr, self.lam_max, self.update = budgets, lr, lam_max, update
        self.lam = dict(lam0)
        self.sums = {k: 0.0 for k in budgets}
        self.n = 0
        self.history = []

    def _on_training_start(self) -> None:
        self.training_env.env_method("set_penalties", self.lam["unmet"], self.lam["shortfall"])

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            self.sums["unmet"] += info["unmet_ontime_kwh"]
            self.sums["shortfall"] += info["shortfall_kwh"]
            self.n += 1
        return True

    def _on_rollout_end(self) -> None:
        row = {"timesteps": self.num_timesteps}
        for k in self.budgets:
            c = self.sums[k] / max(self.n, 1)
            self.lam[k] = dual_step(self.lam[k], c, self.budgets[k], self.lr[k], self.lam_max, self.update)
            row[f"{k}_per_step"], row[f"lambda_{k}"] = c, self.lam[k]
        self.history.append(row)
        self.sums = {k: 0.0 for k in self.budgets}
        self.n = 0
        self.training_env.env_method("set_penalties", self.lam["unmet"], self.lam["shortfall"])


class ValidationCallback(BaseCallback):
    def __init__(self, eps, cfg, every: int, out: Path, budgets: dict):
        super().__init__()
        self.eps, self.cfg, self.every, self.out, self.budgets = eps, cfg, every, out, budgets
        self.next_eval, self.best, self.log, self.t0 = 0, (np.inf, np.inf), [], time.perf_counter()

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.every
            self.evaluate()
        return True

    def _on_training_end(self) -> None:
        self.evaluate()

    def evaluate(self):
        rows = [run_service_policy(lambda o: self.model.predict(o, deterministic=True)[0], ep, self.cfg)
                for ep in self.eps]
        steps = sum(ep.n_steps for ep in self.eps)
        net = float(np.mean([r["net_cost_per_port_day_sgd"] for r in rows]))
        unmet = float(np.sum([r["unmet_ontime_kwh"] for r in rows])) / steps
        short = float(np.sum([r["shortfall_kwh"] for r in rows])) / steps
        excess = max(unmet - self.budgets["unmet"], 0) + max(short - self.budgets["shortfall"], 0)
        key = (excess, net) if excess > 0 else (0.0, net)
        self.log.append({"timesteps": self.num_timesteps, "val_net_per_port_day": net,
                         "val_unmet_ontime_per_step": unmet, "val_shortfall_per_step": short,
                         "wall_s": time.perf_counter() - self.t0})
        if key < self.best:
            self.best = key
            self.model.save(self.out / "best_model")
        pd.DataFrame(self.log).to_csv(self.out / "validation_log.csv", index=False)
        print(f"{self.num_timesteps:>9d}  val net {net:.4f}  unmet/step {unmet:.4f}  short/step {short:.4f}",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--val-limit", type=int, default=None, help="use only the first k validation weeks")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    steps = args.timesteps or cfg["total_timesteps"]
    out = runs_dir("ppo") / f"{args.config.stem}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**cfg, "seed": args.seed, "total_timesteps": steps}, indent=2))

    ctx = load_context()
    env_cfg = env_config(cfg["env"])
    sampler = service_sampler(ctx, cfg["n_ports"], cfg["episode_days"], price_scale=cfg.get("price_scale"))
    venv = make_vec_env(lambda: ServiceEnv(sampler, env_cfg), n_envs=cfg["n_envs"], seed=args.seed)
    if cfg.get("norm_reward"):
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=cfg["ppo"]["gamma"])
    val_eps = service_episodes(ctx, "validation", cfg["n_ports"], cfg["episode_days"], limit=args.val_limit)

    budgets = cfg["budgets"]
    cbs = [ValidationCallback(val_eps, env_cfg, cfg["eval_every_steps"], out, budgets)]
    lag = None
    if env_cfg.method == "M3":
        lag = LagrangeCallback(budgets, cfg["lagrange"]["lr"], cfg["lagrange"]["lam_max"],
                               cfg["lagrange"]["lam0"], cfg["lagrange"].get("update", "plain"))
        cbs.append(lag)
    p = dict(cfg["ppo"])
    arch = p.pop("net_arch")
    model = PPO("MlpPolicy", venv, seed=args.seed, device="cpu", verbose=0, policy_kwargs={"net_arch": arch}, **p)
    t0 = time.perf_counter()
    model.learn(total_timesteps=steps, callback=cbs)
    model.save(out / "final_model")
    if lag:
        pd.DataFrame(lag.history).to_csv(out / "lagrange_log.csv", index=False)
    summary = {"out": str(out), "best": cbs[0].best, "train_minutes": round((time.perf_counter() - t0) / 60, 1)}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
