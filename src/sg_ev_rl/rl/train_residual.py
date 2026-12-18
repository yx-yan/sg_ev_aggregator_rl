"""Train the MPC + RL residual with PPO (design note section 2.3; reports/13_mpc_residual).

Episodes come from the training pool (2025 only: task specs and the pure MPC's cost per step, built by
`experiments.mpc_residual pool`); each reset rebuilds the task with the regime detector's signals attached for the
observation. Training runs without the fallback gate, so one policy serves every gate level.

The policy starts as the pure MPC: the action head's weights and bias are zero, so the mean action is 0, and the
exploration noise starts at log_std = -1. Checkpoints are saved every `checkpoint_every_steps`; they are scored on
the validation weeks afterwards (`experiments.mpc_residual evaluate`), not during training.

Run:  PYTHONPATH=src python -m sg_ev_rl.rl.train_residual --config configs/rl/residual.yaml --rho 0.25 --seed 0
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from sg_ev_rl.market.paths import runs_dir
from sg_ev_rl.sim.fleet_env import EnvConfig

from .residual_env import ResidualConfig, ResidualMPCEnv

RUN = "mpc_residual"
DETECTOR = Path("reports/13_mpc_residual/tables/step2_detector.json")


class PoolSampler:
    """rng -> ResidualTask from the pool; loads the data context lazily (inside each subprocess)."""

    def __init__(self, pool_path: Path, detector_path: Path):
        self.pool_path, self.detector_path = Path(pool_path), Path(detector_path)
        self._ready = False

    def _load(self):
        from sg_ev_rl.experiments.mpc_residual import crossfit_cache
        from sg_ev_rl.forecast.regime import RegimeDetector
        from sg_ev_rl.rl.common import load_context
        from sg_ev_rl.rl.residual_data import spike_pool_2025

        pool = pickle.loads(self.pool_path.read_bytes())
        self.specs, self.costs = pool["specs"], pool["mpc_cost"]
        self.ctx = load_context()
        self.cf = crossfit_cache(self.ctx)
        self.spikes = spike_pool_2025(self.ctx.market)
        self.detector = RegimeDetector.from_dict(json.loads(self.detector_path.read_text()))
        self._ready = True

    def __call__(self, rng: np.random.Generator):
        from sg_ev_rl.rl.residual_data import build_task

        if not self._ready:
            self._load()
        k = int(rng.integers(len(self.specs)))
        return build_task(self.ctx, self.cf, self.spikes, self.specs[k], mpc_cost=self.costs[k],
                          detector=self.detector)


def run_name(rho: float, seed: int) -> str:
    return f"residual_rho{rho:g}_seed{seed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/rl/residual.yaml"))
    ap.add_argument("--rho", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--timesteps", type=int, default=None, help="override total_timesteps (smoke tests)")
    ap.add_argument("--n-envs", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    steps = args.timesteps or cfg["total_timesteps"]
    n_envs = args.n_envs or cfg["n_envs"]
    torch.set_num_threads(cfg.get("torch_threads", 1))
    out = args.out or runs_dir(RUN) / run_name(args.rho, args.seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**cfg, "rho": args.rho, "seed": args.seed,
                                                 "total_timesteps": steps, "n_envs": n_envs}, indent=2))

    env_cfg = EnvConfig(**cfg["env"])
    res_cfg = ResidualConfig(rho=args.rho, **cfg["residual"])
    sampler = PoolSampler(runs_dir(RUN) / cfg["pool"], DETECTOR)
    venv = make_vec_env(lambda: ResidualMPCEnv(sampler, env_cfg, res_cfg), n_envs=n_envs, seed=args.seed,
                        vec_env_cls=SubprocVecEnv)
    if cfg.get("norm_reward"):
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=cfg["ppo"]["gamma"])

    p = dict(cfg["ppo"])
    arch = p.pop("net_arch")
    model = PPO("MlpPolicy", venv, seed=args.seed, device="cpu", verbose=1,
                policy_kwargs={"net_arch": arch, "log_std_init": cfg["log_std_init"]}, **p)
    with torch.no_grad():  # start at the pure MPC: mean action 0
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.zero_()
    every = max(cfg["checkpoint_every_steps"] // n_envs, 1)
    ckpt = CheckpointCallback(every, str(out / "checkpoints"), name_prefix="model")
    t0 = time.perf_counter()
    model.learn(total_timesteps=steps, callback=ckpt)
    model.save(out / "final_model")
    venv.close()
    print(json.dumps({"out": str(out), "train_minutes": round((time.perf_counter() - t0) / 60, 1)}))


if __name__ == "__main__":
    main()
