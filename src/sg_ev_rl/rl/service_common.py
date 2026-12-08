"""Episodes and rollouts for the full-service scenario (sim/service_env.py).

Sessions are the same generator draws as the main results (rl/common.py) with V2G flagged for a share of AC
sessions; service requests and driver behaviour are added per episode (scenarios/requests.py) with seeds that
depend only on (split, episode index), so every controller and every PPO seed faces the same requests.
"""
from datetime import timedelta

import numpy as np

from sg_ev_rl.market.splits import SPLITS
from sg_ev_rl.scenarios.episodes import Episode, build_episode, episode_starts, scale_prices, seed_for
from sg_ev_rl.scenarios.requests import RequestConfig, add_requests
from sg_ev_rl.sim.service_env import ServiceEnv, ServiceEnvConfig, settle_service

V2G_SHARE = 0.5  # ASSUMPTION: share of AC sessions whose drivers opt in to V2G (as reports/5_v2g)


def env_config(d: dict | None = None) -> ServiceEnvConfig:
    return ServiceEnvConfig(**(d or {}))


def service_sampler(ctx, n_ports: int, n_days: int, split: str = "train", price_scale: dict | None = None,
                    req: RequestConfig = RequestConfig(), v2g_share: float = V2G_SHARE):
    lo, hi = SPLITS[split]
    n_starts = (hi - lo).days - n_days + 2
    ranges = {k: np.log(v) for k, v in (price_scale or {}).items()}

    def sample(rng: np.random.Generator) -> Episode:
        start = lo + timedelta(days=int(rng.integers(n_starts)))
        ep = build_episode(ctx.profile, ctx.market, start, n_days, n_ports, ctx.ports,
                           seed=int(rng.integers(2**63)), scenario=f"svc-{split}", v2g_share=v2g_share)
        if ranges:
            ep = scale_prices(ep, **{k: float(np.exp(rng.uniform(*r))) for k, r in ranges.items()})
        return add_requests(ep, req, seed=int(rng.integers(2**63)))

    return sample


def service_episodes(ctx, split: str, n_ports: int, n_days: int, limit: int | None = None,
                     req: RequestConfig = RequestConfig(), v2g_share: float = V2G_SHARE,
                     scenario: str = "rl_eval") -> list[Episode]:
    """Fixed episodes: the same sessions as rl.common.fixed_episodes (same scenario seeds) plus requests."""
    out = []
    for k, start in enumerate(episode_starts(split, n_days)[:limit]):
        ep = build_episode(ctx.profile, ctx.market, start, n_days, n_ports, ctx.ports,
                           seed=seed_for(scenario, split, k), scenario=scenario, v2g_share=v2g_share)
        out.append(add_requests(ep, req, seed=seed_for("requests", split, k)))
    return out


def run_service_policy(predict, ep: Episode, cfg: ServiceEnvConfig) -> dict:
    env = ServiceEnv([ep], cfg)
    obs, _ = env.reset(seed=0, options={"episode": ep})
    done = False
    shortfall = 0.0
    while not done:
        obs, _, done, _, info = env.step(predict(obs))
        shortfall += info["shortfall_kwh"]
    return {**settle_service(env.core), "shortfall_kwh": shortfall}
