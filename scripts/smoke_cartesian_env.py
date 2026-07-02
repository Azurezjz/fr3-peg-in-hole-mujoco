from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from stable_baselines3.common.env_checker import check_env


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fr3_peg_in_hole.envs.peg_in_hole_cartesian_env import (  # noqa: E402
    FR3PegInHoleCartesianEnv,
    make_curriculum_config,
    with_hole_contacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=4)
    parser.add_argument("--enable-hole-contacts", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = make_curriculum_config(args.stage)
    if args.enable_hole_contacts:
        config = with_hole_contacts(config)
    env = FR3PegInHoleCartesianEnv(config)
    check_env(env, warn=True)

    rng = np.random.default_rng(4)
    returns = []
    for episode in range(3):
        obs, _ = env.reset(seed=episode)
        done = False
        total_reward = 0.0
        info = {}
        while not done:
            del obs
            action = rng.uniform(env.action_space.low, env.action_space.high).astype(np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
        returns.append(total_reward)

    print(f"stage={args.stage}")
    print(f"hole_contacts={'enabled' if args.enable_hole_contacts else 'disabled'}")
    print(f"obs_shape={env.observation_space.shape}")
    print(f"action_shape={env.action_space.shape}")
    print(f"episode_returns={[round(x, 4) for x in returns]}")
    print(f"last_info={info}")
    print("status=OK")


if __name__ == "__main__":
    main()
