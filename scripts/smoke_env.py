from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from stable_baselines3.common.env_checker import check_env


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fr3_peg_in_hole.envs.peg_in_hole_env import FR3PegInHoleEnv  # noqa: E402


def main() -> None:
    env = FR3PegInHoleEnv()
    check_env(env, warn=True)

    rng = np.random.default_rng(3)
    episode_returns: list[float] = []
    final_infos: list[dict] = []

    for episode in range(3):
        obs, info = env.reset(seed=episode)
        del info
        total_reward = 0.0
        done = False
        while not done:
            del obs
            action = rng.uniform(env.action_space.low, env.action_space.high).astype(np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
        episode_returns.append(total_reward)
        final_infos.append(info)

    print(f"obs_shape={env.observation_space.shape}")
    print(f"action_shape={env.action_space.shape}")
    print(f"episode_returns={[round(x, 4) for x in episode_returns]}")
    print(f"last_info={final_infos[-1]}")
    print("status=OK")


if __name__ == "__main__":
    main()
