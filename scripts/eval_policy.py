from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stable_baselines3 import PPO


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fr3_peg_in_hole.envs.peg_in_hole_env import FR3PegInHoleEnv  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "ppo_v0.zip")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = FR3PegInHoleEnv()
    model = PPO.load(args.model, env=env)

    successes = 0
    returns: list[float] = []
    for episode in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + episode)
        done = False
        total_reward = 0.0
        info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
        successes += int(bool(info.get("success", False)))
        returns.append(total_reward)

    success_rate = successes / args.episodes
    avg_return = sum(returns) / len(returns)
    print(f"episodes={args.episodes}")
    print(f"successes={successes}")
    print(f"success_rate={success_rate:.3f}")
    print(f"avg_return={avg_return:.4f}")


if __name__ == "__main__":
    main()
