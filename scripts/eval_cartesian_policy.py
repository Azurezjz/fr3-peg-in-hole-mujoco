from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stable_baselines3 import PPO


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fr3_peg_in_hole.envs.peg_in_hole_cartesian_env import (  # noqa: E402
    FR3PegInHoleCartesianEnv,
    make_curriculum_config,
    with_hole_contacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--stage", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--enable-hole-contacts", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = make_curriculum_config(args.stage)
    if args.enable_hole_contacts:
        config = with_hole_contacts(config)
    env = FR3PegInHoleCartesianEnv(config)
    model = PPO.load(args.model, env=env)

    successes = 0
    returns = []
    final_xy = []
    final_depth = []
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
        final_xy.append(float(info.get("xy_dist_m", 0.0)))
        final_depth.append(float(info.get("insert_depth_m", 0.0)))

    print(f"stage={args.stage}")
    print(f"hole_contacts={'enabled' if args.enable_hole_contacts else 'disabled'}")
    print(f"episodes={args.episodes}")
    print(f"successes={successes}")
    print(f"success_rate={successes / args.episodes:.3f}")
    print(f"avg_return={sum(returns) / len(returns):.4f}")
    print(f"avg_final_xy_m={sum(final_xy) / len(final_xy):.5f}")
    print(f"avg_final_insert_depth_m={sum(final_depth) / len(final_depth):.5f}")


if __name__ == "__main__":
    main()
