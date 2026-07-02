from __future__ import annotations

import argparse
import sys
from pathlib import Path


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
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--enable-hole-contacts", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = make_curriculum_config(args.stage)
    if args.enable_hole_contacts:
        config = with_hole_contacts(config)
    env = FR3PegInHoleCartesianEnv(config)
    successes = 0
    returns = []

    for episode in range(args.episodes):
        _, _ = env.reset(seed=episode)
        done = False
        total_reward = 0.0
        info = {}
        while not done:
            action = env.expert_action()
            _, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
        successes += int(bool(info.get("success", False)))
        returns.append(total_reward)

    print(f"stage={args.stage}")
    print(f"hole_contacts={'enabled' if args.enable_hole_contacts else 'disabled'}")
    print(f"episodes={args.episodes}")
    print(f"successes={successes}")
    print(f"success_rate={successes / args.episodes:.3f}")
    print(f"avg_return={sum(returns) / len(returns):.4f}")


if __name__ == "__main__":
    main()
