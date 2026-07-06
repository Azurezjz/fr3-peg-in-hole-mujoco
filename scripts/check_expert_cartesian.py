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
from fr3_peg_in_hole.envs.multi_hole_cartesian_env import (  # noqa: E402
    FR3MultiHoleCartesianEnv,
    make_multi_hole_config,
    with_multi_hole_contacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--enable-hole-contacts", action="store_true")
    parser.add_argument("--multi-hole", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.multi_hole:
        config = make_multi_hole_config(args.stage)
        if args.enable_hole_contacts:
            config = with_multi_hole_contacts(config)
        env = FR3MultiHoleCartesianEnv(config)
    else:
        config = make_curriculum_config(args.stage)
        if args.enable_hole_contacts:
            config = with_hole_contacts(config)
        env = FR3PegInHoleCartesianEnv(config)
    successes = 0
    target_counts = [0 for _ in range(6)]
    target_successes = [0 for _ in range(6)]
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
        target_id = info.get("target_hole_id")
        if target_id is not None:
            target_counts[int(target_id)] += 1
            target_successes[int(target_id)] += int(bool(info.get("success", False)))
        returns.append(total_reward)

    print(f"stage={args.stage}")
    print(f"multi_hole={'enabled' if args.multi_hole else 'disabled'}")
    print(f"hole_contacts={'enabled' if args.enable_hole_contacts else 'disabled'}")
    print(f"episodes={args.episodes}")
    print(f"successes={successes}")
    print(f"success_rate={successes / args.episodes:.3f}")
    print(f"avg_return={sum(returns) / len(returns):.4f}")
    if args.multi_hole:
        for target_id, count in enumerate(target_counts):
            rate = target_successes[target_id] / count if count else 0.0
            print(f"target_{target_id}_success_rate={rate:.3f} count={count}")


if __name__ == "__main__":
    main()
