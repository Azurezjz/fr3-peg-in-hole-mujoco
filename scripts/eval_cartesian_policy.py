from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from stable_baselines3 import PPO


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
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--stage", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--enable-hole-contacts", action="store_true")
    parser.add_argument("--multi-hole", action="store_true")
    parser.add_argument("--balanced-targets", action="store_true")
    parser.add_argument("--success-insert-depth", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.multi_hole:
        config = make_multi_hole_config(args.stage)
        if args.success_insert_depth is not None:
            config = replace(config, success_insert_depth=args.success_insert_depth)
        if args.enable_hole_contacts:
            config = with_multi_hole_contacts(config)
        env = FR3MultiHoleCartesianEnv(config)
    else:
        config = make_curriculum_config(args.stage)
        if args.success_insert_depth is not None:
            config = replace(config, success_insert_depth=args.success_insert_depth)
        if args.enable_hole_contacts:
            config = with_hole_contacts(config)
        env = FR3PegInHoleCartesianEnv(config)
    model = PPO.load(args.model, env=env)

    successes = 0
    target_counts = [0 for _ in range(6)]
    target_successes = [0 for _ in range(6)]
    returns = []
    final_xy = []
    final_depth = []
    for episode in range(args.episodes):
        reset_options = None
        if args.multi_hole and args.balanced_targets:
            reset_options = {"target_hole_id": episode % 6}
        obs, _ = env.reset(seed=args.seed + episode, options=reset_options)
        done = False
        total_reward = 0.0
        info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
        successes += int(bool(info.get("success", False)))
        target_id = info.get("target_hole_id")
        if target_id is not None:
            target_counts[int(target_id)] += 1
            target_successes[int(target_id)] += int(bool(info.get("success", False)))
        returns.append(total_reward)
        final_xy.append(float(info.get("xy_dist_m", 0.0)))
        final_depth.append(float(info.get("insert_depth_m", 0.0)))

    print(f"stage={args.stage}")
    print(f"multi_hole={'enabled' if args.multi_hole else 'disabled'}")
    print(f"hole_contacts={'enabled' if args.enable_hole_contacts else 'disabled'}")
    print(f"episodes={args.episodes}")
    print(f"successes={successes}")
    print(f"success_rate={successes / args.episodes:.3f}")
    print(f"avg_return={sum(returns) / len(returns):.4f}")
    print(f"avg_final_xy_m={sum(final_xy) / len(final_xy):.5f}")
    print(f"avg_final_insert_depth_m={sum(final_depth) / len(final_depth):.5f}")
    if args.multi_hole:
        for target_id, count in enumerate(target_counts):
            rate = target_successes[target_id] / count if count else 0.0
            print(f"target_{target_id}_success_rate={rate:.3f} count={count}")


if __name__ == "__main__":
    main()
