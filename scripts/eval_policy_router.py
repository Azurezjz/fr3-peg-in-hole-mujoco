from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stable_baselines3 import PPO


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fr3_peg_in_hole.envs.multi_hole_cartesian_env import (  # noqa: E402
    FR3MultiHoleCartesianEnv,
    make_multi_hole_config,
    with_multi_hole_contacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--default-model", type=Path, required=True)
    parser.add_argument("--target3-model", type=Path, required=True)
    parser.add_argument("--target4-model", type=Path, default=None)
    parser.add_argument("--stage", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--enable-hole-contacts", action="store_true")
    parser.add_argument("--balanced-targets", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = make_multi_hole_config(args.stage)
    if args.enable_hole_contacts:
        config = with_multi_hole_contacts(config)
    env = FR3MultiHoleCartesianEnv(config)
    default_model = PPO.load(args.default_model, env=env, device="cpu")
    target3_model = PPO.load(args.target3_model, env=env, device="cpu")
    target4_model = PPO.load(args.target4_model, env=env, device="cpu") if args.target4_model else None

    successes = 0
    target_counts = [0 for _ in range(6)]
    target_successes = [0 for _ in range(6)]
    final_xy = []
    final_depth = []

    for episode in range(args.episodes):
        reset_options = None
        if args.balanced_targets:
            reset_options = {"target_hole_id": episode % 6}
        obs, _ = env.reset(seed=args.seed + episode, options=reset_options)
        done = False
        info = {}
        target_id = int(env.target_hole_id)
        if target_id == 3:
            model = target3_model
        elif target_id == 4 and target4_model is not None:
            model = target4_model
        else:
            model = default_model
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        success = bool(info.get("success", False))
        successes += int(success)
        target_id = int(info.get("target_hole_id", target_id))
        target_counts[target_id] += 1
        target_successes[target_id] += int(success)
        final_xy.append(float(info.get("xy_dist_m", 0.0)))
        final_depth.append(float(info.get("insert_depth_m", 0.0)))

    print(f"stage={args.stage}")
    print(f"hole_contacts={'enabled' if args.enable_hole_contacts else 'disabled'}")
    print(f"episodes={args.episodes}")
    print(f"successes={successes}")
    print(f"success_rate={successes / args.episodes:.3f}")
    print(f"avg_final_xy_m={sum(final_xy) / len(final_xy):.5f}")
    print(f"avg_final_insert_depth_m={sum(final_depth) / len(final_depth):.5f}")
    for target_id, count in enumerate(target_counts):
        rate = target_successes[target_id] / count if count else 0.0
        print(f"target_{target_id}_success_rate={rate:.3f} count={count}")


if __name__ == "__main__":
    main()
