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
    parser.add_argument("--stage", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--enable-hole-contacts", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = make_curriculum_config(args.stage)
    if args.enable_hole_contacts:
        config = with_hole_contacts(config)
    env = FR3PegInHoleCartesianEnv(config)
    env.reset(seed=args.seed)
    print("start", env._get_info())
    for step in range(env.config.max_episode_steps):
        if step % args.stride == 0:
            print(step, env._get_info(), "action", env.expert_action().tolist())
        _, _, terminated, truncated, info = env.step(env.expert_action())
        if terminated or truncated:
            print("done", step + 1, info)
            break


if __name__ == "__main__":
    main()
