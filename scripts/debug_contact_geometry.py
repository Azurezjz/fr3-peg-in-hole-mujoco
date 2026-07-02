from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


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
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--stride", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = FR3PegInHoleCartesianEnv(with_hole_contacts(make_curriculum_config(args.stage)))
    env.reset(seed=args.seed)
    peg_body_id = env.model.body("peg_mount").id
    for step in range(args.steps + 1):
        if step % args.stride == 0:
            xmat = env.data.xmat[peg_body_id].reshape(3, 3)
            local_axes_world = {
                "x": xmat[:, 0].tolist(),
                "y": xmat[:, 1].tolist(),
                "z": xmat[:, 2].tolist(),
                "-z": (-xmat[:, 2]).tolist(),
            }
            print(
                step,
                env._get_info(),
                "axes",
                local_axes_world,
                "action",
                env.expert_action().tolist(),
            )
        _, _, terminated, truncated, info = env.step(env.expert_action())
        if terminated or truncated:
            print("done", step + 1, info)
            break


if __name__ == "__main__":
    main()
