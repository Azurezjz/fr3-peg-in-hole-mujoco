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
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "expert_contact_s0.npz")
    parser.add_argument("--enable-hole-contacts", action="store_true")
    parser.add_argument("--success-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = make_curriculum_config(args.stage)
    if args.enable_hole_contacts:
        config = with_hole_contacts(config)
    env = FR3PegInHoleCartesianEnv(config)

    obs_batches: list[np.ndarray] = []
    action_batches: list[np.ndarray] = []
    episode_successes = 0
    collected_episodes = 0

    for episode in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + episode)
        done = False
        ep_obs: list[np.ndarray] = []
        ep_actions: list[np.ndarray] = []
        info = {}
        while not done:
            action = env.expert_action().astype(np.float32)
            ep_obs.append(obs.astype(np.float32))
            ep_actions.append(action)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        success = bool(info.get("success", False))
        episode_successes += int(success)
        if success or not args.success_only:
            obs_batches.append(np.asarray(ep_obs, dtype=np.float32))
            action_batches.append(np.asarray(ep_actions, dtype=np.float32))
            collected_episodes += 1

    if not obs_batches:
        raise RuntimeError("No demonstrations collected. Try disabling --success-only or using an easier stage.")

    observations = np.concatenate(obs_batches, axis=0)
    actions = np.concatenate(action_batches, axis=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        observations=observations,
        actions=actions,
        stage=np.asarray(args.stage, dtype=np.int64),
        contacts=np.asarray(bool(args.enable_hole_contacts)),
        source_episodes=np.asarray(args.episodes, dtype=np.int64),
        successful_episodes=np.asarray(episode_successes, dtype=np.int64),
        collected_episodes=np.asarray(collected_episodes, dtype=np.int64),
    )

    print(f"output={args.output}")
    print(f"stage={args.stage}")
    print(f"hole_contacts={'enabled' if args.enable_hole_contacts else 'disabled'}")
    print(f"source_episodes={args.episodes}")
    print(f"successful_episodes={episode_successes}")
    print(f"collected_episodes={collected_episodes}")
    print(f"samples={len(observations)}")
    print(f"obs_shape={observations.shape}")
    print(f"action_shape={actions.shape}")


if __name__ == "__main__":
    main()
