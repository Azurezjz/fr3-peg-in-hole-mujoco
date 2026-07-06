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
from fr3_peg_in_hole.envs.multi_hole_cartesian_env import (  # noqa: E402
    FR3MultiHoleCartesianEnv,
    make_multi_hole_config,
    with_multi_hole_contacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "expert_contact_s0.npz")
    parser.add_argument("--enable-hole-contacts", action="store_true")
    parser.add_argument("--success-only", action="store_true")
    parser.add_argument("--multi-hole", action="store_true")
    parser.add_argument("--balanced-targets", action="store_true")
    parser.add_argument("--target-ids", type=str, default=None)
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

    obs_batches: list[np.ndarray] = []
    action_batches: list[np.ndarray] = []
    episode_successes = 0
    collected_episodes = 0
    target_counts = [0 for _ in range(6)]
    target_successes = [0 for _ in range(6)]
    target_collected = [0 for _ in range(6)]
    target_ids = None
    if args.target_ids is not None:
        target_ids = [int(item) for item in args.target_ids.split(",") if item.strip()]
        if not target_ids or any(target_id < 0 or target_id > 5 for target_id in target_ids):
            raise ValueError("--target-ids must be a comma-separated subset of 0,1,2,3,4,5")

    for episode in range(args.episodes):
        reset_options = None
        if args.multi_hole:
            if target_ids is not None:
                reset_options = {"target_hole_id": target_ids[episode % len(target_ids)]}
            elif args.balanced_targets:
                reset_options = {"target_hole_id": episode % 6}
        obs, _ = env.reset(seed=args.seed + episode, options=reset_options)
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
        target_id = info.get("target_hole_id")
        if target_id is not None:
            target_counts[int(target_id)] += 1
            target_successes[int(target_id)] += int(success)
        episode_successes += int(success)
        if success or not args.success_only:
            obs_batches.append(np.asarray(ep_obs, dtype=np.float32))
            action_batches.append(np.asarray(ep_actions, dtype=np.float32))
            collected_episodes += 1
            if target_id is not None:
                target_collected[int(target_id)] += 1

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
        multi_hole=np.asarray(bool(args.multi_hole)),
        balanced_targets=np.asarray(bool(args.balanced_targets)),
        target_ids=np.asarray(target_ids if target_ids is not None else [], dtype=np.int64),
        source_episodes=np.asarray(args.episodes, dtype=np.int64),
        successful_episodes=np.asarray(episode_successes, dtype=np.int64),
        collected_episodes=np.asarray(collected_episodes, dtype=np.int64),
    )

    print(f"output={args.output}")
    print(f"stage={args.stage}")
    print(f"multi_hole={'enabled' if args.multi_hole else 'disabled'}")
    print(f"balanced_targets={'enabled' if args.balanced_targets else 'disabled'}")
    print(f"target_ids={target_ids if target_ids is not None else 'all'}")
    print(f"hole_contacts={'enabled' if args.enable_hole_contacts else 'disabled'}")
    print(f"source_episodes={args.episodes}")
    print(f"successful_episodes={episode_successes}")
    print(f"collected_episodes={collected_episodes}")
    print(f"samples={len(observations)}")
    print(f"obs_shape={observations.shape}")
    print(f"action_shape={actions.shape}")
    if args.multi_hole:
        for target_id, count in enumerate(target_counts):
            success_rate = target_successes[target_id] / count if count else 0.0
            print(
                f"target_{target_id}: "
                f"source={count} "
                f"success={target_successes[target_id]} "
                f"collected={target_collected[target_id]} "
                f"success_rate={success_rate:.3f}"
            )


if __name__ == "__main__":
    main()
