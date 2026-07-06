from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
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
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--enable-hole-contacts", action="store_true")
    parser.add_argument("--balanced-targets", action="store_true")
    parser.add_argument("--success-only", action="store_true")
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

    obs_batches: list[np.ndarray] = []
    action_batches: list[np.ndarray] = []
    successes = 0
    collected = 0
    target_counts = [0 for _ in range(6)]
    target_successes = [0 for _ in range(6)]
    target_collected = [0 for _ in range(6)]

    for episode in range(args.episodes):
        reset_options = None
        if args.balanced_targets:
            reset_options = {"target_hole_id": episode % 6}
        obs, _ = env.reset(seed=args.seed + episode, options=reset_options)
        target_id = int(env.target_hole_id)
        if target_id == 3:
            model = target3_model
        elif target_id == 4 and target4_model is not None:
            model = target4_model
        else:
            model = default_model
        done = False
        info = {}
        ep_obs: list[np.ndarray] = []
        ep_actions: list[np.ndarray] = []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            ep_obs.append(obs.astype(np.float32))
            ep_actions.append(action.astype(np.float32))
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        target_id = int(info.get("target_hole_id", target_id))
        success = bool(info.get("success", False))
        target_counts[target_id] += 1
        target_successes[target_id] += int(success)
        successes += int(success)
        if success or not args.success_only:
            obs_batches.append(np.asarray(ep_obs, dtype=np.float32))
            action_batches.append(np.asarray(ep_actions, dtype=np.float32))
            target_collected[target_id] += 1
            collected += 1

    if not obs_batches:
        raise RuntimeError("No policy demonstrations collected.")

    observations = np.concatenate(obs_batches, axis=0)
    actions = np.concatenate(action_batches, axis=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        observations=observations,
        actions=actions,
        source_episodes=np.asarray(args.episodes, dtype=np.int64),
        successful_episodes=np.asarray(successes, dtype=np.int64),
        collected_episodes=np.asarray(collected, dtype=np.int64),
    )
    print(f"output={args.output}")
    print(f"source_episodes={args.episodes}")
    print(f"successful_episodes={successes}")
    print(f"collected_episodes={collected}")
    print(f"samples={len(observations)}")
    print(f"obs_shape={observations.shape}")
    print(f"action_shape={actions.shape}")
    for target_id, count in enumerate(target_counts):
        rate = target_successes[target_id] / count if count else 0.0
        print(
            f"target_{target_id}: source={count} success={target_successes[target_id]} "
            f"collected={target_collected[target_id]} success_rate={rate:.3f}"
        )


if __name__ == "__main__":
    main()
