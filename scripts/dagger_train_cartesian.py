from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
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
    parser.add_argument("--stage", type=int, default=0)
    parser.add_argument("--init-model", type=Path, required=True)
    parser.add_argument("--seed-demo", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "dagger_contact_s0.zip")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--episodes-per-iter", type=int, default=100)
    parser.add_argument("--epochs-per-iter", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--enable-hole-contacts", action="store_true")
    parser.add_argument("--multi-hole", action="store_true")
    return parser.parse_args()


def train_bc(
    model: PPO,
    observations: np.ndarray,
    actions: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> float:
    device = model.policy.device
    obs_tensor = torch.as_tensor(observations.astype(np.float32), device=device)
    act_tensor = torch.as_tensor(actions.astype(np.float32), device=device)
    optimizer = model.policy.optimizer
    for group in optimizer.param_groups:
        group["lr"] = lr

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    n_samples = len(observations)
    last_loss = 0.0
    for _ in range(epochs):
        perm = torch.randperm(n_samples, generator=generator)
        losses = []
        for start in range(0, n_samples, batch_size):
            batch_idx = perm[start : start + batch_size].to(device)
            distribution = model.policy.get_distribution(obs_tensor[batch_idx])
            mean_actions = distribution.distribution.mean
            loss = torch.nn.functional.mse_loss(mean_actions, act_tensor[batch_idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 0.5)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        last_loss = sum(losses) / len(losses)
    return last_loss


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
    model = PPO.load(args.init_model, env=env, device=args.device)

    obs_parts: list[np.ndarray] = []
    act_parts: list[np.ndarray] = []
    if args.seed_demo is not None:
        data = np.load(args.seed_demo)
        obs_parts.append(data["observations"].astype(np.float32))
        act_parts.append(data["actions"].astype(np.float32))

    for iteration in range(args.iterations):
        iter_obs: list[np.ndarray] = []
        iter_actions: list[np.ndarray] = []
        successes = 0
        total_steps = 0

        for episode in range(args.episodes_per_iter):
            obs, _ = env.reset(seed=args.seed + iteration * args.episodes_per_iter + episode)
            done = False
            info = {}
            while not done:
                expert_action = env.expert_action().astype(np.float32)
                iter_obs.append(obs.astype(np.float32))
                iter_actions.append(expert_action)
                policy_action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(policy_action)
                done = terminated or truncated
                total_steps += 1
            successes += int(bool(info.get("success", False)))

        obs_parts.append(np.asarray(iter_obs, dtype=np.float32))
        act_parts.append(np.asarray(iter_actions, dtype=np.float32))
        observations = np.concatenate(obs_parts, axis=0)
        actions = np.concatenate(act_parts, axis=0)
        loss = train_bc(
            model,
            observations,
            actions,
            epochs=args.epochs_per_iter,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed + iteration,
        )
        print(
            f"iteration={iteration + 1} "
            f"rollout_success_rate={successes / args.episodes_per_iter:.3f} "
            f"rollout_steps={total_steps} "
            f"dataset_samples={len(observations)} "
            f"bc_loss={loss:.6f}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    print(f"saved_model={args.output}")


if __name__ == "__main__":
    main()
