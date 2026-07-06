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
    parser.add_argument("--demo", type=Path, required=True)
    parser.add_argument("--stage", type=int, default=0)
    parser.add_argument("--load", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "bc_contact_s0.zip")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--loss", choices=["mse", "nll"], default="mse")
    parser.add_argument("--z-weight", type=float, default=1.0)
    parser.add_argument("--close-weight", type=float, default=1.0)
    parser.add_argument("--close-xy-threshold", type=float, default=0.018)
    parser.add_argument("--target-weight-id", type=int, default=None)
    parser.add_argument("--target-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--enable-hole-contacts", action="store_true")
    parser.add_argument("--multi-hole", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = np.load(args.demo)
    observations = data["observations"].astype(np.float32)
    actions = data["actions"].astype(np.float32)
    if len(observations) != len(actions):
        raise ValueError("observations and actions length mismatch")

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

    if args.load is not None:
        model = PPO.load(args.load, env=env, device=args.device)
    else:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=0,
            seed=args.seed,
            device=args.device,
            n_steps=1024,
            batch_size=256,
            gamma=0.98,
            learning_rate=args.lr,
            ent_coef=0.0,
            policy_kwargs={"net_arch": [256, 256, 128]},
        )

    device = model.policy.device
    obs_tensor = torch.as_tensor(observations, device=device)
    act_tensor = torch.as_tensor(actions, device=device)
    action_weights = torch.ones(actions.shape[1], device=device)
    action_weights[2] = float(args.z_weight)

    sample_weights = torch.ones(len(observations), device=device)
    if args.target_weight_id is not None:
        if not args.multi_hole:
            raise ValueError("--target-weight-id requires --multi-hole")
        if args.target_weight_id < 0 or args.target_weight_id > 5:
            raise ValueError("--target-weight-id must be in [0, 5]")
        target_one_hot_start = env.model.nq + env.model.nv + 18 + 3 + 3
        target_one_hot = obs_tensor[:, target_one_hot_start : target_one_hot_start + 6]
        target_mask = target_one_hot[:, args.target_weight_id] > 0.5
        sample_weights = torch.where(
            target_mask,
            torch.full_like(sample_weights, float(args.target_weight)),
            sample_weights,
        )
    if args.close_weight != 1.0:
        if args.multi_hole:
            peg_to_target_start = env.model.nq + env.model.nv + 18
        else:
            peg_to_target_start = env.model.nq + env.model.nv + 3
        peg_to_target = obs_tensor[:, peg_to_target_start : peg_to_target_start + 3]
        close_mask = torch.linalg.norm(peg_to_target[:, :2], dim=1) < args.close_xy_threshold
        sample_weights = torch.where(
            close_mask,
            torch.full_like(sample_weights, float(args.close_weight)),
            sample_weights,
        )
    optimizer = model.policy.optimizer
    for group in optimizer.param_groups:
        group["lr"] = args.lr

    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)
    n_samples = len(observations)

    for epoch in range(args.epochs):
        perm = torch.randperm(n_samples, generator=generator)
        losses = []
        for start in range(0, n_samples, args.batch_size):
            batch_idx = perm[start : start + args.batch_size].to(device)
            batch_obs = obs_tensor[batch_idx]
            batch_actions = act_tensor[batch_idx]

            distribution = model.policy.get_distribution(batch_obs)
            if args.loss == "mse":
                mean_actions = distribution.distribution.mean
                sq_error = (mean_actions - batch_actions).pow(2) * action_weights
                loss_per_sample = sq_error.mean(dim=1)
                loss = (loss_per_sample * sample_weights[batch_idx]).mean()
            else:
                log_prob = distribution.log_prob(batch_actions)
                entropy = distribution.entropy()
                loss = -log_prob.mean() - 0.001 * entropy.mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 0.5)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        print(f"epoch={epoch + 1} loss={sum(losses) / len(losses):.6f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    print(f"saved_model={args.output}")
    print(f"samples={n_samples}")
    print(f"epochs={args.epochs}")
    print(f"loss_type={args.loss}")
    print(f"z_weight={args.z_weight}")
    print(f"close_weight={args.close_weight}")
    print(f"target_weight_id={args.target_weight_id}")
    print(f"target_weight={args.target_weight}")


if __name__ == "__main__":
    main()
