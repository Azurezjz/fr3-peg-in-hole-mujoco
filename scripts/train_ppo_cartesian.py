from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor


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


class TargetScheduleWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, target_ids: list[int]) -> None:
        super().__init__(env)
        if not target_ids:
            raise ValueError("target_ids must not be empty")
        if any(target_id < 0 or target_id > 5 for target_id in target_ids):
            raise ValueError("target_ids must be in [0, 5]")
        self.target_ids = target_ids
        self.episode_idx = 0

    def reset(self, *, seed=None, options=None):  # type: ignore[no-untyped-def]
        options = dict(options or {})
        options["target_hole_id"] = self.target_ids[self.episode_idx % len(self.target_ids)]
        self.episode_idx += 1
        return self.env.reset(seed=seed, options=options)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--stage", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--run-name", type=str, default="ppo_cart_stage0")
    parser.add_argument("--load", type=Path, default=None)
    parser.add_argument("--enable-hole-contacts", action="store_true")
    parser.add_argument("--multi-hole", action="store_true")
    parser.add_argument("--balanced-targets", action="store_true")
    parser.add_argument("--target-ids", type=str, default=None)
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--ent-coef", type=float, default=0.002)
    parser.add_argument("--n-steps", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_dir = ROOT / "runs" / args.run_name
    model_dir = ROOT / "models"
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    if args.multi_hole:
        config = make_multi_hole_config(args.stage)
        if args.enable_hole_contacts:
            config = with_multi_hole_contacts(config)
        raw_env = FR3MultiHoleCartesianEnv(config)
        if args.target_ids is not None:
            target_ids = [int(item) for item in args.target_ids.split(",") if item.strip()]
            raw_env = TargetScheduleWrapper(raw_env, target_ids)
        elif args.balanced_targets:
            raw_env = TargetScheduleWrapper(raw_env, list(range(6)))
    else:
        config = make_curriculum_config(args.stage)
        if args.enable_hole_contacts:
            config = with_hole_contacts(config)
        raw_env = FR3PegInHoleCartesianEnv(config)
    env = Monitor(raw_env, str(log_dir / "monitor.csv"))
    if args.load is not None:
        model = PPO.load(args.load, env=env, device=args.device)
        model.tensorboard_log = str(ROOT / "runs")
    else:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            seed=args.seed,
            tensorboard_log=str(ROOT / "runs"),
            device=args.device,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            gamma=0.98,
            learning_rate=args.learning_rate,
            ent_coef=args.ent_coef,
            policy_kwargs={"net_arch": [256, 256, 128]},
        )
    model.learn(total_timesteps=args.timesteps, tb_log_name=args.run_name)
    out_path = model_dir / f"{args.run_name}.zip"
    model.save(out_path)
    print(f"saved_model={out_path}")


if __name__ == "__main__":
    main()
