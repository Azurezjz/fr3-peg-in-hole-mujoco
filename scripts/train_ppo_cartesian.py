from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fr3_peg_in_hole.envs.peg_in_hole_cartesian_env import (  # noqa: E402
    FR3PegInHoleCartesianEnv,
    make_curriculum_config,
    with_hole_contacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--stage", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--run-name", type=str, default="ppo_cart_stage0")
    parser.add_argument("--load", type=Path, default=None)
    parser.add_argument("--enable-hole-contacts", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_dir = ROOT / "runs" / args.run_name
    model_dir = ROOT / "models"
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    config = make_curriculum_config(args.stage)
    if args.enable_hole_contacts:
        config = with_hole_contacts(config)
    env = Monitor(FR3PegInHoleCartesianEnv(config), str(log_dir / "monitor.csv"))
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
            n_steps=1024,
            batch_size=256,
            gamma=0.98,
            learning_rate=2.5e-4,
            ent_coef=0.002,
            policy_kwargs={"net_arch": [256, 256, 128]},
        )
    model.learn(total_timesteps=args.timesteps, tb_log_name=args.run_name)
    out_path = model_dir / f"{args.run_name}.zip"
    model.save(out_path)
    print(f"saved_model={out_path}")


if __name__ == "__main__":
    main()
