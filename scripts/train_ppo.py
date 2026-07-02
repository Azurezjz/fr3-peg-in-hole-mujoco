from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fr3_peg_in_hole.envs.peg_in_hole_env import FR3PegInHoleEnv  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--run-name", type=str, default="ppo_v0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_dir = ROOT / "runs" / args.run_name
    model_dir = ROOT / "models"
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    env = Monitor(FR3PegInHoleEnv(), str(log_dir / "monitor.csv"))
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
        learning_rate=3e-4,
        policy_kwargs={"net_arch": [256, 256, 128]},
    )
    model.learn(total_timesteps=args.timesteps, tb_log_name=args.run_name)
    out_path = model_dir / f"{args.run_name}.zip"
    model.save(out_path)
    print(f"saved_model={out_path}")


if __name__ == "__main__":
    main()
