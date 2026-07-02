# Status v0

Date: 2026-07-02

## Environment

- Conda environment: `sft`
- Python: 3.9.22
- MuJoCo: 3.2.7
- Gymnasium: 0.29.1
- Stable-Baselines3: 2.3.2
- PyTorch CUDA: available

## Implemented

- Minimal MuJoCo scaffold for an FR3-style 7-DoF arm, peg, and hole.
- Hole xy randomization within a 10 cm x 10 cm square.
- Peg-to-flange xy mounting offset randomization within 0.5 cm x 0.5 cm.
- Gymnasium environment `FR3PegInHoleEnv`.
- Noisy observations for hole/peg/flange derived quantities.
- True simulation state is used only for reward and diagnostic info.
- PPO training and evaluation scripts.

## Verified Commands

```powershell
conda run -n sft python scripts\check_mujoco.py
conda run -n sft python scripts\smoke_env.py
conda run -n sft python scripts\train_ppo.py --timesteps 1024 --run-name smoke_ppo --device cpu
conda run -n sft python scripts\eval_policy.py --model models\smoke_ppo.zip --episodes 3
```

## Smoke Test Results

- `check_mujoco.py`: passed.
- `smoke_env.py`: passed SB3 `check_env`; observation shape `(27,)`, action shape `(7,)`.
- `train_ppo.py`: completed 1024 timesteps and saved `models/smoke_ppo.zip`.
- `eval_policy.py`: loaded the smoke model and ran 3 episodes.

The smoke model has not been trained enough to solve the task; zero success is expected.

## Next Step

Run a longer first training pass:

```powershell
conda run -n sft python scripts\train_ppo.py --timesteps 200000 --run-name ppo_v0 --device auto
```

Then evaluate:

```powershell
conda run -n sft python scripts\eval_policy.py --model models\ppo_v0.zip --episodes 100
```

If learning is weak, upgrade v1 from joint-delta control to Cartesian/IK control and add curriculum stages.
