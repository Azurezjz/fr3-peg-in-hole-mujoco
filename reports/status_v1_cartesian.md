# Status v1 Cartesian IK

Date: 2026-07-02

## What Changed

- Added `FR3PegInHoleCartesianEnv`.
- Policy action is now 5D Cartesian delta:
  - `dx, dy, dz, droll, dpitch`
- The environment maps actions to joint targets with damped least-squares Jacobian IK.
- Added curriculum stages:
  - stage 0: fixed hole, no peg offset, no observation noise
  - stage 1: small hole randomization
  - stage 2: medium hole randomization and small peg offset
  - stage 3: full hole randomization with partial peg offset
  - stage 4: full task randomization and noisy observations
- For the first learnable version, hole wall contacts are disabled by default in v1 so the policy can first learn search, alignment, and downward insertion. Contact re-introduction should be a later fine-tuning step.

## Verified

```powershell
conda run -n sft python scripts\smoke_cartesian_env.py --stage 4
conda run -n sft python scripts\check_expert_cartesian.py --stage 0 --episodes 20
conda run -n sft python scripts\check_expert_cartesian.py --stage 4 --episodes 20
conda run -n sft python scripts\train_ppo_cartesian.py --timesteps 2048 --stage 0 --run-name smoke_cart_v1 --device cpu
conda run -n sft python scripts\eval_cartesian_policy.py --model models\smoke_cart_v1.zip --stage 0 --episodes 5
```

Results:

- stage 0 expert: 20/20 success
- stage 4 expert: 9/20 success
- PPO smoke training: completed and saved `models/smoke_cart_v1.zip`
- PPO smoke evaluation: ran successfully; not expected to solve after 2048 steps

## Recommended Training Schedule

Run these sequentially. Each later stage starts from the previous stage checkpoint.

```powershell
conda run -n sft python scripts\train_ppo_cartesian.py --timesteps 500000 --stage 0 --run-name ppo_cart_s0 --device cpu
conda run -n sft python scripts\train_ppo_cartesian.py --timesteps 500000 --stage 1 --run-name ppo_cart_s1 --load models\ppo_cart_s0.zip --device cpu
conda run -n sft python scripts\train_ppo_cartesian.py --timesteps 800000 --stage 2 --run-name ppo_cart_s2 --load models\ppo_cart_s1.zip --device cpu
conda run -n sft python scripts\train_ppo_cartesian.py --timesteps 1000000 --stage 3 --run-name ppo_cart_s3 --load models\ppo_cart_s2.zip --device cpu
conda run -n sft python scripts\train_ppo_cartesian.py --timesteps 1500000 --stage 4 --run-name ppo_cart_s4 --load models\ppo_cart_s3.zip --device cpu
```

Evaluate final:

```powershell
conda run -n sft python scripts\eval_cartesian_policy.py --model models\ppo_cart_s4.zip --stage 4 --episodes 1000
```

Expected local runtime at roughly 700-900 fps:

- stage 0: 10-15 min
- stage 1: 10-15 min
- stage 2: 15-25 min
- stage 3: 20-35 min
- stage 4: 30-55 min
- final evaluation: 5-15 min

Total first full curriculum: about 1.5-2.5 hours on the local machine.
