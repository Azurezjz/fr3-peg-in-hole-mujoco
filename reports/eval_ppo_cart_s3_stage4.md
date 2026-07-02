# Evaluation: PPO Cartesian S3 on Stage 4

Date: 2026-07-02

## Model

```text
models/ppo_cart_s3.zip
```

## Command

```powershell
conda run -n sft python scripts\eval_cartesian_policy.py --model models\ppo_cart_s3.zip --stage 4 --episodes 1000
```

## Result

```text
stage=4
episodes=1000
successes=998
success_rate=0.998
avg_return=42.8022
avg_final_xy_m=0.00532
avg_final_insert_depth_m=0.02913
```

## Interpretation

The curriculum-trained Cartesian/IK PPO policy exceeds the 90% target on the
stage 4 randomized evaluation:

- hole xy randomization: 10 cm x 10 cm
- peg-to-flange xy randomization: 0.5 cm x 0.5 cm
- noisy observation enabled

Current limitation: v1 disables hole wall contacts so the policy can first learn
search, alignment, and insertion behavior. A stricter contact-rich version should
fine-tune from this checkpoint with hole contacts enabled.
