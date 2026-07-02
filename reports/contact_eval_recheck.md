# Contact Evaluation Recheck

Date: 2026-07-02

## Why This Check Was Needed

The previous `ppo_cart_s3` result achieved 99.8% success on stage 4 with hole wall
contacts disabled. For the default interpretation of a physical peg-in-hole task,
hole wall collision/contact should be enabled.

## Added Interface

The Cartesian scripts now support:

```powershell
--enable-hole-contacts
```

This evaluates or trains with collision enabled for the four hole-wall geoms.

## Results

Policy checkpoint:

```text
models/ppo_cart_s3.zip
```

Stage 4 contact-enabled evaluation:

```text
conda run -n sft python scripts\eval_cartesian_policy.py --model models\ppo_cart_s3.zip --stage 4 --episodes 200 --enable-hole-contacts
```

Result:

```text
stage=4
hole_contacts=enabled
episodes=200
successes=0
success_rate=0.000
avg_return=-93.6240
avg_final_xy_m=0.06766
avg_final_insert_depth_m=0.02985
```

Stage 0 contact-enabled evaluation:

```text
stage=0
hole_contacts=enabled
episodes=100
successes=0
success_rate=0.000
avg_return=-112.6542
avg_final_xy_m=0.07629
avg_final_insert_depth_m=0.03775
```

Stage 0 contact-enabled scripted expert:

```text
stage=0
hole_contacts=enabled
episodes=20
successes=0
success_rate=0.000
avg_return=139.0353
```

## Interpretation

The current policy is useful as a pretraining checkpoint, but the strict
contact-enabled task is not solved yet. Because the scripted expert also fails
with contacts enabled, the next step should be contact-environment/controller
repair rather than simply running longer PPO.
