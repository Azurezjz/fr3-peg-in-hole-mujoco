# Contact v2 Status

Date: 2026-07-02

## Fixes

- Adjusted peg mounting orientation so the peg insertion axis starts close to vertical.
- Moved the hole workspace center near the reset peg tip while preserving the 10 cm x 10 cm randomization range.
- Added a weak insertion-axis stabilization term in Cartesian IK.
- Added `--enable-hole-contacts` to training, evaluation, expert, smoke, and debug scripts.

## Contact Expert Check

```powershell
conda run -n sft python scripts\check_expert_cartesian.py --stage 0 --episodes 20 --enable-hole-contacts
conda run -n sft python scripts\check_expert_cartesian.py --stage 4 --episodes 20 --enable-hole-contacts
```

Results:

```text
stage 0 contact expert success_rate = 1.000
stage 4 contact expert success_rate = 0.500
```

This means the contact environment is now physically insertable in the easy
case, and partly solvable under full randomization.

## Old Policy Recheck

Checkpoint:

```text
models/ppo_cart_s3.zip
```

Results after the contact v2 environment fixes:

```text
stage 0 contacts enabled: success_rate = 0.100
stage 4 contacts enabled: success_rate = 0.060
```

The old no-contact policy is not sufficient for the strict contact task. It can
be used as a warm start, but contact-enabled curriculum training is still needed.

## Next Training

Recommended first contact fine-tuning command:

```powershell
conda run -n sft python scripts\train_ppo_cartesian.py --timesteps 800000 --stage 0 --run-name ppo_contact_s0 --load models\ppo_cart_s3.zip --device cpu --enable-hole-contacts
```

Then evaluate:

```powershell
conda run -n sft python scripts\eval_cartesian_policy.py --model models\ppo_contact_s0.zip --stage 0 --episodes 200 --enable-hole-contacts
conda run -n sft python scripts\eval_cartesian_policy.py --model models\ppo_contact_s0.zip --stage 1 --episodes 200 --enable-hole-contacts
```
