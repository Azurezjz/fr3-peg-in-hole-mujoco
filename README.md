# FR3 Multi-Hole Peg-in-Hole MuJoCo

MuJoCo-based Franka FR3-style peg-in-hole simulation and policy training project for the SJTU assessment task.

## Task

The robot inserts a 2.0 cm diameter cylindrical peg into one specified hole among a rigid 2 x 3 array of identical hole objects.

Key settings:

- Robot: Franka FR3-style 7-DoF arm.
- Peg diameter: 2.0 cm.
- Hole diameter: 2.3 cm.
- Hole layout: 2 x 3 matrix, 6 holes total.
- Hole center spacing: 3 cm.
- Hole-array randomization: 10 cm x 10 cm reachable workspace.
- Peg-to-flange uncertainty: 0.5 cm x 0.5 cm random mounting offset.
- Policy observation: noisy observations only; the policy does not directly receive noiseless peg/hole poses.
- Final evaluation: stage 4 randomization with hole-wall contacts enabled.

The final submitted checkpoint is a single policy network:

```text
models/ppo_multi_router_distill_s4.zip
```

## Final Result

Final balanced evaluation uses 1200 episodes, with each of the 6 target holes evaluated 200 times:

```text
stage=4
multi_hole=enabled
hole_contacts=enabled
episodes=1200
successes=1131
success_rate=0.943
avg_return=33.5355
avg_final_xy_m=0.00899
avg_final_insert_depth_m=0.00769
target_0_success_rate=0.900 count=200
target_1_success_rate=0.955 count=200
target_2_success_rate=0.945 count=200
target_3_success_rate=0.895 count=200
target_4_success_rate=1.000 count=200
target_5_success_rate=0.960 count=200
```

The overall success rate is 94.3%. Per-hole success rates are close to or above 90% under balanced target-hole evaluation.

## Repository Layout

```text
assets/scene/fr3_multi_hole_sanity.xml       Multi-hole MuJoCo scene
fr3_peg_in_hole/envs/                         Gymnasium-compatible environments
scripts/train_ppo_cartesian.py                PPO training and fine-tuning
scripts/bc_train_cartesian.py                 Behavior cloning / distillation
scripts/collect_policy_demos.py               Policy demonstration collection
scripts/eval_cartesian_policy.py              Single-policy evaluation
scripts/eval_policy_router.py                 Router diagnostic evaluation
models/ppo_multi_router_distill_s4.zip        Final single-policy checkpoint
reports/final_multi_hole_report.md            Brief experiment report
reports/final_multi_hole_eval_1200.txt        Final 1200-episode evaluation output
```

## Environment

The project was developed on Windows with a conda environment named `sft`.

Core dependencies:

```text
python=3.9
mujoco==3.2.7
gymnasium==0.29.1
stable-baselines3==2.3.2
torch
numpy
```

Install with pip inside an existing conda environment:

```powershell
conda activate sft
pip install -r requirements.txt
```

Or create a new conda environment:

```powershell
conda env create -f environment.yml
conda activate fr3-peg
```

## Quick Evaluation

Run from the repository root:

```powershell
conda run -n sft python scripts\eval_cartesian_policy.py --model models\ppo_multi_router_distill_s4.zip --stage 4 --episodes 1200 --enable-hole-contacts --multi-hole --balanced-targets
```

For a faster smoke evaluation:

```powershell
conda run -n sft python scripts\eval_cartesian_policy.py --model models\ppo_multi_router_distill_s4.zip --stage 4 --episodes 120 --enable-hole-contacts --multi-hole --balanced-targets
```

## Notes

- The arm is a simplified FR3-style MuJoCo 7-DoF model, not the full official FR3 asset with detailed meshes and actuator calibration.
- The final reported result uses hole-wall contacts.
- Noiseless simulator state is used internally for reward, success checking, and demonstration generation; policy inputs use noisy observations.
- Intermediate checkpoints and demonstration datasets are intentionally excluded from the final GitHub submission.
