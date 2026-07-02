# FR3 Peg-in-Hole MuJoCo

MuJoCo-based FR3 peg-in-hole simulation and policy training project for the SJTU assessment task.

## Task

The task is to insert a 2.0 cm diameter cylindrical peg into a 2.3 cm diameter hole using a Franka FR3-style 7-DoF robot arm.

Key settings:

- Peg diameter: 2.0 cm.
- Hole diameter: 2.3 cm.
- Hole position randomization: 10 cm x 10 cm reachable workspace.
- Peg-to-flange uncertainty: 0.5 cm x 0.5 cm random mounting offset.
- Policy observation: noisy observations only; the policy does not directly receive noiseless peg/hole poses.
- Final evaluation: stage 4 randomization with hole-wall contacts enabled.
- Target success rate: at least 90%.

Final result:

```text
stage=4
hole_contacts=enabled
episodes=1000
successes=977
success_rate=0.977
avg_return=52.6545
avg_final_xy_m=0.00305
avg_final_insert_depth_m=0.02437
```

The final contact-enabled success rate is 97.7%.

## Repository Layout

```text
assets/scene/fr3_peg_in_hole_sanity.xml      MuJoCo scene and robot/task model
fr3_peg_in_hole/envs/                         Gymnasium-compatible environments
scripts/train_ppo_cartesian.py                PPO curriculum training
scripts/collect_expert_demos.py               Expert demonstration collection
scripts/bc_train_cartesian.py                 Behavior cloning
scripts/dagger_train_cartesian.py             DAgger training
scripts/eval_cartesian_policy.py              Policy evaluation
models/dagger_contact_s0_v2.zip               Final policy checkpoint
reports/final_contact_report.md               Brief experiment report
reports/final_eval_stage4_contact.txt         Final 1000-episode evaluation output
GITHUB_UPLOAD.md                              GitHub upload commands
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
conda run -n sft python scripts\eval_cartesian_policy.py --model models\dagger_contact_s0_v2.zip --stage 4 --episodes 1000 --enable-hole-contacts
```

For a faster smoke evaluation:

```powershell
conda run -n sft python scripts\eval_cartesian_policy.py --model models\dagger_contact_s0_v2.zip --stage 4 --episodes 200 --enable-hole-contacts
```

## Reproducing Training

The final policy was obtained with contact-enabled demonstrations, behavior cloning, and DAgger. The reproduction flow is:

```powershell
conda run -n sft python scripts\collect_expert_demos.py --stage 0 --episodes 200 --output data\expert_contact_s0_200.npz --success-only --enable-hole-contacts

conda run -n sft python scripts\bc_train_cartesian.py --demo data\expert_contact_s0_200.npz --stage 0 --output models\bc_contact_s0_200.zip --epochs 60 --batch-size 512 --lr 0.0003 --loss mse --device cpu --enable-hole-contacts

conda run -n sft python scripts\dagger_train_cartesian.py --stage 0 --init-model models\bc_contact_s0_200.zip --seed-demo data\expert_contact_s0_200.npz --output models\dagger_contact_s0_probe.zip --iterations 3 --episodes-per-iter 50 --epochs-per-iter 20 --batch-size 512 --lr 0.0003 --device cpu --enable-hole-contacts

conda run -n sft python scripts\dagger_train_cartesian.py --stage 0 --init-model models\dagger_contact_s0_probe.zip --seed-demo data\expert_contact_s0_200.npz --output models\dagger_contact_s0_v2.zip --iterations 5 --episodes-per-iter 100 --epochs-per-iter 20 --batch-size 512 --lr 0.0003 --device cpu --enable-hole-contacts
```

The exact final checkpoint is already included at:

```text
models/dagger_contact_s0_v2.zip
```

## Notes

- The arm is a simplified FR3-style MuJoCo 7-DoF model, not the full official FR3 asset with detailed meshes and actuator calibration.
- The final reported result uses hole-wall contacts. Earlier no-contact experiments are kept only as development records.
- Noiseless simulator state is used internally for reward, success checking, and expert labeling; policy inputs use noisy observations.
