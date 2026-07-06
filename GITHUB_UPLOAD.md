# GitHub Upload Guide

Use `fr3_peg_in_hole` as the GitHub repository root.

```powershell
cd C:\Users\74764\Desktop\sjtu\fr3_peg_in_hole
```

This directory has already been initialized as a Git repository on branch `main`.

If Git reports a `dubious ownership` or `safe.directory` error, run:

```powershell
git config --global --add safe.directory C:/Users/74764/Desktop/sjtu/fr3_peg_in_hole
```

Then check the files that will be committed:

```powershell
git status
```

Expected important included files for the final multi-hole submission:

```text
README.md
requirements.txt
environment.yml
assets/scene/fr3_multi_hole_sanity.xml
fr3_peg_in_hole/envs/multi_hole_cartesian_env.py
scripts/train_ppo_cartesian.py
scripts/bc_train_cartesian.py
scripts/collect_policy_demos.py
scripts/eval_cartesian_policy.py
scripts/eval_policy_router.py
reports/final_multi_hole_report.md
reports/final_multi_hole_eval_1200.txt
models/ppo_multi_router_distill_s4.zip
```

Ignored local artifacts include:

```text
runs/
__pycache__/
intermediate models
training demonstration data
debug scripts
```

Create the first commit:

```powershell
git add .
git commit -m "Add final FR3 multi-hole peg-in-hole policy"
```

After creating an empty GitHub repository, connect and push:

```powershell
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```
