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

Expected important included files:

```text
README.md
requirements.txt
environment.yml
assets/
fr3_peg_in_hole/
scripts/
reports/final_contact_report.md
reports/final_eval_stage4_contact.txt
models/dagger_contact_s0_v2.zip
data/expert_contact_s0_200.npz
```

Ignored local artifacts include:

```text
runs/
__pycache__/
old intermediate models
smoke demo data
```

Create the first commit:

```powershell
git add .
git commit -m "Initial FR3 peg-in-hole MuJoCo project"
```

After creating an empty GitHub repository, connect and push:

```powershell
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```
