# Cynaris AI/ML Internship | Three-Week Work

A clean, reproducible Python repository for the 15 daily tasks in the supplied internship plan.

## Weeks
- Week 1: Python/NumPy, Pandas, data loading and cleaning, EDA, visualisation
- Week 2: encoding and feature selection, scaling, SMOTE, splitting/CV, preprocessing pipeline
- Week 3: linear regression, logistic regression, decision trees/random forests, SVM/KNN, hyperparameter tuning

## Setup (Windows PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```
If Python 3.12 is unavailable, use `py -0p` to list installed versions and replace `-3.12`.

## Run a day
```powershell
.\.venv\Scripts\python.exe Week-01\Day-01\main.py
```
Run all 15 scripts from the repository root:
```powershell
.\.venv\Scripts\python.exe scripts\run_all.py
```
Plots and generated CSV files are saved in each day's `outputs/` directory.

## Quality checks
```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Important source-plan notes
The supplied plan contains mismatches between some day titles, task lists, and sample code. This repository follows each day's stated title/objective as the primary learning target and documents the mismatches in `docs/plan-notes.md`. In particular, W2D1 and W2D2 repeat encoding/scaling/SelectKBest tasks, W2D2's sample code instead demonstrates imputation, W2D3's sample demonstrates feature engineering rather than SMOTE, W3D2's task list repeats regression while its sample is logistic classification, W3D4's sample is Random Forest vs Decision Tree rather than SVM/KNN, and W3D5's sample compares classifiers rather than performing GridSearch/RandomizedSearch. These differences are documented rather than hidden.

## Evidence and integrity
- Capture your own terminal output/plots after running each task.
- Complete `WORKLOG.md` with the actual time spent and what you did.
- Complete `docs/ai-interaction-log.md` only for real mentor/AI interactions.
- Do not claim a PR, review, attendance, CIA interaction, or work duration unless it actually happened.
- Each task's README includes deliverables and self-review prompts.
