# Workflow

How we move from a question to a logged result, and how code gets into `main`.

## The loop
```
question / hypothesis
   → GitHub issue ("Experiment" template)            what, why, success criterion
   → experiment card in experiments/cards/           filled BEFORE running
   → branch  exp/E###-<slug>
   → config  configs/experiments/E###_<slug>.yaml
   → run(s)  (≥ 3 seeds for anything we'll report)
   → results into the card + a row in experiments/REGISTRY.md
   → PR → merge to main → close issue
   → if a design decision changed: docs/decisions.md
```
Writing the success criterion before running stops us from moving the goalposts afterwards.

## Branches
| Prefix | Use |
|---|---|
| `main` | always runnable; protected, merge via PR |
| `feat/<slug>` | new code (loader, model, metric) |
| `exp/E###-<slug>` | an experiment: config + card + small code tweaks it needs |
| `data/<dataset>` | dataset preparer + dataset card |
| `docs/<slug>` | docs-only changes |
| `fix/<slug>` | bug fixes |

## Commits
Short imperative subject, optional prefix: `data: add DIAT-µSAT preparer`, `exp: E003 RadMamba flat baseline`,
`docs: record taxonomy decision`. Keep commits small enough to review in a few minutes.

## Experiment IDs
- Sequential: `E001`, `E002`, … Allocate the next free number in `experiments/REGISTRY.md` when you open the issue.
- An ID is never reused, even if the experiment is abandoned (mark it `abandoned` with a reason:
  negative results are results).

## What never goes into git
Raw or processed data, checkpoints, run folders, API keys, `CLAUDE.local.md`.
Data locations and download steps go in the dataset card instead.

## Working with Colab / Kaggle
1. Push your branch.
2. In the notebook: clone the repo at that branch, install requirements, mount data
   (Drive folder or Kaggle dataset, paths set in the config, not in code).
3. Run the script (`python scripts/train.py --config ...`), not notebook-only code.
4. Copy the run's summary back into the experiment card and commit it.

## End of a working session
- Update `docs/progress.md` (date, what was done, what's next).
- Push your branch even if unfinished, so teammates can see it.
