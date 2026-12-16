# Door 03: Autofit on Playground S6E12

This repo is my entry for Advent of TabPFN, Door 03 ("Impress the Grandmaster"). It covers two
tracks:

- **Track A (Kaggle):** Autofit, a Claude Code plugin on top of TabPFN, ran a feature-engineering
  loop on Kaggle Playground Series S6E12 (employee attrition, ROC AUC). Two runs on the same table
  differed only in three steering notes I gave the second run. Write-up: [docs/A1_REPORT.md](docs/A1_REPORT.md).
  Discussion post: https://www.kaggle.com/competitions/playground-series-s6e12/discussion/768965
- **Track B:** the Autofit orchestration run by an agent that is not Claude, and the model backend
  ported to local open-weight models and a remote GPU server. Write-up: [docs/B2_REPORT.md](docs/B2_REPORT.md).

## Track A: what we found

- Both runs start from the same baseline, 0.835341 CV on one fold.
- The ensemble gains are +0.00040 (run 1, no notes) and +0.00042 (run 2, notes). The agent's own
  measurements show near-identical setups differ by up to 0.00025, so the gap is within noise.
- The notes changed which experiments ran and which models entered the final ensemble. The ratio
  features became the best single model in run 2.
- The one consistent gain in both runs was out-of-fold target encoding of exact values.
- Public leaderboard: 0.83896 (about rank 67 of 1,095 on the 8 Dec snapshot). That submission
  blends community out-of-fold predictions with a small share of our ensemble. The public board is
  noise-level for blends, so the CV numbers in the report are the finding, not the rank.

## Repository layout

- `run.py`: fits one model over the 5 folds of S6E12 and writes out-of-fold and test
  probabilities to `scratch/oof/` and `scratch/test/`. Supports `--dry-run` for a token estimate.
- `stack.py`: builds rank-blend candidate submissions from the public out-of-fold banks in
  `scratch/oof_banks/` and our own test predictions. The public banks are not in this repo.
- `docs/A1_REPORT.md`: Track A report, with session IDs and per-experiment changes.
- `docs/B2_REPORT.md`: Track B report.
- `docs/reports/`: the two Autofit session reports as HTML.
- `docs/KAGGLE_POST_DRAFT.md`: the text of the Kaggle discussion post.
- `IDEAS.md`, `docs/PLAN.md`, `docs/PROGRESS.md`: planning and session logs, kept as they were.

## How to run

Requirements are pinned in `requirements.txt` (Python with pandas, scikit-learn, lightgbm and
tabpfn-client). Competition data comes through the Kaggle CLI, which needs your own Kaggle
credentials:

```
pip install -r requirements.txt
python run.py --model lgbm
python run.py --model tabpfn4 --folds 0 --dry-run   # estimate for one fold, makes no API call
```

`run.py --model tabpfn4` calls the TabPFN API and needs your own token. The Autofit runs themselves
are described in the two reports; they are not reproduced by these scripts.

## Track B status

The Track B work is in the Autofit fork, not in this repo. [docs/B2_REPORT.md](docs/B2_REPORT.md)
describes it: the model backend port and the orchestration run by a non-Claude agent.
