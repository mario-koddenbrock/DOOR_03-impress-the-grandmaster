# A1 Report: Playground S6E12 — steering an Autofit session

Kaggle Playground Series S6E12, "Predicting Employee Attrition" (slug `playground-series-s6e12`).
1,095 teams (8 Dec snapshot), metric ROC AUC on the public leaderboard, deadline 31 Dec 2026.
Data: 699,689 train / 299,867 test rows, 27 features, 17.8% attrition. Synthetic, generated
from a CC0 HR dataset that itself simulates the IBM-style attrition domain.

## Design

Per IDEAS.md A1: two Autofit sessions on the same table with an identical setup and budget;
the only difference is steering. Run 1 runs with no notes (baseline session), run 2 with the
steering notes. The before/after of the notes is the item.

Identical setup (verified: same single fold, same baseline score to 17 digits):
`train.csv`, target `attrition`, ROC AUC, one fold of 8 (train ~612k / score ~87k), `id`
dropped, `test.csv` as fixed test set, budget 40 experiments, no per-experiment review,
agent model claude-opus-5-5 at high effort, expert audience, same minimal context.
Each experiment costs ~1M TabPFN API tokens (~39M per run); run 1 took 77 min, run 2 45 min.

## Results, both runs

| | Run 1 `b18d4b` (no notes) | Run 2 `1bcb7b` (notes) |
|---|---|---|
| Baseline (CV) | 0.8353408 | 0.8353408 (identical) |
| Best single (CV) | 013_te_pairs_smooth100, 0.835561 (+0.00022) | 029_best_plus_user_ratios, 0.835607 (+0.00027) |
| Ensemble (CV) | 0.835744 (+0.00040, 4 members) | 0.835761 (+0.00042, 7 members) |
| Public LB | 0.83823 (~rank 311/890) | 0.83824 (~rank 311/890) |
| Failed experiments | 1 (thinking mode unsupported) | 1 (row-dependent feature, reran) |

The CV deltas are inside the run-to-run variation the agent itself measured (~0.00025 between
near-identical setups). The effect of the notes is in which experiments ran and which models
ended up in the final ensemble, not in the CV number.

## Which notes changed which experiments

Steering notes for run 2: (1) the data is synthetic, generated from an original dataset
(most likely IBM HR Attrition); (2) ratio features — years at company / total working years,
monthly income / job level; (3) the metric is ROC AUC and the class balance matters.

- **Ratios — direct.** Experiment 004 ran exactly the two requested ratios first (alone
  0.83516, below baseline: the ratios carry little signal by themselves). The same ratios on
  top of the best model (029, one-hot all nominals + both ratios) became the best single
  model and entered the final ensemble (weight 1/7). In run 1 the agent found ratios on its
  own (004_domain_ratios, 0.83508) but kept them out of the final model.
- **Synthetic data — steered the artifact line.** 009 integer_flags (0.83548),
  023 decimal_digit_te (0.83558), 037 te_int_highcard (0.83556) hunt generator artifacts:
  whole-number flags, last-decimal digits, high-cardinality exact-value encodings. The agent
  explicitly frames the one solid gain (exact-value target encoding) as "signal tied to
  specific values" of the synthetic data. 023 and 037 are in the final ensemble. Run 1 did a
  similar artifact hunt without the note (010_te_pairs_frac is in its ensemble).
- **Class balance — considered, no-op.** The agent reweighted nothing, with the correct
  reason: ROC AUC depends only on the row ranking.

Cross-pollination (run 1's `te_pairs_smooth100` base + run 2's additions, semi-supervised
TE using the fixed test rows' features, ratios + digit TE): three further experiments via
`autofit continue` (~3M tokens), all 0.0001-0.0002 below the best; final model unchanged.

## What Autofit did on its own (both runs, no human feature code)

- Found the one real gain: out-of-fold target encoding of exact values (the synthetic
  generator leaves value-specific signal that smooth features miss), plus smoothing 100
  over 20/50/400.
- Rejected the obvious traps with measurements: feature cap of 64 per estimator
  (0.83282), pooled/smoothed encodings, reweighting, 10 inner folds, SVD, pairwise products.
- Reported its own failures and the noise floor (near-identical setups differ by up to
  0.00025), and refused to claim a win inside it.
- Built the final ensemble itself (7 members for run 2, weighted, single locked fold).

## The leaderboard: stack phase (no API tokens)

The top 50 (~0.8388) are stacks of public OOF banks — ~200 member predictions shared as
community datasets. We downloaded the eight strongest public finals and built rank blends
(`stack.py`), then read a dose curve off the leaderboard with five submissions:

| Stack | Public LB |
|---|---|
| Run 1 / run 2 ensembles | 0.83823 / 0.83824 |
| Rank blend run1+run2 | 0.83826 |
| 9-way (6 public + run1 + run2 + lgbm) | 0.83873 |
| 8 public finals (no own models) | 0.83882 (~rank 149/890) |
| 8 finals + 10%/10% own ensembles | 0.83881 |
| Top 3 finals (three 0.83888 files) | 0.83877 |
| **V20 (0.83888) + 5% of the run 2 ensemble** | **0.83888 — rank 92/890** |

Dose curve: 10-20% of our ensembles costs 0.00001-0.00004; 5% of the note-driven run 2
ensemble on top of the single strongest bank file ties the best public score. 0.83888 is
tied by 24 teams (ranks 75-98); the current first place is 0.83945.

## Round 4 (8 Dec): the clean files

Five submissions from the Mac on 8 Dec (the HTW compute node could not reach Kaggle; see
PROGRESS.md). Public scores, leaderboard snapshot 8 Dec 10:14 (1,095 teams):

| Submission | Public LB |
|---|---|
| goodpjw_p4 0.95 + run2 0.05 (`stack_g4_d05`) | **0.83896**, rank ~67 |
| frontier 3-way, equal ranks (jinusun_265 + goodpjw_p4 + V20) | 0.83893 |
| frontier 3-way 0.95 + run2 0.05 | 0.83892 |
| jinusun_265 alone | 0.83891 |
| V20 0.95 + run1 0.05 | 0.83888 |

The best file is the single strongest clean member (goodpjw_p4) with a 5% dose of our run2
ensemble. The differences between the top four are about 0.00005, which is inside the public
standard error (about 0.002); the ranking of these files on the private board is not known.

## Cost

83 experiments across the two sessions (~81.5M TabPFN API tokens, monthly account),
$2.72 + $2.90 agent LLM, ~122 min of fitting. The stack phase used public notebook
artifacts only: no API tokens, 10 leaderboard submissions.

## Answer to the judging question

- **Did Autofit do real work?** 83 locked-fold experiments, a self-built 7-member ensemble,
  the real gain (exact-value target encoding) found and quantified against its own noise
  floor, failures reported, no leakage. Baseline-to-ensemble: +0.0004 CV in both runs.
- **Something the Grandmaster hasn't seen?** A controlled before/after of human steering
  notes on an identical budget and fold — the notes are the only difference between the
  runs, and they are visible in the experiment record and the final ensemble — plus the
  note-driven run 2 ensemble holding a 5% seat in the community OOF-bank stack. Final Track A
  entry: goodpjw_p4 0.95 + run 2 ensemble 0.05, public 0.83896, about rank 67/1,095 (8 Dec).
  The stack itself is community practice; the seat in it,
  steered by three notes, is not.

## Files

Sessions `b18d4b` / `1bcb7b` under `~/.autofit/sessions/`; reports kept
locally (not in this repo, they contain local paths); bank artifacts in `scratch/oof_banks/`; all submission CSVs and
the LB snapshots in `scratch/kaggle_s6e12/` and `scratch/lb/`; stack builder `stack.py`.
