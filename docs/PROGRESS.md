# Progress

## 2026-12-03 10:45
- Created the repo (private), IDEAS.md with five ideas, docs/PLAN.md. Mario: DOOR_03 confirmed,
  try the ideas one after another, Kaggle credentials in ~/Repository/kaggle/.env.
- Autofit is not public (no repo, no plugin, no PyPI package; `autofit` on PyPI is PyAutoFit).
- Next: env `door03`, download Playground S6E12, baseline.
- Open questions: where Autofit will be published; OK to send S6E12 data to the TabPFN API.

## 2026-12-03 11:00
- Env `door03` (requirements.txt pinned), kaggle_env.sh loads only KAGGLE_USERNAME/KAGGLE_KEY.
- S6E12: 487 teams, deadline 31 Dec; train.csv 101 MB, test.csv 42 MB. Kaggle also ran an
  attrition episode in 2023 (S3E3, built from IBM HR Attrition, 1,470 rows).
- Broken/blocked: download returns 403 until Mario accepts the competition rules on the website.
- Next: download, read the metric from the Evaluation tab, quick data look, baseline.
- Open questions: OK to send S6E12 to the TabPFN API.

## 2026-12-03 12:15
- S6E12: 699,689 train / 299,867 test rows, 27 features, 17.8% attrition, metric ROC AUC. Source data:
  "Employee Attrition & HR Analytics 2026" (CC0, 5,000 rows, itself simulated with NumPy; gen.py not
  published).
- Fixed 5-fold CV (run.py). LightGBM 0.83536; LightGBM + original rows 0.83538 (no gain).
  TabPFN-4 fold 0: 0.83643 vs LightGBM fold 0 0.83535 (+0.0011); best rank blend 0.83650; predictions
  correlate 0.993. One fold costs ~2M API tokens.
- First submission (TabPFN-4, fold-0 model): public LB 0.83744, rank ~260/495 (median 0.83752).
  LB is ~0.001 above our CV. Top 50 are at 0.8388, mostly stacks of public OOF banks; the best
  single-model notebook reports LB 0.83788 with per-value target means and 3 feature pairs.
- Next: per-value target-mean features and feature pairs (LightGBM, free), then TabPFN-4 on them.
- Open questions: how much API quota to spend (full CV = ~10M tokens, two days of the 5M quota).

## 2026-12-03 12:35
- Per-value target means (inner 5-fold, smoothing 20) as extra features: LightGBM 0.83536 -> 0.83558.
- Next: decide with Mario whether A1 continues (TabPFN-4 with these features, full-data fit) or B1
  starts. Each TabPFN-4 fold costs ~2M tokens.
