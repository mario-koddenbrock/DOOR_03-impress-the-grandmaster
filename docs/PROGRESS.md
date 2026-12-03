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
