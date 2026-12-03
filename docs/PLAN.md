# Plan (2026-12-03)

Try the ideas in IDEAS.md one after another; stop an idea as soon as it has a result worth
submitting or a clear reason to drop it.

1. A1, Playground S6E12 (employee attrition)
   1. Env `door03`, Kaggle data into data/ (gitignored), metric and target from the competition.
   2. Quick look at the data; check whether the original dataset it was generated from is public.
   3. Baseline: TabPFN (API) and a GBDT on a fixed 5-fold CV; one Kaggle submission.
   4. Steering: add the original data, domain features; same CV, before/after table.
   5. Autofit replaces our own loop as soon as it is public (not public on 2026-12-03).
2. B1, wind-turbine fault alerts on CARE (needs approval for the TabPFN API).
3. B2, Autofit on the HTW vLLM (needs Autofit).

Rules: no data, predictions or submissions in git; Kaggle credentials only from
~/Repository/kaggle/.env, never printed; each new dataset needs Mario's OK before the API.
