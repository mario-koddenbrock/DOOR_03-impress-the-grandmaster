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

# Plan: Autofit with local and cluster-hosted TabPFN (B2, agreed 2026-12-03)

Mario: fork PriorLabs/autofit, add local models and a SLURM/Kubernetes setup, test with TabPFN-3.5
on the HTW cluster, open a PR once it really works; autonomously.

1. Fork `mario-koddenbrock/autofit`, branch `local-backends`. Upstream rules (CONTRIBUTING.md):
   ruff check + format, `uv run pytest -n 4 tests`, leave `uv.lock` alone unless a dependency is
   added, open an issue before a larger PR.
2. Backend choice by environment, default unchanged (`api`):
   - `AUTOFIT_BACKEND=local`: open-weight TabPFN (`tabpfn` package, `AUTOFIT_LOCAL_MODEL`,
     default `v3.5`) on this machine's GPU/MPS/CPU;
   - `AUTOFIT_BACKEND=remote`: the same model behind `autofit-serve` on a GPU node
     (`AUTOFIT_REMOTE_URL`, shared secret `AUTOFIT_REMOTE_TOKEN`); stateless fit+predict per
     call, numeric arrays as `.npz` without pickle.
   Same `get_model()` names and mixins (categorical names, row weights); server CV, token and
   usage checks only for `api`.
3. Deploy examples: SLURM sbatch and a Kubernetes Job + Service for `autofit-serve`; docs.
4. Tests with fakes (no torch in CI); local MPS smoke run; HTW A100 run with v3.5 through an
   SSH tunnel on a public table.
5. Issue + PR upstream.
