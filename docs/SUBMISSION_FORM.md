Submission form, Door 3. Up to three entries; we plan two.

Blockers before submitting:
- The Track A link needs the Kaggle discussion post, which is not posted yet.


ENTRY 1: TRACK A

Link to your write-up:
[Kaggle discussion post URL, after posting docs/KAGGLE_POST_DRAFT.md]

Kaggle username:
mariokoddenbrock

Short description:
Track A, Playground S6E12 (employee attrition). Autofit ran twice on the same table, fold and budget.
Run 2 got three steering notes (synthetic data, ratio features, ROC AUC). The notes changed which
experiments ran and which entered the ensemble; the CV gain (+0.00042 vs +0.00040) is inside noise.
Public LB 0.83896 (about rank 67 of 1,095), from blending community bank predictions, so the Autofit CV result
is the finding, not the rank.

Video URL:
(none)


ENTRY 2: TRACK B

Link to your write-up:
https://github.com/mario-koddenbrock/DOOR_03-impress-the-grandmaster/blob/main/docs/B2_REPORT.md
(public repo; the fork https://github.com/mario-koddenbrock/autofit has the code, branch qwen-inner-agent)

Kaggle username:
(leave empty)

Short description:
Track B. Autofit's TabPFN backend ported to open weights, runnable locally or on a GPU server
(SLURM on HTW, Kubernetes), verified on full OpenML Adult sessions. The steering layer of the S6E12
run was driven by a non-Claude agent (OpenCode on a self-hosted Qwen3 27B via HTW vLLM). The inner
modelling agent also runs on a self-hosted model (qwen3.8-27b): two full OpenML Adult sessions
(73c126, 9357e8) ran on it, one with the remote TabPFN backend.

Video URL:
(optional, not made yet)
