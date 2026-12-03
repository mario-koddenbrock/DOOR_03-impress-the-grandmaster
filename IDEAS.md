# Ideas (draft, 2026-12-03)

Judging question: did Autofit do real work, and did we do something the Grandmaster hasn't seen
before? Up to three entries per person are allowed, so one safe track A entry and one creative
track B entry can coexist.

## Track A: Kaggle

### A1. Playground S6E12, "Predicting Employee Attrition" (recommended first)
Binary classification, runs 1 to 31 Dec, so the public leaderboard is live at our deadline.
- Run 1: Autofit with no notes, a fixed budget of experiments. This is the baseline session.
- Run 2: the same budget with steering notes: Playground data is synthetic, generated from an
  original dataset (here most likely IBM HR Attrition), and adding the original rows is a known
  gain; ratio features (years at company / total working years, income / job level); the metric
  and the class balance.
- Report: CV and leaderboard for both runs, Autofit's baseline-to-ensemble gain, and which notes
  changed which experiments. That before/after is the "steering that mattered" item.
- Risk: Playground leaderboards are crowded with tuned GBDT stacks; a top-10% place is
  realistic, a medal is not.

### A2. A live featured tabular competition
More prestige and a stronger story, but larger data, longer runs and a deadline beyond ours.
Only if A1 turns up nothing to say.

## Track B: in the wild

### B1. Wind-turbine fault alerts (fits our research)
Autofit builds a normal-behaviour model for a wind turbine (expected gearbox or bearing
temperature from operating conditions). A scheduled job scores each new day, and an alert fires
when the measured temperature stays above the prediction. CARE to Compare (Gück et al. 2024,
already onboarded in IndusTTA) has labelled faults, so we can check whether the alerts come
before the faults, and score them with the benchmark's own CARE score.
- Triggered without Claude Code: the Autofit CLI or Python package from cron, or a GitHub Action.
- Covers three standout items: the model doing a job after training, an alert raised, and a use
  case where Autofit fits a real sub-problem.
- Open: CARE needs approval for the TabPFN API; Autofit sessions are per table, so one session
  per turbine or one pooled model has to be decided.

### B2. Port Autofit to a self-hosted model
Run Autofit's agent on the HTW KI-Werkstatt vLLM (Qwen) through an Anthropic-compatible
endpoint (LiteLLM), then run the same session on Claude and on Qwen and compare the experiments,
scores and cost. This is a listed standout item; the risk is that a smaller model loses the
thread in a long tool-calling loop. The answer is interesting either way, and any problem we hit
is material for an issue or PR.

### B3. Session visualiser
A page that replays an Autofit session: experiments, scores, what each one changed. Least
original; Prior Labs may well ship something like it.

## Proposal
A1 first (fast, measurable, the clock is running), then B1 as the second entry, with B2 as a
stretch goal if Autofit's agent config makes the endpoint easy to swap.

## Blockers
- Autofit is not public yet (as of 2026-12-03 only announced in the TabPFN-4 post); we need the
  install source from the challenge page. Do not `pip install autofit`: that is PyAutoFit, an
  unrelated package.
- Kaggle account and API token on this machine (track A).
- Approval to send each dataset to the TabPFN API (S6E12, and CARE for B1).
