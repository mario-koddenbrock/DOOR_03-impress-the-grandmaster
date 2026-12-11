# The Challenge (verbatim, from the Prior elves, 2026-12-03)

There is a Grand Master among the Prior elves: a legendary competitor who has won more Kaggle
medals than the workshop has snow globes. Over the autumn he built a machine. It sits in the
corner of the workshop and, while everyone sleeps, runs experiment after experiment on whatever
table you leave on its desk: new features, different settings, an ensemble by morning. He calls
it Autofit. Your challenge is to take this machine, and impress him as much as you can. For
example, point it at a Kaggle leaderboard, and see if he would upvote you!

## The challenge

Impress our Kaggle Grandmaster (Philipp Singer). There are two ways in; pick one, or do both.
Autofit is the recommended tool for both, but not a requirement: your own TabPFN pipeline
counts too.

Autofit is a Claude Code plugin that runs the whole tabular modelling loop on top of TabPFN:
validation setup, a baseline, experiments, an ensemble, a final model you can predict with. The
same engine is also available as a command line tool, an MCP server and a Python package.

### Track A — On Kaggle

Pick a live Kaggle competition or the current Playground Series episode, run Autofit on it, and
share what happened: your leaderboard result and, if you used Autofit, the session output and a
report of what it found, what worked and what didn't. Kaggle notebook, Kaggle discussion post,
repo or doc, whatever suits you. Autofit does the modelling; you bring the understanding of the
data and the steering.

### Track B — In the wild

Build something on top of Autofit that puts it to work in a real workflow. Some ideas:

- A scheduled retrain: Autofit re-runs on fresh data every night and reports what changed
- A Slack or Discord bot that takes a CSV and comes back with a model and a summary
- A dashboard or notebook that visualizes an Autofit session: experiments, scores, what each
  one changed
- Autofit inside another agent or tool: an MCP client, a data pipeline, a BI tool, a spreadsheet
- A "model registry" flow: run, compare sessions, pick a winner, export, serve predictions
  behind an API
- Port it: Autofit's agent runs on Claude today. Make it run on another LLM provider or a
  self-hosted model (OpenAI, Gemini, Bedrock, Ollama, vLLM) and show it still completes a
  session
- Any language, any framework. The Grand Master judges both tracks with the same question: did
  Autofit do real work, and did you do something with it he hasn't seen before?

## What you need

Autofit's agent runs as a separate Claude Code process on your own Claude login or an Anthropic
API key, plus a TabPFN API token. Agent usage is billed to you (a typical session of 4–7
experiments costs well under a dollar). Autofit runs on your machine, not inside a Kaggle
notebook: run it locally, then share the session report in whatever format you submit. If you
can't use Claude, the "port it" direction in Track B is for you.

## What to submit

The simplest version that counts:

- Track A: your Kaggle username, the competition (live or Playground Series) and your
  leaderboard result
- Track A: your write-up (Kaggle notebook, discussion post, repo or doc) with Autofit's session
  report if you used it, plus a short section on what you told Autofit about the data and what
  changed because of it
- Track B: Autofit run on a dataset of your choice, with one integration around it that someone
  could trigger without opening Claude Code
- Track B: a repo with Autofit's session report and a README explaining what it does, how to
  run it, and which Autofit interface you used (plugin, CLI, MCP or Python)

## Standout submissions

- A competitive leaderboard position, or a clear gain over a strong public baseline, with
  Autofit's own baseline-to-ensemble gain shown honestly
- Steering that mattered: domain notes or queued ideas that visibly changed what Autofit built,
  with the before and after
- Autofit used where it genuinely fits: a hard sub-problem, feature generation for a bigger
  stack, a fast first model that others build on
- A notebook other Kagglers can fork and run, or a tool a team would actually adopt
- Shows the model doing a job after training: predictions served, a decision made, an alert
  raised
- A working port to another LLM provider, with a session that runs end to end and a note on
  what had to change
- Found a weakness in Autofit along the way and opened a PR or a detailed issue with a repro
- Honest notes on what didn't work

## What the judges will look for

- Would the Grand Master upvote it
- If you used Autofit: is Autofit doing real work, not just bolted on
- A creative use case: a competition, sub-problem or workflow where Autofit does something the
  usual approaches don't
- An explainer video (ideally): a few minutes walking through the notebook or the tool goes a
  long way
- Readability and reproducibility, and results relative to effort

## Our entry plan (2026-12-07, decided with Mario)

Two submissions:

1. **Track A** — S6E12, `mariokoddenbrock`, LB 0.83896 rank ~67/1,095 (final, round 4 of 8 Dec).
   Write-up = `A1_REPORT.md` + Kaggle discussion post (draft `KAGGLE_POST_DRAFT.md`). Autofit sessions
   `b18d4b` (no notes) and `1bcb7b` (steering notes); reports in `scratch/autofit_reports/`.
2. **Track B** — "Autofit outside Claude Code": (a) the model backend ported to local open-
   weights and a remote GPU server on the university cluster (SLURM/K8s; fork branch
   `local-backends`, PR #7 draft, issue #6; full remote session on OpenML Adult), and (b) the
   orchestration/steering layer run by a non-Claude agent: this session runs in OpenCode on a
   self-hosted Qwen3 27B via HTW vLLM and drove the whole Track A run end to end. Write-up =
   `B2_REPORT.md` + the fork README.

Remaining work for the submissions is tracked in `PROGRESS.md`.
