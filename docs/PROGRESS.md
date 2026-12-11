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

## 2026-12-03 13:30
- A1: TabPFN-4 + per-value target means, fit on all 700k rows (2.0M tokens): public LB 0.83804, rank
  ~184/495 (before 0.83744). Above the best single-model public notebook (0.83788); the top 50
  (0.8388) are stacks of public OOF banks.
- B1 (care.py, CARE approved for the API by Mario): normal-behaviour models per component
  temperature, alert when the 6-hour mean residual exceeds calibration mean + 5 sd (calibration =
  last 10% of the training year; fixed before looking at the prediction period).
  - Farm A is unsuitable: in 11 of 12 anomaly events the turbine is down (status 4) for the whole
    event window. LightGBM: 0/12 detected, false alarms on 4/10 normal events.
  - Farm B (6 anomaly, 9 normal events; windows 91-99% normal operation), LightGBM: alarms in the
    window for 6/6 anomaly events, but false alarms on 5/9 normal events. The transformer-cell model
    separates 2 of 3 transformer faults clearly (max z 8.6 and 11.3 vs at most 5.4 on normal
    events); the rotor-bearing faults are weak (z 3.2 vs up to 2.8); the generator-bearing model is
    poor (calibration RMSE 9.9 K) and causes most false alarms.
- Next: TabPFN-4 as the normal-behaviour model on farm B (token estimate above), then a daily
  alert job around it.

## 2026-12-03 16:30
- What I did
  - Autofit is public (github.com/PriorLabs/autofit, Apache-2.0, a Claude Code plugin); installed
    from the `priorlabs` marketplace, signed in, `/af doctor` all ok. The TabPFN account has a
    monthly budget (6.96B tokens left, resets 1 Jan), not a 5M daily one.
  - A1 run 1 (no notes) started: Autofit session `b18d4b` on `data/s6e12/train.csv`, target
    `attrition`, ROC AUC, one fold of 8 (train ~612k, score ~87k), `id` dropped, `test.csv` as
    fixed test set, budget 40, no review, minimal context (what a row is, the metric). About 1M
    TabPFN tokens per experiment.
- What is now broken / WIP
  - Session b18d4b running.
- Next concrete step
  - Run 2: same setup and budget, with our notes (original dataset, ratio features), then
    compare which notes changed which experiments; submit the better final model.
- Open questions for me
  - None.

## 2026-12-03 23:50
- What I did
  - B2: forked Autofit (`mario-koddenbrock/autofit`, branch `local-backends`). `AUTOFIT_BACKEND`
    = `api` (default) | `local` (open-weights TabPFN via the `tabpfn` package, v3.5) | `remote`
    (`autofit-serve` on a GPU, `.npz` float arrays, bearer token). SLURM and Kubernetes examples
    in `deploy/`. 1191 tests pass (10 new), plugin tests pass.
  - HTW test: `autofit-serve` as SLURM job 239065 on an A100, SSH tunnel from the Mac. Full
    session 338825 on OpenML Adult (48,842 rows, 8 folds, budget 8): baseline TabPFN-3.5 ROC AUC
    0.9342, best 007 no_sign_flip 0.9343, ensemble 0.9343; final model and `autofit predict` on new
    rows through the server. ~7.5 s per fold, 70-85 s per experiment. Job cancelled afterwards.
  - Upstream: issue PriorLabs/autofit#6, PR PriorLabs/autofit#7.
  - A1 run 1 (b18d4b) still running: 26/40, best te_pairs_smooth100 0.83556.
- What is now broken / WIP
  - Nothing; the shared secret is in `scratch/autofit_serve_token` (and `~/.autofit-serve-token`
    on HTW), both mode 600.
- Next concrete step
  - Answer maintainer review on #7; finish A1 run 1, then run 2 with notes.
- Open questions for me
  - None.

## 2026-12-04 08:10
- A1 run 1 (Autofit b18d4b, S6E12, single fold, budget 40) finished: baseline 0.83534, best 013 te_pairs_smooth100 0.83556 (+0.0002), ensemble 0.83574 (+0.0004). Report and live page in scratch/autofit_reports/.
- B2: fork extended with `autofit-cluster` (SLURM and Kubernetes launcher), `autofit-serve --port 0`, a Dockerfile; pushed to PR #7. Tested on DATEXIS (H200): session aba2ba on Adult (5 experiments, baseline 0.93422, ensemble 0.93428) and `autofit predict`. Found and fixed a server memory leak (per-request threads, +0.85 GiB per request); fix verified on the cluster (30 requests, 2.8 GiB).
- Broken / WIP: SLURM path of the launcher not run on a real cluster (HTW on hold).
- Next: run 2 on S6E12 with notes; Kaggle submission only after Mario's OK.
- Open questions: HTW SLURM test of the launcher allowed? Submit run 1 ensemble to Kaggle?

## 2026-12-04 10:10
- Submitted the A1 run 1 ensemble (b18d4b) to Kaggle S6E12: public 0.83823 (earlier best from the kaggle session: 0.83804). File: scratch/kaggle_s6e12/submission_run1_ensemble.csv.
- B2: PR #7 marked draft. All Bugbot findings fixed and answered (13 in two rounds). `autofit-cluster` tested on HTW SLURM (A100) and BHT Kubernetes (A100, H200); `connect` added; `--stop-after` verified on the cluster.
- Next: run 2 on S6E12 with notes; wait for maintainer reply on issue #6 / PR #7.
- Open questions: none new.

## 2026-12-04 17:43
- What I did
  - A1 run 2 (Autofit 1bcb7b) with steering notes, identical setup to run 1 b18d4b (same
    context, single fold of 8, budget 40, no review, claude-opus-5-5/high/expert). Baseline
    0.83534, identical to run 1. Best single: 029_best_plus_user_ratios 0.83561 (+0.00027);
    ensemble 0.83576 (+0.00042), 7 members incl. 029. Run 1: best 013_te_pairs_smooth100
    0.83556, ensemble 0.83574. The +0.00005/+0.00002 differences are within run-to-run noise
    (~0.00025 between near-identical setups).
  - Which notes changed which experiments:
    - Ratios note: direct. 004 ran the two requested ratios first (alone 0.83516, below
      baseline); 029 = onehot_all_nominals + both ratios = best single model and in the final
      ensemble (weight 1/7). Run 1 found ratios on its own (004_domain_ratios 0.83508) but
      kept them out of the final model.
    - Synthetic/original-dataset note: steered the exact-value artifact line (009
      integer_flags, 023 decimal_digit_te, 037 te_int_highcard); the agent explicitly frames
      the gain as "signal tied to specific values" of the synthetic data. 023 and 037 are in
      the final ensemble. Run 1 did a similar artifact hunt without the note (010_te_pairs_frac
      is in its ensemble).
    - Class-balance note: considered, no change. The agent reweighted nothing: ROC AUC is
      rank-based.
  - `autofit predict` on test.csv -> scratch/kaggle_s6e12/submission_run2_ensemble.csv (Kaggle
    format, same serialization as run 1's file, 299,867 rows, corr 0.9996 with run 1's
    probabilities). Run 1's raw predictions backed up to scratch/kaggle_s6e12/test.predictions_run1.csv.
    Reports in scratch/autofit_reports/. Run 2 took 45 min vs 77 for run 1.
- What is now broken or WIP
  - Nothing. Run 2's submission is written but not submitted.
- Next concrete step
  - Submit the run 2 ensemble (or the better of the two) and compare public LB with run 1's
    0.83823.
- Open questions for me
  - Submit scratch/kaggle_s6e12/submission_run2_ensemble.csv?

## 2026-12-04 18:46
- What I did
  - Submitted run 2 ensemble: public LB 0.83824 (run 1: 0.83823). Then, on Mario's go-ahead,
    pushed further in three tracks (all five of today's submissions used).
  - Free blends: rank blend run1+run2 ensembles 0.83826; + lgbm+TE 0.83819 (the GBDT dilutes).
  - Token experiments (autofit continue on 1bcb7b, round 2, 3 experiments ~3M tokens):
    041 run1_te_pairs_cross 0.83545, 042 semisup_rare_pool_te 0.83537, 043 ratios_plus_digit_te
    0.83548 - all below the round-1 best; final model unchanged (best 029, ensemble 0.83576).
  - Public OOF-bank stack: the top 50 (0.8388) are stacks of shared OOF banks. Downloaded six
    public finals via the Kaggle API (kozykappa V20 0.83888, areebbb 0.83888, goodpjw2008
    0.83884, jinusun 0.83884, najiama, asteriospanoras own stack) into scratch/oof_banks/, plus
    the OOF arrays of the asteriospanoras bank. 9-way equal rank stack of the six public finals
    + run1 + run2 ensembles + lgbm+TE: public LB 0.83873, our best so far (+0.00049 over run 2).
  - Reading: our TabPFN ensembles are the most diverse members (Spearman ~0.9977 vs the public
    core) but weaker than the bank, so equal weights leave 0.0001 on the table. Best of our
    submissions today: 0.83873 (stack) vs 0.83826 (our-only blend).
- What is now broken or WIP
  - Nothing. Submission quota exhausted until tomorrow (5/day).
- Next concrete step
  - With tomorrow's fresh quota: weighted stacks - pure 6-way public core, then public core +
    a small dose of the run1/run2 ensembles (e.g. 0.7/0.15/0.15 ranks), read off the LB.
- Open questions for me
  - Keep spending tomorrow's quota on weighted-stack tuning, or stop at 0.83873?

## 2026-12-04 19:55
- What I did
  - Prepared tomorrow's weighted-stack sequence and scheduled it (Mario: yes, run it).
  - Two more public core members: kalidenaiarys seed-consensus (LB 0.83888) and monya1
    mega-community full stack (nested 0.83764) -> core of 8 bank finals.
  - stack.py (flat script) builds five candidate files in scratch/kaggle_s6e12/: pure public
    core (core8), core + 0.1/0.1 run1/run2, core + 0.15/0.15, core + 0.2 run2, and a 4-way
    (V20 + areebbb + run1 + run2). All verified (299,867 rows, ids, finite).
  - scratch/push_quota.py: resumable background job, probes num_allowed_now (5/5 used today,
    resets 00:00 UTC) every 2 min, then submits the sequence 8 min apart. Quota exhaustion
    surfaces as 403/400 at the upload/create steps, not as a "remaining" message.
- What is now broken or WIP
  - The job runs until ~01:40 local tomorrow; the Mac must stay awake, otherwise re-run
    `source kaggle_env.sh && python3 scratch/push_quota.py` (it resumes, skips submitted files).
- Next concrete step
  - Read the five LB scores, fit the dose curve, keep the best stack.
- Open questions for me
  - None.

## 2026-12-05 20:59
- What I did
  - The scheduled job died when the Mac slept (Dec 4, 20:46) with nothing submitted; relaunched
    Dec 5 20:24, all five went out 20:24-20:57 (refs 59405469-59406465). Dose curve on the public LB:
    - pure public core (8 bank finals): 0.83882  <- our best
    - core 0.8 + run1 0.1 + run2 0.1: 0.83881
    - core 0.8 + run2 0.2: 0.83881
    - core 0.7 + run1 0.15 + run2 0.15: 0.83878
    - 4-way V20 + areebbb + run1 + run2: 0.83859
  - Reading: the public core alone is the strongest; our TabPFN ensembles (Spearman ~0.9977 vs
    the core) are diverse but weaker, so any dose costs 0.0000-0.00004 - inside LB noise. The
    8-file equal-rank average (0.83882) sits just under the best single public files (0.83888),
    i.e. the bank consensus is slightly below the best tuned bank. A1 ends at 0.83882, up from
    0.83824 after the run 2 ensemble.
- What is now broken or WIP
  - Nothing. Today's quota used; A1 material is complete (run 1 vs run 2, steering effect, LB).
- Next concrete step
  - Write up the A1 report (before/after table for the Grandmaster entry).
- Open questions for me
  - Squeeze the last ~0.00006 (rank blend of the two 0.83888 files / member-level weights from
    the 216-member bank, costs tomorrow's quota), or stop at 0.83882?

## 2026-12-05 21:10
- What I did
  - Squeeze round 2 scheduled (Mario: try it). There are three 0.83888 public finals (kozykappa
    V20, areebbb, kalidenaiarys), so stack.py now builds five more candidates around the
    top-3 core: top3 alone, top3 + 0.02/0.02 ours, top3 + 0.05/0.05 ours, V20 + 0.05 run2, and
    top2 + 0.02/0.02 ours. push_quota.py relaunched under `caffeinate -ims` so the Mac cannot
    idle-sleep the job (last night's death was the Mac sleeping at 20:46); round-1 logs moved to
    scratch/kaggle_s6e12/round1*.log.
- What is now broken or WIP
  - Job runs until ~01:40 local (Dec 6), submits 01:00-01:35. If it still stops: re-run
    `source kaggle_env.sh && caffeinate -ims python3 scratch/push_quota.py` (resumable).
- Next concrete step
  - Read the five scores; the best of them is A1's final LB number.
- Open questions for me
  - None.

## 2026-12-06 09:45
- What I did
  - Squeeze round 2 ran 09:02-09:35 (refs 59430353-59431728; the Dec 5 night run died again at
    22:06 - lid-close beats caffeinate - and nothing went out before the relaunch). Results:
    - V20 + 0.05 run2 ensemble: 0.83888  <- our best, ties the top public files
    - top 3 (V20/areebbb/kalidenaiarys) equal: 0.83877
    - top 3 + 0.02/0.02 ours: 0.83877
    - top 3 + 0.05/0.05 ours: 0.83877
    - V20 + areebbb + 0.02/0.02 ours: 0.83868
  - Reading: V20 is the strongest single bank file (the 3-way consensus and adding areebbb both
    cost), and a 5% dose of the run 2 ensemble on top of it ties the best public score, 0.83888.
    The top-50 zone is ~0.8388, so A1 lands in it. Full LB ladder: run1 0.83823, run2 0.83824,
    own blends 0.83826, 9-way 0.83873, core8 0.83882, V20+5% run2 0.83888.
- What is now broken or WIP
  - Nothing. Quota used (5/5). A1 is finished.
- Next concrete step
  - Write the A1 report for the Grandmaster entry (run 1 vs run 2 before/after, steering effect,
    LB ladder, and the V20+5% run2 stack as the final model).
- Open questions for me
  - None.

## 2026-12-06 19:04
- What I did
  - A1 report written: docs/A1_REPORT.md (both runs, note-to-experiment mapping, Autofit's own
    work, stack phase, cost, answer to the judging question).
  - Leaderboard check (890 teams): we sit at rank 92 with 0.83888 (24 teams tied at that score,
    ranks 75-98; first place 0.83945). Run 1/2 scores would be ~rank 311, core8 ~149.
- What is now broken or WIP
  - Nothing. A1 is done end to end.
- Next concrete step
  - Mario's call: submit the report as the track-A entry, or start B1 (wind-turbine alerts).
- Open questions for me
  - Is the report the final track-A entry, or does it need a second round of cuts?

## 2026-12-06 20:05
- What I did
  - Pushing past 0.83888 (bronze ~ rank 89, needs >= 0.83889), phase 1: member-level bank work,
    free.
  - Downloaded the 65-member starter bank (asteriospanoras/s6e12-starter-assets, 246 MB) into
    scratch/oof_banks/starter_assets/ (OOF + test logits per member, shared SKF5 seed-42 folds).
    Local eval (scratch/eval_bank.py, the bank's own nested-logit recipe): all 65 members
    0.837324 - matches the author's own 0.83732. Top-K (10/20/30/50) and equal rank means do not
    beat it. The 65-member bank alone tops out below V20's 216-member stack, so it is not a
    blend member tonight.
  - The bank ecosystem moved while we were squeezing: the community bank grew from 216 to 265
    members, and three new finals are up:
    - areebbb "Fixed Order, Better Ranks" - LB 0.83897
    - jinusun "Generative TF + 265 Bank" - LB 0.83891
    - goodpjw2008 Part 4 "265 OOF + GenTF Bag" - LB pending
    All three finals downloaded to scratch/oof_banks/ (submission.csv of each notebook).
  - Key finding: areeb_fixed (0.83897) is rank-identical to areeb's old 0.83888 file
    (Spearman 1.000000, identical value distributions, zero ties in both). The +0.00009 was a
    row-order bug fix in their file, not a new model - the frontier is the 265-bank generation.
    jinusun_265 is 0.999987 vs V20 (a near-duplicate with the GenTF-bag tweak); goodpjw_p4 is
    0.999805 vs V20.
  - Built five round-3 candidates in stack.py (all verified, 299,867 rows):
    - stack_frontier4: areeb_fixed + jinusun_265 + goodpjw_p4 + V20, equal ranks (public ceiling)
    - stack_frontier4_d05 / stack_frontier4_d10: same + 5% / 10% run2 ensemble
    - stack_areebf_d05: areeb_fixed 0.95 + run2 0.05
    - stack_j265_d05: jinusun_265 0.95 + run2 0.05
  - push_quota.py PLAN updated to the five files; round-1/2 logs archived as round1*/round2*.
- What is now broken or WIP
  - Round-3 job relaunching under caffeinate -ims; the five files go out ~01:00-01:35 local
    (Dec 7 quota reset). If the Mac sleeps, re-run
    `source kaggle_env.sh && caffeinate -ims python3 scratch/push_quota.py` (resumable).
- Next concrete step
  - Read the five scores; consensus vs single file vs dose curve. If anything clears 0.83889
    we have bronze; then decide on phase 2 (our own TabPFN OOF members in the bank, ~40M tokens).
- Open questions for me
  - None.

## 2026-12-07 08:45
- What I did
  - The Dec 6 overnight job died at 21:45 (third sleep death); nothing submitted, no quota lost.
    Relaunched during the day: all five round-3 files went out 07:56-08:29 (refs 59479754-
    59481315). Scores:
    - jinusun_265 0.95 + run2 0.05: 0.83890  <- our best, up from 0.83888
    - frontier 4-way (incl. areeb_fixed): 0.83884; +5% run2: 0.83884; +10%: 0.83883
    - areeb_fixed 0.95 + run2 0.05: 0.83826
  - LB (948 teams now): we are rank 78 with 0.83890. Top-10% bar (rank 94) is 0.83889, so
    the bronze target (top 10%) is reached. Top of the board: URAD 0.83945, Alexander Biller
    0.83919, MILANFX 0.83907.
  - Key finding: the areeb files (old and "fixed") are empirically ~0.83827-quality as blend
    members (areebf_d05 = 0.83826, and every consensus that included them underperformed the
    clean files). Their 0.83888/0.83897 titles must refer to other output files of those
    notebooks (the fixed-order notebook shipped 12 variants; we had taken submission.csv).
    Lesson: a notebook's submission.csv is not guaranteed to be the scored file.
  - goodpjw_p4 (Part 4, 265 OOF + GenTF bag) scored 0.83897 (rank 14) - verified strong.
  - Reading: on clean files a 5% dose of the run2 ensemble costs ~0.00000-0.00001; the
    winning recipe is single strongest file + 5% run2. The clean 3-way consensus
    (jinusun_265 + goodpjw_p4 + V20) has never been tested - it is the main open candidate.
  - Round 4 built and scheduled in stack.py / push_quota.py (round-3 logs archived):
    g4_d05 (best file + 5% run2), frontier3 clean consensus, frontier3_d05, j265 pure
    (file-identity check vs its 0.83891), v20_r1_05 (run1 vs run2 dose control).
- What is now broken or WIP
  - Quota used (5/5). Round 4 goes out Dec 8 at 01:00 local (overnight) or ~08:00 during the
    day - three overnight deaths, so daytime is the safer default.
- Next concrete step
  - Read the five round-4 scores; if the clean consensus or g4_d05 clears 0.83891 we climb
    the 0.83890 cluster (ranks 75-87). Then decide on phase 2 (TabPFN OOF members, ~40M
    tokens) for the push toward the 0.839x top.
- Open questions for me
  - Round 4: overnight (Mac awake) or daytime? Start phase 2 in parallel?

## 2026-12-07 10:50
- What I did
  - Moved the round-4 submission job from the Mac to the HTW cluster so the laptop can be
    closed (Mario's request; three overnight Mac-sleep deaths). Plain SLURM job, no agent
    needed: the job is deterministic (sleep until 00:03 UTC, then submit the five files 8 min
    apart). Job 239149, Debug_node, 1 CPU, 16 h walltime, started 10:44, confirmed sleeping.
  - Job details: <HPC-scratch>/s6e12_r4/ (kaggle_submit.py + files/), logs in
    239149.out/.err, FAIL/TIMEOUT mail to <redacted-email>. Credentials in
    ~/kaggle_env_s6e12 on HTW (mode 600, same pattern as the autofit-serve token) - delete
    after the job. Cluster kaggle is 1.6.17 on py3.6: no python -m kaggle and no
    competition_get_submission_limits, so the script uses api.competition_submit() directly
    and relies on the 120 s retry loop for any quota error (max 45 tries per file).
  - Stopped the Mac-local push_quota.py scheduler (would have double-submitted at 01:00).
- What is now broken or WIP
  - Nothing. Expected: five submissions 01:03-01:35 local, ALL DONE ~01:36.
- Next concrete step
  - Morning: read 239149.out, pull the five scores, update the ladder; then decide phase 2
    (TabPFN OOF members, ~40M tokens) vs stopping at bronze (rank 78).
- Open questions for me
  - None.

## 2026-12-07 11:10
- What I did
  - Re-anchored on the challenge (full text now in docs/CHALLENGE.md, verbatim) and agreed with
    Mario on two submissions:
    1. Track A: S6E12 + 0.83890 (rank 78/948, top 10%) + A1_REPORT.md + planned Kaggle
       discussion post.
    2. Track B: "Autofit outside Claude Code" - the B2 model-backend port (local open-weights /
       remote GPU server, SLURM+K8s, fork branch local-backends, PR #7 draft, issue #6, full
       remote session on OpenML Adult) plus the fact that this whole session (OpenCode on a
       self-hosted Qwen3 27B via HTW vLLM) drove the Track A run end to end. Write-up =
       B2_REPORT.md + fork README.
  - Honest scope note for B2: the inner Autofit agent still ran on Claude (it is a Claude Code
    plugin); what is ported is (a) the TabPFN model backend and (b) the orchestration/steering
    layer to a non-Claude agent.
  - Handoff audit: the repo now carries everything a fresh session needs - CHALLENGE.md (rules
    + entry plan), A1_REPORT.md, PROGRESS.md (running log, incl. the HTW job 239149 and what to
    do in the morning), stack.py comments (which public files are verified good/weak), IDEAS.md,
    PLAN.md, autofit fork (~/Repository/autofit, branch local-backends, pushed).
- What is now broken or WIP
  - B2_REPORT.md being written; the final Track A number waits on round 4 (01:03-01:35 local).
- Next concrete step
  1. Morning: read <HPC-scratch>/s6e12_r4/239149.out, pull the five scores, update the
      LB ladder and the final number in A1_REPORT.md.
  2. Finish B2_REPORT.md; README pass in the autofit fork; Kaggle discussion post; submit both.
  3. Delete ~/kaggle_env_s6e12 on HTW after the job.
- Open questions for me
  - None.

## 2026-12-07 12:05
- What I did
  - Read all 40 S6E12 forum threads (142 messages; saved scratch/lb/forum_digest.txt).
    Findings that change the plan:
  - LB noise: bootstrapped SE ≈ 0.0021 (chenshiyo); on S6E11 only 1 of the public top 30
    made the private top 30. Our 0.00002 public differences are noise; the medal is decided
    on the private board by honest CV. The forum's consensus thread explicitly warns against
    "blind blenders" and public-board chasing - our stack phase is exactly that, so the
    discussion post must be transparent about it.
  - Diversity is the only stack currency: "73 public OOF files behave like 4" (davutkursun);
    7 own models added ~0.000001 to a 212-file stack; "members that still move the stack are
    the ones built differently, like the generative transformers" (arizalfirdaus123). A lone
    TabPFN-4 added nothing to a 59-model stack (htunkhi), but our 7-member TabPFN ensemble
    has moved the public LB at a 5% dose - that is the Phase 2 case.
  - Phase 2 cost re-estimate: one TabPFN-4 recipe, full 5-fold OOF + test ≈ 3.5-5M tokens
    (htunkhi's token table), not the ~40M I assumed.
  - Three feature leads we have not used: (a) matchaohm's "staircase" - the six 0.1-step
    score columns jump at integer boundaries plus a shared fraction-digit profile (x.9 above,
    x.8 below the line), 44-93% of excess misfit; (b) masayakawamata reproduced the original
    5,000-row dataset exactly and nearly its attrition risk equation (holdout AUC 0.99942),
    and the generator's burnout/work-life equations transfer to the competition data;
    (c) utkarshkviim: performance_rating x salary_hike_pct is the strongest pair (+0.053).
  - Two other Autofit users (itsmarlo 0.83743, pavan 0.83726): context size beats feature
    engineering for TabPFN (+0.0020 for 100k->600k rows vs <=0.00022 for features); swapping
    columns beats adding them. Our full-context ensemble (0.83824) already beats their
    full-context plain models. The frontier files' "GenTF" = generative field-token
    transformers pretrained on unlabeled train+test (qiuqiuh, open bank).
- What is now broken or WIP
  - Nothing. Round 4 still runs tonight as planned.
- Next concrete step
  - Re-scoped Phase 2: one 5-fold-CV TabPFN recipe on the shared seed-42 folds (~5M tokens)
    with staircase + risk-score features, then blend with the best frontier file. Decide with
    Mario after the round-4 scores.
- Open questions for me
  - Proceed with the re-scoped Phase 2 after round 4?

## 2026-12-07 12:40
- What I did
  - Unblocked the Phase 2 run (parallel session): the TabPFN token is cached at
    ~/.autofit/login_token (mode 600, from the Dec 3 Autofit sign-in). Verified against the
    TabPFN server via tabpfn_client.init() without printing it. The parallel session's shell
    needs: `export TABPFN_TOKEN="$(cat ~/.autofit/login_token)"`.
  - Priced the full Phase 2 run with estimate_cost (free, dimensions only): TabPFN-4,
    n_estimators=4 (server default): 0.99M tokens per OOF fold + 1.49M per fold model on the
    full test -> ~12.4M total (~6.2M at n_estimators=2). ~0.2% of the ~6.8B monthly budget.
    (My earlier "~5M" forgot the five full-test predictions.)
  - Reviewed phase2/oof_tabpfn4.py (parallel session's work): shared seed-42 folds with a row
    assert, per-fold checkpoints so an interrupted run does not pay twice, shared categorical
    codes, staircase int/frac features. Fixed one implicit: it fit on "Yes"/"No" strings and
    read predict_proba[:, 1] via alphabetical class order; now explicit (== "Yes").
  - Risk-score equation intentionally not in the recipe: the forum (masayakawamata) describes
    it only loosely, coefficients still unpublished (26/2,511 holdout mismatches).
- What is now broken or WIP
  - Phase 2 smoke test pending the token export; then full run.
- Next concrete step
  - Smoke test, then full 5-fold run in the background; when done, AUC per fold + pooled OOF,
    then a ~5% blend with the best frontier file.
- Open questions for me
  - None.

## 2026-12-07 13:08
- What I did
  - Reviewed docs/B2_REPORT.md against the session records. Corrected one overclaim: the
    combined loop (non-Claude agent plus local or remote model) has not been run end to end.
  - Drafted the Kaggle discussion post in docs/KAGGLE_POST_DRAFT.md (not posted). It states the
    leaderboard result as blending near the noise floor and credits the bank file's author.
  - Left A1_REPORT.md unchanged; its final LB number waits on round 4.
- What is now broken or WIP
  - Round 4 (job 239149) still pending; the draft post has a bracket to fill with its result.
  - B2 README pass in the autofit fork not started.
  - Phase 2 not started (spends about 5M TabPFN tokens; needs Mario's explicit go).
- Next concrete step
  - Read 239149.out on 8 Dec; update A1_REPORT.md and the draft post; run the prose check
    (ai-writing-signs) on the B2 report and the post before anything is posted.
- Open questions for me
  - Go for Phase 2 now, or after round 4?
  - Post the discussion draft on Kaggle, and under what name?

## 2026-12-07 13:12
- What I did
  - Mario approved Phase 2. Wrote phase2/oof_tabpfn4.py: TabPFN-4 (v4_default) on the shared
    SKF5 seed-42 folds, raw columns plus integer and fractional parts of the six score columns
    (staircase lead). Saves each fold to scratch/ as it finishes; rerun skips finished folds.
  - Copied the B2 report and the four Autofit session reports into the autofit fork
    (docs/track-b/, commit 0310e07 on local-backends, pushed). Replaced references to private
    files with report-relative paths and scrubbed local home paths from the HTML.
    https://github.com/mario-koddenbrock/autofit/blob/local-backends/docs/track-b/B2_REPORT.md
- What is now broken or WIP
  - Smoke test (3000 rows) failed: no TabPFN access token in the door03 environment
    ("No TabPFN access token found"). Phase 2 has not run and has spent no tokens.
  - The risk-score equation lead is not in the recipe; the staircase features are the only lead
    implemented so far.
  - phase2/ is not committed.
- Next concrete step
  - Mario caches the token (interactive_login in the door03 env, or TABPFN_TOKEN); then rerun
    the smoke test, then the full run in the background with a log.
- Open questions for me
  - None.

## 2026-12-07 13:53
- What I did
  - Token: read from the cached Autofit login (~/.autofit/login_token, mode 600) into
    TABPFN_TOKEN for the process only; not written anywhere.
  - Smoke test (3000 rows, 5 folds) passed end to end; output in scratch/phase2_smoke/.
  - Started the full Phase 2 run in the background: phase2/oof_tabpfn4.py, TabPFN-4 default
    ensemble size, shared SKF5 seed-42 folds. Log: scratch/oof/phase2_run.log. Fold checkpoints:
    scratch/oof/phase2_parts/.
  - Cost estimate from the API (estimate_cost): about 12.4M tokens total at the default
    n_estimators=4.
- What is now broken or WIP
  - Full run in progress. Blend step on hold until round 4 (HTW job 239149) reports this evening.
- Next concrete step
  - When the log ends with DONE or an error, report per-fold AUC and pooled OOF AUC.
- Open questions for me
  - None.

## 2026-12-07 14:02
- What I did
  - Full Phase 2 run finished, exit 0. Per-fold ROC AUC: 0.836570, 0.836622, 0.835629,
    0.836926, 0.836261. Pooled OOF ROC AUC 0.836397 over 699,689 rows. Test predictions
    (fold-mean) for 299,867 rows.
  - Outputs: scratch/oof/phase2_tabpfn4.parquet (test), scratch/oof/phase2_tabpfn4.oof.parquet
    (OOF). Log: scratch/oof/phase2_run.log.
- What is now broken or WIP
  - Not blended. The blend waits for round 4 (HTW job 239149).
  - Not yet compared with the existing scratch/oof/lgbm*.parquet on the same folds.
- Next concrete step
  - Read round 4 scores; then test phase2 as a member in stack.py against jinusun_265.
- Open questions for me
  - None.

## 2026-12-07 14:46
- What I did
  - Wrote phase2/compare_oof.py and ran it on the shared SKF5 seed-42 folds. Phase 2 pooled OOF
    AUC 0.836397 sits with the public bank members (0.83637 to 0.83675) and above our own LightGBM
    (0.83536 to 0.83558).
  - Phase 2 correlates 0.992 to 0.996 (Spearman) with the public members, and a 50/50 rank blend
    with any of them gains +0.00031 to +0.00038 AUC per fold over the pair's mean.
  - Control: two public members blended 50/50 gain +0.00019 to +0.00036. Phase 2 blends are at the
    top of that range, not clearly above it.
  - Reading: Phase 2 is a comparable, well-scored member. It adds no more diversity than another
    public member would. Not evidence for a stack gain on its own.
- What is now broken or WIP
  - 50/50 rank blends only; the stack.py weighting is not tested. Round 4 still pending.
- Next concrete step
  - Test Phase 2 in stack.py weights after round 4 is read; decide whether it earns a submission.
- Open questions for me
  - Include Phase 2 in a submission at all, given the control result?

## 2026-12-08 10:21
- What I did
  - Read HTW job 239149 (via ssh cluster). State TIMEOUT at 16:00:22 (walltime), nothing submitted.
    Every upload attempt failed with "Connection timed out" against Kaggle from the compute node
    (<compute-node>), first attempt 01:11 local, then every ~11 min to the limit.
  - Kaggle submissions list (read-only): no entries from 8 Dec; newest is 7 Dec 07:29.
  - HTW login node reaches kaggle.com (HTTP 200). So the submit step must run there, not on the
    compute node.
  - Files for round 4 are still in <HPC-scratch>/s6e12_r4/files/ (five CSVs).
- What is now broken or WIP
  - Round 4 not submitted. Today's Kaggle quota (5) is unused.
  - Credential file ~/kaggle_env_s6e12 on HTW still present (plan: delete after job).
- Next concrete step
  - With approval: resubmit the five files from the login node, then delete the credential file.
- Open questions for me
  - Resubmit the five round 4 files now from the login node?

## 2026-12-08 11:14
- What I did
  - Round 4 done from the Mac: five submissions, 10:38 to 11:11, all COMPLETE (log:
    scratch/kaggle_s6e12/submit_round4.log). Public scores: goodpjw_p4 0.95 + run2 0.05 0.83896 (best),
    frontier 3-way 0.83893, frontier 3-way 0.95 + run2 0.83892, jinusun_265 alone 0.83891,
    V20 0.95 + run1 0.83888.
  - Best = about rank 67 of 1,095 (snapshot 8 Dec 10:14). Previous best 0.83890 is now rank ~103.
  - Deleted ~/kaggle_env_s6e12 on HTW (confirmed absent).
  - Updated docs/A1_REPORT.md (round 4 section), docs/KAGGLE_POST_DRAFT.md (best result and credit),
    docs/SUBMISSION_FORM.md (LB number).
- What is now broken or WIP
  - Phase 2 stack test on OOF (phase2/stack_oof_test.py): 5% dose +0.00002 over its control. Not
    submitted; needs your go. The round-4 public scores cannot tell the difference.
  - Kaggle post not posted; needs your approval of the final text.
  - Prose check (ai-writing-signs) not run on the post or the B2 report.
- Next concrete step
  - Your go/no-go on the post and on a Phase 2 submission.
- Open questions for me
  - Post the Kaggle discussion now, and under what name?
  - Submit a 5% Phase 2 stack, or keep quota for later?

## 2026-12-08 22:07
- What I did
  - Ran phase2/greedy_oof_stack.py: greedy forward selection (with replacement) over 50 public OOF
    members (CV >= 0.8355) plus Phase 2, on the shared folds. Honest check: select on four folds,
    score on the fifth.
  - Held-out mean AUC: with Phase 2 0.837198, without 0.837192; difference +0.000005 (sd 0.000007).
    Phase 2 adds nothing measurable to a greedy stack. The stack beats the best single member by
    about +0.0002 on held-out folds.
  - Nothing posted, nothing submitted.
- What is now broken or WIP
  - Kaggle post on hold (Mario: "don't post yet, we can do better").
- Next concrete step
  - Decide what "better" means: (a) a stack from greedy picks (needs their test predictions from the
    bank, free), or (b) more diverse TabPFN members (API spend, 4-12M tokens).
- Open questions for me
  - Which direction for "do better", and is a spend of about 12M tokens acceptable?

## 2026-12-08 22:34
- What I did
  - Built the greedy-selection stack from the public bank's test vectors (phase2/build_greedy_stack.py):
    15 picks, 9 distinct members, Phase 2 excluded. Written to scratch/kaggle_s6e12/stack_greedy.csv.
    Not submitted. OOF pooled AUC 0.837218 (in-sample); Spearman 0.9990 with stack_g4_d05.
  - Wrote phase2/oof_tabpfn4_te.py: TabPFN-4 with per-value target encoding (smoothing 100, inner
    5-fold for training rows) on the shared folds. Smoke test (3000 rows) ran; its OOF AUC (0.7932)
    is not comparable to the full run (small-sample target encoding is noisy).
  - Started the full run in the background (you approved the token spend). Log:
    scratch/oof/phase2te_run.log; fold checkpoints scratch/oof/phase2te_parts/.
- What is now broken or WIP
  - Full TE-TabPFN run (about 12M tokens). Kaggle post on hold; no submissions since round 4.
- Next concrete step
  - When the run finishes: held-out stack test with phase2/stack_oof_test.py style check against the
    greedy picks (with the TE model vs without).
- Open questions for me
  - None.

## 2026-12-08 23:26
- What I did
  - TE-TabPFN full run finished (5 folds, pooled OOF AUC 0.836840; a restart after two API drops
    resumed from checkpoints). Per fold: 0.836867, 0.837129, 0.836141, 0.837366, 0.836712.
  - phase2/te_stack_test.py: added one equal-weight slot to the greedy picks. TE-TabPFN +0.000012
    (sd 0.000009); raw Phase 2 +0.000004; control public member -0.000013. TE is ahead of the control
    by about 0.000025, which is about the size of its fold-to-fold noise. Marginal.
  - Nothing posted, nothing submitted.
- Next concrete step
  - Decide whether to build a stack with the TE model (free, from its test vectors) and whether to submit.

## 2026-12-09 18:45
- Decision (Mario): 0.83896 (goodpjw_p4 0.95 + run2 0.05) is the final Track A score. No further stacking.
- What I did
  - Prose check (ai-writing-signs) on docs/KAGGLE_POST_DRAFT.md: almost no vocabulary hits. Replaced the
    meta line "which I should be upfront about" with "The leaderboard result:".
  - Same check on the B2 report (autofit fork, docs/track-b/B2_REPORT.md): removed 12 em dashes and 4
    bold list labels; dropped "(the rubric asks)" from one heading. All 75 numeric tokens unchanged
    (checked against the committed version). Fork change is NOT committed yet.
- Open
  - Post the Kaggle draft (needs approval of text and account name).
  - Commit and push the B2 report prose fix in the fork (needs your go).
  - Link the report from the fork README.

## 2026-12-09 19:51
- Inner-agent port (autofit fork, branch qwen-inner-agent, commit 2d49554): AUTOFIT_OPEN_AGENT_MODEL
  lets the agent loop run on qwen3.8-27b; tools/qwen_anthropic_shim.py fixes the message order the
  HTW gateway rejects ("System message must be at the beginning"). Full autofit suite: 1220 passed.
- Probe: one Claude Code call through the shim returned OK.
- Clean run: autofit-serve on HTW (job 239482, Debug_node), session 73c126 on OpenML Adult
  (48,842 rows, budget 8, roc_auc, report model none, agent qwen3.8-27b via the shim).
- Compare with Claude sessions 338825 (HTW A100, Adult, budget 8, baseline 0.9342, ensemble 0.9343).
