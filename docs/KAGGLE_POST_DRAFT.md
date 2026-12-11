Title: S6E12 with Autofit: what steering changed, and what the leaderboard can't tell us

Autofit is a Claude Code plugin from Prior Labs that runs a feature-engineering loop on top of TabPFN.
I ran it on this competition twice, on the same table, same fold and same budget, and the only
difference was that the second run got three notes from me.

The notes:
1. The data is synthetic, generated from an original dataset, most likely the IBM HR attrition data.
2. Ratio features: years at company / total working years, monthly income / job level.
3. The metric is ROC AUC, so only the ranking matters.

What happened:
- Run 1 (no notes) and run 2 (notes) have the same baseline, 0.835341 CV on one fold.
- Autofit's own ensemble gain is +0.00040 CV for run 1 and +0.00042 for run 2. Near-identical setups
  differed by up to 0.00025 in the agent's own measurements, so these gaps are inside the noise.
- The notes changed which experiments ran. The ratios I asked for became the best single model in
  run 2 (experiment 029), and the artifact-hunting experiments (023, 037) entered the final ensemble.
  Run 1 found the same ratios itself but kept them out of its final model.
- The one solid gain in both runs was out-of-fold target encoding of exact values. The agent read it
  as signal specific to the generator's values.

The leaderboard result:
- Our best submission is 0.95 of goodpjw2008's part-4 bank file plus 5% of the run 2 ensemble:
  0.83896 public, about rank 67 of 1,095 on the 8 Dec snapshot.
- The bank file is community work; credit goodpjw2008 in the post and the repo.
- That is a blend of public out-of-fold bank predictions. The forum has said clearly that public-board
  blending is noise-level here (bootstrapped SE about 0.002), so I don't read the rank as a skill
  result. The private board decides, and I'd judge the Autofit part by the CV numbers above.
- The 5% dose comes from a public-board dose curve, so it is tuned to the public set. I haven't
  tested it on a holdout.

Setup and code: https://github.com/mario-koddenbrock/DOOR_03-impress-the-grandmaster. Full report with the session IDs and per-experiment changes: https://github.com/mario-koddenbrock/DOOR_03-impress-the-grandmaster/blob/main/docs/A1_REPORT.md.
Sessions: b18d4b (no notes), 1bcb7b (notes).

Questions I'd like the forum's view on: do the synthetic-generator artifacts in the one-hot and
target-encoding experiments transfer to the private rows, or are they specific to the public split?
