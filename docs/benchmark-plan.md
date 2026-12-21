# When does a learned ranker help?

**Draft for discussion** · No public benchmark has run. Codex drafted this protocol from
the project owner's research goals. The proposed datasets and thresholds can change before
the first evaluation.

## Why run this experiment?

On the [20-pool snapshot](../notebooks/YouTube_SideKick_Models_Explained.ipynb),
linear LambdaRank improved on v0 by 0.014 NDCG@10 (paired 95% interval −0.011 to +0.044)
and LightGBM by 0.001 (−0.015 to +0.018). Both estimates are uncertain. All labels came
from one person. Personal data collection has stopped.

The next question is whether a learned model beats a fixed score as the number of training
lists grows. Public data lets us repeat the method across users. Each dataset measures a
different outcome, so a win on clicks would say little about one viewer's explicit preferences.

## First study · MIND-small

Use [MIND](https://learn.microsoft.com/en-us/azure/open-datasets/dataset-microsoft-news)
news impressions. Each list contains articles with click labels. Keep the logged candidate
set together. Treat an unclicked article as zero gain without inferring dislike.

1. **Audit the data.** Count users, impressions, candidate counts, missing histories and
   no-click lists. Define how to handle empty histories, repeated items and ties. Report
   how many lists have no positive gain and exclude those from NDCG.
2. **Freeze the comparison.** Hold out users for testing. Keep those users fixed across
   training sizes. Use only information available before each impression for history and
   popularity. Fit any learned transformations on training data.
3. **Specify the baseline.** Reuse the [scoring components](../src/sidekick/recommend/score.py)
   supported by the data. Record feature definitions, weights and missing-value rules
   before evaluation. Call this a portable baseline because YouTube-specific signals
   such as recurrence across source lists are unavailable.
4. **Vary training size.** Try 20, 50, 100, 500 and 1,000 training impressions, subject to
   data availability. Repeat with several fixed random seeds. Compare the baseline,
   logistic regression, linear LambdaRank and LightGBM on the same features. Include random
   ordering and a single similarity score as checks.
5. **Report paired differences.** Compare each method with the portable baseline on the
   same impressions. Average NDCG@10 differences within each test user, then average across
   users. Bootstrap users for a 95% interval and report training-sample variation separately.
   Keep test users out of tuning.

## Decision after the pilot

Publish the split rules, data checks, learning curves, uncertainty and a short account of
what failed. A result with no clear improvement is informative. Document data access terms
and keep raw downloads out of Git.

If the pilot is reproducible, repeat the comparison on [KuaiRec](https://github.com/chongminggao/KuaiRec).
Check how watch-ratio thresholds and video duration affect the result. Report each dataset
separately. Retraining the methods on each dataset tests whether the approach is reusable.
Testing a trained model on a new domain would require a separate experiment.
