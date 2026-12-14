# E5 — Taste drift: are my labels stable over time, and should old 👎 fade?

*M7 · part 1: relabel answered 2026-12-14 · command: `just e5` · one user, one machine (WSL2)*

## Question

The spec's E5 asked for a time-decay half-life on 👎 feedback and Don't-show lines. On
2026-11-27 the database had 13 👎 over 9 days, which is far too few to estimate a half-life, so
E5 was scoped down to two parts (#52):

1. **Part 1 (this report):** are the hand labels stable after five weeks? If they changed, did
   they change **in one direction** (drift: taste moved) or **in no particular direction**
   (noise: the labeler is inconsistent on some videos)?
2. **Part 2 (later):** should old 👎 fade? Decided by a rule fixed in advance, once there are
   ≥ 40 👎 over ≥ 28 days.

## Setup

- **Sample:** 50 candidate labels drawn at random (fixed seed `e5-relabel`) from the first 7
  days of labeling, the newest label per (video, current video) pair in that window. They come
  from **7 current videos** (the first seeds: lectures, comedy, cooking, music and news).
- **Relabel:** answered again in the labeling app's `relabel` queue on 2026-12-14, **38–40
  days later** (median 39). The old answer was hidden, and the items were grouped by current
  video, as in the original pass. Answers went to a separate `relabels` table, so no earlier
  result changes.
- **Measures:**
  - **Agreement:** share of items with the same answer.
  - **Cohen's κ:** agreement corrected for chance. **Weighted κ** (linear) counts good↔bad as
    a bigger miss than good↔meh or meh↔bad.
  - **Mean shift:** new − old on good / meh / bad = 2 / 1 / 0. A shift away from 0 means
    drift.
  - **The old × new table**, to see where the changes are.
- **Uncertainty:** 95 % cluster bootstrap over current videos, because labels under one
  current video aren't independent. With 7 clusters the intervals are wide.

**How the result would be read** (fixed in #52, before answering): disagreement with a clear
direction (a mean-shift interval away from 0) is drift; disagreement without one is label
noise, which also caps how well any ranker can score against these labels.

## Results

**1. Overall: moderate agreement.**

| measure | value [95 % CI] |
|---|---|
| agreement | **68 %** [50 %, 85 %] |
| Cohen's κ | **0.46** [0.23, 0.62] |
| weighted κ (linear) | **0.55** [0.32, 0.71] |
| mean shift new − old (2/1/0) | **+0.12** [−0.19, +0.47] |

A κ of 0.4–0.6 is usually read as moderate agreement. Weighted κ is higher than plain κ, so
most misses are between neighbouring answers.

**2. The changes are almost all "meh".**

| old \ new | good | meh | bad | n | same answer |
|---|---|---|---|---|---|
| good | 21 | 1 | 3 | 25 | **84 %** |
| meh | **10** | 2 | 0 | 12 | **17 %** |
| bad | 1 | 1 | 11 | 13 | **85 %** |

Good and bad held up: 21 of 25 and 11 of 13 got the same answer again. **Meh didn't:** 10 of
12 first-week "meh" answers became "good", and only 2 stayed. Across the table, 12 answers
moved up (more lenient) and 4 moved down (stricter). The new answers use meh only 4 times in
50, against 12 the first time.

**3. Split two ways, the bad line is reliable and the good line isn't.** These are point
estimates computed from the table above, without intervals:

| question | agreement | κ |
|---|---|---|
| bad vs not bad | **90 %** | **0.75** |
| good vs not good | 70 % | 0.40 |

Whether a video is unwanted got the same answer 9 times in 10. Whether a video is worth
watching or just "fine" is where the answers move.

**4. 👎 over time: the half-life rule isn't met.** There are still 13 👎 over 9 days
(2026-W47: 10, W48: 3), none since 2026-11-25, against the rule's ≥ 40 over ≥ 28 days. The
half-life switch stays off.

## Answer

**Drift isn't shown. The labels are noisy in one specific place: the meh category.** The
mean shift is +0.12, but its interval runs from −0.19 to +0.47 and includes 0, so by the
reading fixed in advance this isn't drift.

The changes do lean one way (12 up, 4 down), and nearly all of the lean is meh → good. With 7
current videos that lean isn't significant, but it's worth naming. Either:

- **"Meh" meant something stricter in the first week.** First-week meh answers were mostly
  "drifted away from the course" (a generic explainer under a lecture) and "influencer".
  Today the same videos read as good enough, or
- **taste did move toward broader explainers,** which would be drift confined to one category.

This data can't tell these apart. Either way, the good and bad answers barely moved, and they
are the ones the filters and the bad@10 metric rely on.

## What it means for the rest of the project

- **Keep all labels.** Nothing here says the first-week labels are out of date, and the
  stable part (good vs bad) is what most decisions rested on: `just tune` sets the Stage C
  thresholds so that no good-labeled video is dropped and checks how many bad ones are caught,
  and the E4 bad share (YouTube 31 % vs SideKick 14 %; 15 % → 5 % without the
  performer cap) sits on the 90 % line.
- **A ceiling for ranking metrics.** Agreement with myself is 68 % on three answers and 70 %
  on good vs not good. NDCG@10 gives meh a gain of 1, so it carries the noisiest category.
  Small NDCG differences between rankers (a few hundredths) are within what relabeling the
  same pools could change. That's another reason not to chase the learned rankers until
  there are about 30 labeled current videos.
- **bad@10 is the most trustworthy metric** of the three in `just eval`, and should be read
  next to NDCG, not after it.
- **Possible follow-ups** (not decided, not built):
  - a sensitivity check in `just eval`: NDCG with meh scored as good, and with meh scored as
    bad. If a decision holds under both, the meh noise doesn't matter for it;
  - a one-line definition of meh in the labeling app's "How this works" (for example: "on
    topic but I wouldn't pick it next"), so later labels use it the same way;
  - an addendum listing the 16 changed items and their reasons, to tell the two explanations
    above apart.

## Threats to validity

- **7 current videos, 50 items.** The intervals resample current videos, and 7 clusters give
  wide intervals. The 12-vs-4 lean could be real and still not show up as significant.
- **One labeler, two sittings.** The second answers were given in one short session, and the
  first ones over three evenings. Mood, fatigue and the order of items differ between them.
- **Memory.** The old answers were hidden, but some videos may have been remembered. That
  would push agreement up, so true agreement may be lower than 68 %.
- **Five weeks of use in between.** Seeing many SideKick lists since then may have changed
  what "meh" feels like. That would be drift caused by using the tool, which this design
  can't separate from a change in taste.
- **The first week was the first seeds.** These were early contexts (lectures, stand-up,
  cooking, jazz, news) and may not represent later pools such as CS336.
