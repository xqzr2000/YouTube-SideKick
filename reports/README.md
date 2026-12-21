# Experiment reports

One write-up per experiment from the spec (§8). Each states the question, setup, results with
uncertainty, decision and threats to validity. Numbers come from one user's private labels;
only aggregates appear here, and the marimo notebooks (`marimo/`) rerun every analysis on the public synthetic
sample.

| ID | Report | Status |
|---|---|---|
| E1 | [Which text representation should the filters use?](E1-representations.md) | done (M3); the planned follow-up E1b was replaced by the topic anchor (M4) |
| E2 | [Can the interest gate tell on-interest videos from the rest?](E2-interest-gate.md) | part 1 done (M3); part 2 (borderline "partly" seeds) remains unresolved |
| E3 | [How much can one compute fetch and still finish in 90 s?](E3-timing.md) | done (M4, WSL2; rechecked 2026-11-12); ChromeOS paused |
| E4 | [Does SideKick's ranking beat YouTube's own up-next?](E4-ranker.md) | done: part 1 (M4, v0 vs YouTube), part 2 (M6: learned rankers don't beat v0; performer cap and MMR dropped) |
| E5 | [Taste drift: are my labels stable over time, and should old 👎 fade?](E5-drift.md) | part 1 done (M7): relabel of 50 first-week labels after 39 days, κ 0.46, no drift shown, "meh" is the noisy label; part 2 (half-life) paused because the data threshold was never met |
| E6 | [Why does YouTube keep recommending what I don't want?](E6-persistence.md) | done (M7): breadth, not stickiness; fresh popular videos from a few channels across contexts |

## Work in progress

- [SQL validation brief](sql/README.md) · Synthetic exercises available. Analysis pending.
- [Public ranking benchmark](../docs/benchmark-plan.md) · Proposed protocol. No results yet.
