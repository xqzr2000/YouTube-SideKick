# SQL validation report (M8a)

*To be written by the repo owner. This page only says what the report covers and how to run
it; the queries and the readout are the owner's own work.*

## What it answers

From the panel events ([event contract](../../docs/events.md)):

1. **Counts:** computed slates, rendered slates, rendered slates with at least one click, and
   feedback that can't be attributed to a rendered slate.
2. **Data checks:** computes never rendered, computes rendered more than once, clicks or 👎
   whose `exposure_id` has no `slate_rendered` event, clicks whose `rank` doesn't point at
   their `video_id`, and feedback rows without an event.
3. **Clicks by rank** (position bias).
4. **The usage funnel:** panel opened → rendered → clicked → 👎.

Rules: aggregate to **one row per slate** before computing a rate, and read payload fields with
`json_extract`. Results from one user's real database are a **demonstration of the method**,
not findings about users.

## Running it

The queries run on two databases, read-only:

- the synthetic one: `just telemetry-sample` (prints the planted counts to check against);
- the real one: `~/.sidekick/sidekick.db` (safe beside `just dev` when opened read-only).

```bash
sqlite3 -readonly data/sample/telemetry.db < reports/sql/<query>.sql
sqlite3 -readonly ~/.sidekick/sidekick.db  < reports/sql/<query>.sql
```

(`sudo apt install sqlite3` if the command is missing.)
