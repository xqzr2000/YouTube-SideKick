# SQL validation report (M8a)

**Status** · [Practice notebook available](../../notebooks/practice/SideKick_SQL_01.ipynb).
Codex prepared the exercises and setup. The project owner will write the SQL and interpret
the results. The report is pending.

## Question

Can the panel logs support a defensible click rate? A computed list can reach the panel
twice or never appear. The [event definitions](../../docs/events.md) explain the distinction.

1. Reconcile computed lists, rendered presentations and presentations with a click.
2. Find missing and repeated renders, unattributed feedback, unknown computes and
   actions whose rank points at the wrong video.
3. Define a valid click. Use one row per presentation before calculating the share
   of presentations with a click. Report downvotes separately because either action
   can occur first. Identify which parts of the path from opening the panel are observable.
4. Compare clicks by rank and explain why a rendered list cannot establish which cards
   a viewer saw.

## Data and workflow

Use the synthetic SQLite database bundled with the notebook. It includes planted errors
and a simulated preference for higher ranks. Compare query results with the generator's
counts after the first attempt. This checks the analysis method. It cannot establish how
viewers behave or which policy they prefer.

To regenerate the sample locally, run `just telemetry-sample` and open
`sqlite3 -readonly data/sample/telemetry.db`. Use `json_extract` for event payloads.
An existing local database is optional for private checks. Keep private data out of Colab
and version control. No additional panel use is required.
