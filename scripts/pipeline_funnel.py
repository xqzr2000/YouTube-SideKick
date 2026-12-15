"""Median candidate counts per pipeline stage over your real computes (read-only).

Prints the numbers behind the README's pipeline diagram; copy them into ``COUNTS`` and
``FOOTNOTE`` in ``scripts/make_pipeline_svg.py``. Opens the database read-only, so it is safe
while ``just dev`` runs. ``python3 scripts/pipeline_funnel.py`` (stdlib only).
"""

import os
import sqlite3
import statistics as st
from pathlib import Path

db = Path(os.environ.get("SIDEKICK_HOME", "~/.sidekick")).expanduser() / "sidekick.db"
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)

rows = con.execute("""
WITH full AS (   -- computes that ran the whole pipeline (they have a ranked list)
  SELECT DISTINCT compute_id FROM decisions WHERE stage = 'R'
)
SELECT c.compute_id, c.rounds_used, c.duration_ms,
  (SELECT COUNT(DISTINCT video_id) FROM candidates k
     WHERE k.compute_id = c.compute_id) AS collected,
  (SELECT COUNT(DISTINCT video_id) FROM candidates k
     WHERE k.compute_id = c.compute_id AND k.round = 0) AS from_upnext,
  (SELECT COUNT(*) FROM decisions d
     WHERE d.compute_id = c.compute_id AND d.stage = 'A' AND d.kept = 1) AS after_a,
  (SELECT COUNT(*) FROM decisions d
     WHERE d.compute_id = c.compute_id AND d.stage = 'B' AND d.kept = 1) AS after_b,
  (SELECT COUNT(*) FROM decisions d WHERE d.compute_id = c.compute_id AND d.stage = 'B'
     AND json_extract(d.features, '$.enriched') = 1) AS enriched,
  (SELECT COUNT(*) FROM decisions d
     WHERE d.compute_id = c.compute_id AND d.stage = 'C' AND d.kept = 1) AS after_c,
  (SELECT COUNT(*) FROM decisions d
     WHERE d.compute_id = c.compute_id AND d.stage = 'R' AND d.kept = 1) AS shown
FROM computes c JOIN full USING (compute_id)
WHERE c.status = 'ok'
""").fetchall()

cols = [
    "rounds_used",
    "duration_ms",
    "collected",
    "from_upnext",
    "after_a",
    "after_b",
    "enriched",
    "after_c",
    "shown",
]
if not rows:
    raise SystemExit(f"No full computes found in {db}")
data = {k: [r[i + 1] for r in rows if r[i + 1] is not None] for i, k in enumerate(cols)}
med = {k: st.median(v) if v else None for k, v in data.items()}


def q(v, p):
    return sorted(v)[int(p * (len(v) - 1))] if v else None


first, last = con.execute("""SELECT MIN(ts), MAX(ts) FROM computes c
  WHERE EXISTS (SELECT 1 FROM decisions d WHERE d.compute_id = c.compute_id AND d.stage = 'R')
""").fetchone()
print(f"{len(rows)} full computes, {first[:10]} to {last[:10]}")
print(f"{'stage':<14}{'median':>8}   p25-p75")
for k in cols:
    print(f"{k:<14}{med[k]:>8}   {q(data[k], 0.25)}-{q(data[k], 0.75)}")
print(f"rounds 2-3 ran in {sum((r[1] or 0) >= 2 for r in rows) / len(rows):.0%} of computes")
