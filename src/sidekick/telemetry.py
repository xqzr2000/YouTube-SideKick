"""M8a: a synthetic telemetry database, for writing and checking SQL against panel events.

``just telemetry-sample`` (``python -m sidekick.telemetry [PATH]``) writes a schema-v7
database with three weeks of made-up panel use: computes, computed slates (``impressions``)
and the panel's events (``slate_rendered``, ``click``, ``downvote``) with their ``feedback``
rows. It is fully deterministic (``--seed``), needs no profile or YouTube access, and holds no
real data, so it can be shared.

It also plants the problems a validation report should find, and prints how many of each it
planted (the "known answers"):

- computes the panel never rendered (the panel was closed or moved on first);
- slates rendered twice (the panel reopened on the same compute: one compute, two exposures);
- clicks whose ``slate_rendered`` event never arrived (an exposure_id with no slate);
- a click whose rank points at a different video than the one clicked (a client bug);
- feedback from the old ``POST /feedback`` call (no ``event_id``, so no exposure);
- a click on a compute this database doesn't have, from a slate it doesn't have either
  (``feedback.compute_id`` is empty; the payload still names the compute).

Clicks follow a planted position bias: the chance that a click lands on rank r is
proportional to 1 / r. Nothing here computes a rate or a funnel; that is the report's job.
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sidekick.recommend import Config
from sidekick.store.db import Store

DEFAULT_PATH = Path("data/sample/telemetry.db")
START = datetime(2026, 12, 15, 17, 0, tzinfo=UTC)
TRIGGERS = (("open", 0.45), ("refresh", 0.30), ("click", 0.25))
P_NEVER_RENDERED = 0.08
P_RENDERED_TWICE = 0.06
P_CLICK = 0.35  # per rendered slate
P_DOWNVOTE = 0.10  # per rendered slate
NOTES = ("not related", "influencer", "politics", "too long", "clickbait")
_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"


@dataclass
class Planted:
    """What the generator put in, for checking a report against."""

    computes: int = 0
    computed_slates: int = 0
    rendered_slates: int = 0
    never_rendered: int = 0
    rendered_twice: int = 0
    clicks: int = 0
    downvotes: int = 0
    orphan_clicks: int = 0  # exposure_id with no slate_rendered event
    rank_mismatches: int = 0
    legacy_feedback: int = 0
    unknown_compute_clicks: int = 0
    clicks_by_rank: dict[int, int] = field(default_factory=dict)

    def lines(self) -> list[str]:
        by_rank = ", ".join(f"{r}: {n}" for r, n in sorted(self.clicks_by_rank.items()))
        return [
            f"computes (panel)                  {self.computes}",
            f"computed slates (impressions)     {self.computed_slates}",
            f"rendered slates (events)          {self.rendered_slates}",
            f"  computes never rendered         {self.never_rendered}",
            f"  computes rendered twice         {self.rendered_twice}",
            f"click events                      {self.clicks}",
            f"  with no slate_rendered          {self.orphan_clicks}",
            f"  rank points at another video    {self.rank_mismatches}",
            f"  on a compute not in this DB     {self.unknown_compute_clicks}  (no slate either)",
            f"downvote events                   {self.downvotes}",
            f"feedback without an event (old)   {self.legacy_feedback}",
            f"click events by rank              {by_rank}",
        ]


def _video_id(rng: random.Random) -> str:
    return "".join(rng.choice(_ALPHABET) for _ in range(11))


def _uuid(rng: random.Random) -> str:
    h = f"{rng.getrandbits(128):032x}"
    return f"{h[:8]}-{h[8:12]}-4{h[13:16]}-a{h[17:20]}-{h[20:32]}"


def _iso(ts: datetime) -> str:
    return ts.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _pick(rng: random.Random, weighted) -> str:
    x, acc = rng.random(), 0.0
    for v, w in weighted:
        acc += w
        if x < acc:
            return v
    return weighted[-1][0]


def _biased_rank(rng: random.Random, n: int) -> int:
    weights = [1 / r for r in range(1, n + 1)]
    return rng.choices(range(1, n + 1), weights=weights)[0]


def make_sample(path: Path | str, *, seed: int = 0, n_computes: int = 120) -> Planted:
    """Write a fresh synthetic telemetry database at ``path`` and return what was planted."""
    path = Path(path)
    for suffix in ("", "-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)
    rng = random.Random(seed)
    policy = Config().policy_version
    pool = [_video_id(rng) for _ in range(400)]
    seeds = [_video_id(rng) for _ in range(25)]
    p = Planted()
    slates: list[dict] = []  # rendered slates, for the planted anomalies at the end

    with Store(path) as store:
        conn = store.conn

        def event(kind: str, payload: dict, received: datetime) -> None:
            store.add_event(payload["event_id"], kind, 1, payload, received_at=_iso(received))

        def feedback(kind, video, compute_id, ts, event_id=None, note=None):
            store.insert_feedback(
                video, kind, compute_id=compute_id, note=note, ts=_iso(ts), event_id=event_id
            )

        def card_event(kind, slate, rank, video, ts, *, note=None):
            payload = {
                "event_id": _uuid(rng),
                "event_version": 1,
                "event_type": kind,
                "client_ts": _iso(ts),
                "exposure_id": slate["exposure_id"],
                "compute_id": slate["compute_id"],
                "video_id": video,
                "rank": rank,
            }
            if note:
                payload["note"] = note
            received = ts + timedelta(milliseconds=rng.randint(20, 400))
            event(kind, payload, received)
            known = store.compute_exists(slate["compute_id"])
            feedback(
                kind,
                video,
                slate["compute_id"] if known else None,
                received,
                payload["event_id"],
                note,
            )
            return payload

        with conn:
            ts = START
            current = rng.choice(seeds)
            for i in range(n_computes):
                ts += timedelta(minutes=rng.randint(4, 40))
                if rng.random() < 0.15:  # next session, a later day
                    ts += timedelta(hours=rng.randint(10, 30))
                trigger = _pick(rng, TRIGGERS)
                if trigger == "open":
                    current = rng.choice(seeds)
                cid = f"{ts.strftime('%Y%m%dT%H%M%SZ')}-{i:06x}"
                conn.execute(
                    "INSERT INTO computes (compute_id, ts, current_video_id, trigger, mode, "
                    "rounds_used, pages_fetched, duration_ms, status) "
                    "VALUES (?, ?, ?, ?, 'interest', 1, ?, ?, 'ok')",
                    (
                        cid,
                        ts.isoformat(timespec="seconds"),
                        current,
                        trigger,
                        rng.randint(6, 27),
                        rng.randint(15_000, 80_000),
                    ),
                )
                shown = rng.sample(pool, 10)
                conn.executemany(
                    "INSERT INTO impressions (compute_id, video_id, rank) VALUES (?, ?, ?)",
                    [(cid, v, r) for r, v in enumerate(shown, 1)],
                )
                p.computes += 1
                p.computed_slates += 1
                done = ts + timedelta(seconds=rng.randint(15, 80))

                if rng.random() < P_NEVER_RENDERED:
                    p.never_rendered += 1
                    continue
                times = 2 if rng.random() < P_RENDERED_TWICE else 1
                p.rendered_twice += times == 2
                for k in range(times):
                    at = done + timedelta(minutes=30 * k, milliseconds=rng.randint(50, 900))
                    slate = {
                        "event_id": _uuid(rng),
                        "event_version": 1,
                        "event_type": "slate_rendered",
                        "client_ts": _iso(at),
                        "exposure_id": _uuid(rng),
                        "compute_id": cid,
                        "policy_version": policy,
                        "trigger": trigger,
                        "current_video_id": current,
                        "video_ids": shown,
                    }
                    event(
                        "slate_rendered", slate, at + timedelta(milliseconds=rng.randint(20, 400))
                    )
                    slates.append(slate)
                    p.rendered_slates += 1
                    act = at + timedelta(seconds=rng.randint(5, 240))
                    if rng.random() < P_DOWNVOTE:
                        r = rng.randint(1, 10)
                        card_event("downvote", slate, r, shown[r - 1], act, note=rng.choice(NOTES))
                        p.downvotes += 1
                        act += timedelta(seconds=rng.randint(3, 30))
                    if rng.random() < P_CLICK:
                        r = _biased_rank(rng, 10)
                        card_event("click", slate, r, shown[r - 1], act)
                        p.clicks += 1
                        p.clicks_by_rank[r] = p.clicks_by_rank.get(r, 0) + 1
                        current = shown[r - 1]

            # planted problems
            later = ts + timedelta(hours=1)
            for _ in range(2):  # the slate event was lost: the click's exposure has no slate
                s = dict(rng.choice(slates), exposure_id=_uuid(rng))
                r = _biased_rank(rng, 10)
                card_event("click", s, r, s["video_ids"][r - 1], later)
                p.clicks += 1
                p.orphan_clicks += 1
                p.clicks_by_rank[r] = p.clicks_by_rank.get(r, 0) + 1
                later += timedelta(minutes=3)
            s = rng.choice(slates)  # a client bug: the rank doesn't match the video
            card_event("click", s, 4, s["video_ids"][6], later)
            p.clicks += 1
            p.rank_mismatches += 1
            p.clicks_by_rank[4] = p.clicks_by_rank.get(4, 0) + 1
            # a compute from another machine or a wiped DB; its slate isn't here either
            gone = dict(
                rng.choice(slates), compute_id="20261101T000000Z-deadbe", exposure_id=_uuid(rng)
            )
            card_event("click", gone, 1, gone["video_ids"][0], later + timedelta(minutes=5))
            p.clicks += 1
            p.unknown_compute_clicks += 1
            p.clicks_by_rank[1] = p.clicks_by_rank.get(1, 0) + 1
            for k in range(3):  # the old POST /feedback: no event, no exposure
                s = rng.choice(slates)
                feedback(
                    "click", s["video_ids"][0], s["compute_id"], later + timedelta(minutes=10 + k)
                )
                p.legacy_feedback += 1
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("path", nargs="?", default=str(DEFAULT_PATH), help=f"default {DEFAULT_PATH}")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--computes", type=int, default=120)
    a = ap.parse_args(argv)
    planted = make_sample(a.path, seed=a.seed, n_computes=a.computes)
    print(f"wrote {a.path} (synthetic, seed {a.seed})\n\nplanted:")
    for line in planted.lines():
        print(f"  {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
