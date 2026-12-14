"""M8a: rendered slates and attributed feedback (``POST /events``, schema v7)."""

import json
import sqlite3
import uuid

import pytest
from fastapi.testclient import TestClient

from sidekick.api import app as appmod
from sidekick.api.jobs import Card, JobResult, JobRunner
from sidekick.config import ENV_VAR
from sidekick.models import VideoMeta
from sidekick.recommend import Config
from sidekick.store import db as dbmod
from sidekick.store.db import SCHEMA_VERSION, Store

VID = "bFZ-0FH5hfs"
CARDS = ["AAAAAAAAAA1", "AAAAAAAAAA2", "AAAAAAAAAA3"]
TS = "2026-12-14T19:00:00Z"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_VAR, str(tmp_path))
    (tmp_path / "profile.md").write_text("## Interests\n- statistics\n\n## Don't show me\n")
    return tmp_path


def fake_run(job, step):
    """Like the real compute: logs the compute and its computed slate (impressions)."""
    with Store.open() as store:
        cid = store.start_compute(job.video_id, trigger=job.trigger)
        store.finish_compute(cid, pages_fetched=1, duration_ms=10)
        store.log_impressions(cid, CARDS)
    cards = [
        Card(v, f"title {i}", "chan", 60, "https://i.ytimg.com/x", i)
        for i, v in enumerate(CARDS, 1)
    ]
    return JobResult(compute_id=cid, cards=cards, policy_version=Config().policy_version)


@pytest.fixture
def client(home):
    old = appmod.app.state.runner
    appmod.app.state.runner = JobRunner(fake_run, threaded=False)
    yield TestClient(appmod.app)
    appmod.app.state.runner = old


def uid() -> str:
    return str(uuid.uuid4())


def rendered(job: dict, exposure_id: str, **kw) -> dict:
    return {
        "event_id": uid(),
        "event_type": "slate_rendered",
        "client_ts": TS,
        "exposure_id": exposure_id,
        "compute_id": job["compute_id"],
        "policy_version": job["policy_version"],
        "trigger": "open",
        "current_video_id": VID,
        "video_ids": [c["video_id"] for c in job["cards"]],
        **kw,
    }


def card_event(kind: str, job: dict, exposure_id: str, rank: int, **kw) -> dict:
    return {
        "event_id": uid(),
        "event_type": kind,
        "client_ts": TS,
        "exposure_id": exposure_id,
        "compute_id": job["compute_id"],
        "video_id": job["cards"][rank - 1]["video_id"],
        "rank": rank,
        **kw,
    }


def events(home) -> list[dict]:
    with Store.open() as store:
        rows = store.conn.execute(
            "SELECT event_id, event_type, payload FROM events ORDER BY received_at, rowid"
        ).fetchall()
    return [{"event_id": r[0], "type": r[1], **json.loads(r[2])} for r in rows]


def test_policy_version_names_the_pick_step(client):
    assert Config().policy_version == "v0;caps=lecture:none,other:none;mmr=off"
    cfg = Config(caps={"lecture": 5, "other": None}, mmr=True)
    assert cfg.policy_version.startswith("v0;caps=lecture:5,other:none;mmr=on(")
    job = client.post("/computes", json={"video_id": VID}).json()
    assert job["policy_version"] == Config().policy_version


def test_rendered_slate_is_stored_once_even_when_retried(client, home):
    job = client.post("/computes", json={"video_id": VID}).json()
    ev = rendered(job, uid())
    first = client.post("/events", json=ev).json()
    again = client.post("/events", json=ev)
    assert first["duplicate"] is False
    assert again.status_code == 200 and again.json()["duplicate"] is True
    [row] = events(home)
    assert row["type"] == "slate_rendered" and row["video_ids"] == CARDS
    assert row["event_version"] == 1 and row["policy_version"] == job["policy_version"]


def test_same_event_id_with_another_payload_is_a_conflict(client, home):
    job = client.post("/computes", json={"video_id": VID}).json()
    ev = rendered(job, uid())
    client.post("/events", json=ev)
    r = client.post("/events", json={**ev, "video_ids": CARDS[:2]})
    assert r.status_code == 409
    assert len(events(home)) == 1


def test_click_carries_its_slate_and_rank(client, home):
    job = client.post("/computes", json={"video_id": VID}).json()
    exp = uid()
    client.post("/events", json=rendered(job, exp))
    click = card_event("click", job, exp, rank=2)
    assert client.post("/events", json=click).json()["profile_line"] is None
    client.post("/events", json=click)  # a retry: no second feedback row

    evs = events(home)
    slates = {e["exposure_id"]: e for e in evs if e["type"] == "slate_rendered"}
    [c] = [e for e in evs if e["type"] == "click"]
    slate = slates[c["exposure_id"]]
    assert slate["compute_id"] == c["compute_id"] == job["compute_id"]
    assert slate["video_ids"][c["rank"] - 1] == c["video_id"] == CARDS[1]
    with Store.open() as store:
        rows = store.conn.execute("SELECT type, compute_id, event_id FROM feedback").fetchall()
    assert [tuple(r) for r in rows] == [("click", job["compute_id"], click["event_id"])]


def test_downvote_retried_appends_the_note_once(client, home):
    with Store.open() as store:
        store.upsert_meta(VideoMeta("AAAAAAAAAA3", title="Lecture 3", channel="MIT"))
        store.commit()
    job = client.post("/computes", json={"video_id": VID}).json()
    exp = uid()
    client.post("/events", json=rendered(job, exp))
    dv = card_event("downvote", job, exp, rank=3, note="  too long ")
    r = client.post("/events", json=dv).json()
    assert "too long" in r["profile_line"] and "Lecture 3 · MIT" in r["profile_line"]
    assert client.post("/events", json=dv).json() == {
        "ok": True,
        "event_id": dv["event_id"],
        "duplicate": True,
        "profile_line": None,
    }
    assert (home / "profile.md").read_text().count("too long") == 1
    [e] = [e for e in events(home) if e["type"] == "downvote"]
    assert e["note"] == "too long" and e["rank"] == 3
    with Store.open() as store:
        assert store.downvoted_video_ids() == {"AAAAAAAAAA3"}


@pytest.mark.parametrize(
    "change",
    [
        {"note": "   "},  # a 👎 needs a real note
        {"note": None},
        {"rank": 0},
        {"exposure_id": "x"},  # too short to be a client id
        {"video_id": "not-an-id"},
        {"client_ts": "2026-12-14T19:00:00"},  # no time zone
        {"surprise": 1},  # unknown fields are refused
        {"event_type": "hover"},
    ],
)
def test_bad_events_are_refused_and_change_nothing(client, home, change):
    job = client.post("/computes", json={"video_id": VID}).json()
    ev = {**card_event("downvote", job, uid(), rank=1, note="no"), **change}
    ev = {k: v for k, v in ev.items() if v is not None}
    assert client.post("/events", json=ev).status_code == 422
    assert events(home) == []
    assert "## Don't show me\n" == (home / "profile.md").read_text().split("- statistics\n\n")[1]


def test_unknown_compute_is_kept_in_the_event_but_not_linked(client, home):
    """A click whose compute isn't in this database (another machine, a wiped DB) is still
    stored; ``feedback.compute_id`` stays empty because of its foreign key."""
    job = {"compute_id": "20991231T000000Z-ffffff", "cards": [{"video_id": CARDS[0]}]}
    ev = card_event("click", job, uid(), rank=1)
    assert client.post("/events", json=ev).status_code == 200
    with Store.open() as store:
        fb = store.conn.execute("SELECT compute_id, event_id FROM feedback").fetchone()
    assert tuple(fb) == (None, ev["event_id"])
    assert events(home)[0]["compute_id"] == job["compute_id"]


def test_a_computed_slate_is_not_a_rendered_one(client, home):
    """The backend logs every computed slate; only the panel says one was presented. A
    compute the panel never showed has impressions but no slate_rendered event, and one shown
    twice (e.g. the panel reopened on it) has two exposures."""
    never = client.post("/computes", json={"video_id": VID}).json()
    twice = client.post("/computes", json={"video_id": "wQXdPZikag0"}).json()
    for _ in range(2):
        client.post("/events", json=rendered(twice, uid()))
    with Store.open() as store:
        computed = {r[0] for r in store.conn.execute("SELECT DISTINCT compute_id FROM impressions")}
    shown = [e["compute_id"] for e in events(home)]
    assert computed == {never["compute_id"], twice["compute_id"]}
    assert shown == [twice["compute_id"]] * 2
    assert len({e["exposure_id"] for e in events(home)}) == 2


def test_old_feedback_call_still_works_and_is_unattributed(client, home):
    job = client.post("/computes", json={"video_id": VID}).json()
    body = {"type": "click", "video_id": CARDS[0], "compute_id": job["compute_id"]}
    assert client.post("/feedback", json=body).status_code == 200
    with Store.open() as store:
        row = store.conn.execute("SELECT type, event_id FROM feedback").fetchone()
    assert tuple(row) == ("click", None)
    assert events(home) == []


def test_database_from_before_v7_migrates_and_keeps_its_feedback(tmp_path, monkeypatch, client):
    """A schema-v6 database (with feedback logged by the M5 panel) gains the events table and
    an empty ``feedback.event_id``; nothing old changes."""
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    for v in range(1, 7):
        conn.executescript(dbmod._MIGRATIONS[v])
    conn.execute("PRAGMA user_version = 6")
    conn.execute(
        "INSERT INTO computes (compute_id, ts, current_video_id, trigger, status) "
        "VALUES ('20261107T010000Z-abcdef', '2026-11-07T01:00:00+00:00', ?, 'click', 'ok')",
        (VID,),
    )
    conn.execute(
        "INSERT INTO feedback (ts, compute_id, video_id, type) VALUES "
        "('2026-11-07T01:01:00+00:00', '20261107T010000Z-abcdef', 'AAAAAAAAAA1', 'click')"
    )
    conn.commit()
    conn.close()

    with Store(path) as store:
        assert store.schema_version == SCHEMA_VERSION == 7
        assert store.counts()["events"] == 0
        row = store.conn.execute("SELECT type, compute_id, event_id FROM feedback").fetchone()
        assert tuple(row) == ("click", "20261107T010000Z-abcdef", None)
        store.add_event("e-0000001", "slate_rendered", 1, {"exposure_id": "x-0000001"})
        store.commit()
        got = store.conn.execute(
            "SELECT json_extract(payload, '$.exposure_id') FROM events"
        ).fetchone()[0]
        assert got == "x-0000001"


def test_payload_is_stored_as_canonical_json(home):
    with Store.open() as store:
        assert store.add_event("e-0000002", "click", 1, {"b": 1, "a": [2, 1]})
        assert not store.add_event("e-0000002", "click", 1, {"a": [2, 1], "b": 1})
        with pytest.raises(dbmod.EventConflict):
            store.add_event("e-0000002", "downvote", 1, {"a": [2, 1], "b": 1})
        assert store.conn.execute("SELECT payload FROM events").fetchone()[0] == '{"a":[2,1],"b":1}'


def test_a_failed_profile_write_stores_nothing(home, monkeypatch):
    """The event, its feedback row and the profile line go together: if writing the profile
    fails, the request fails and a retry starts clean."""

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(appmod, "append_dont_show", boom)
    c = TestClient(appmod.app, raise_server_exceptions=False)
    dv = card_event(
        "downvote", {"compute_id": None, "cards": [{"video_id": CARDS[0]}]}, uid(), 1, note="x"
    )
    assert c.post("/events", json=dv).status_code == 500
    with Store.open() as store:
        assert store.counts()["events"] == 0 and store.counts()["feedback"] == 0


def test_synthetic_telemetry_sample_matches_what_it_planted(tmp_path):
    from sidekick.telemetry import make_sample

    path = tmp_path / "t.db"
    p = make_sample(path, seed=3, n_computes=40)
    with Store(path) as store:
        n = dict(
            store.conn.execute("SELECT event_type, COUNT(*) FROM events GROUP BY 1").fetchall()
        )
        assert store.schema_version == SCHEMA_VERSION
        assert store.counts()["computes"] == p.computes == 40
        assert n["slate_rendered"] == p.rendered_slates
        assert n["click"] == p.clicks and n.get("downvote", 0) == p.downvotes
        legacy = store.conn.execute("SELECT COUNT(*) FROM feedback WHERE event_id IS NULL")
        assert legacy.fetchone()[0] == p.legacy_feedback == 3
        payloads = [r[0] for r in store.conn.execute("SELECT payload FROM events ORDER BY rowid")]
    assert p.computes - p.never_rendered + p.rendered_twice == p.rendered_slates
    assert sum(p.clicks_by_rank.values()) == p.clicks
    again = tmp_path / "u.db"
    make_sample(again, seed=3, n_computes=40)
    with Store(again) as store:
        assert [
            r[0] for r in store.conn.execute("SELECT payload FROM events ORDER BY rowid")
        ] == payloads
