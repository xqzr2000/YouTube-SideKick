"""The models-notebook export: shape, and that no private text can leave the private folder."""

import json

import pytest

from sidekick import lessons as L
from sidekick.config import Paths
from sidekick.filters import thresholds as thmod
from sidekick.profile import parse_profile
from sidekick.rank.dataset import FEATURES
from sidekick.recommend import recommend
from sidekick.store.db import Store
from sidekick.topic.nlp import HeuristicTagger
from test_recommend import CUR, FakeFetcher, FakeSB

# Every private line is distinctive, so finding it anywhere in the export is a real leak.
SECRET_PROFILE = parse_profile(
    "## Interests\n- bayesian statistics zqxinterest\n\n"
    "## Rules\n- min_duration: 3m\n- exclude_keywords: pizza, zqxkeyword\n"
    "- exclude_channels: Garage\n\n"
    "## Don't show me\n- late night political show zqxdontshow\n"
)
OLD_PROFILE = parse_profile("## Don't show me\n- an old line zqxretired\n")


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "sidekick.db")  # the private folder layout, for the CLI test
    yield s
    s.close()


def _run(store, tmp_path):
    th = thmod.Thresholds()
    th.sim["tfidf"] = {"gate": 0.05, "dont_show": 0.10, "downvoted": 0.9}
    return recommend(
        store,
        SECRET_PROFILE,
        video_id=CUR,
        fetcher=FakeFetcher(),
        sponsorblock=FakeSB(),
        tagger=HeuristicTagger(),
        thresholds=th,
        paths=Paths(tmp_path),
    )


@pytest.fixture
def filled(store, tmp_path):
    store.save_profile_version(OLD_PROFILE)
    res = _run(store, tmp_path)
    cid = res.compute_id
    shown = [r.candidate.video_id for r in res.ranked if r.rank]
    lid = store.add_label(shown[0], "good", compute_id=cid, reason="note zqxreason")
    store.add_label(shown[1], "bad", compute_id=cid)
    store.add_label(CUR, "good", kind="seed")
    store.add_relabel(lid, "meh", reason="changed zqxrelabel")
    store.log_feedback(shown[2], "downvote", compute_id=cid, note="zqxnote too loud")
    return store, res


def test_reason_kinds_keep_only_language_codes():
    assert L.reason_kinds("keyword:secret;short;lang:de;dont_show:a line") == [
        "keyword",
        "short",
        "lang:de",
        "dont_show",
    ]
    assert L.reason_kinds("script:Japanese;channel:Garage") == ["script:Japanese", "channel"]
    assert L.reason_kinds(None) == []


def test_stage_features_is_an_allowlist():
    out = L.stage_features(
        {
            "dont_show_sim": 0.3,
            "dont_show_line": "secret",
            "interest_line": "secret",
            "news_context": "category",
            "clickbait": 0.1,
            "anything_new": 1,
        }
    )
    assert out == {"dont_show_sim": 0.3, "news": True, "clickbait": 0.1}


def test_public_lists_drop_query_text():
    assert L.public_lists(["upnext", "query:bayesian zqxinterest", "snowball:BAYES000001"]) == [
        "query",
        "snowball:BAYES000001",
        "upnext",
    ]


def test_export_shape(filled):
    store, res = filled
    data = L.build(store)
    assert data["format_version"] == L.FORMAT_VERSION
    assert list(data["features"]) == list(FEATURES)
    (pool,) = data["pools"]
    assert pool["current_video"] == CUR
    assert set(pool["rows"][0]["features"]) == set(FEATURES)
    assert sum(1 for r in pool["rows"] if r["label"]) == 2
    assert {f["stage"] for f in data["filters"]} >= {"A", "B", "C"}
    assert CUR in data["videos"] and data["videos"][CUR]["text"].startswith("17. Bayesian")
    assert data["labels"]["seed"][0]["answer"] == "yes"
    assert data["relabels"][0]["first"] == "good" and data["relabels"][0]["relabel"] == "meh"
    assert data["timing"] and data["timing"][0]["pages"] > 0
    json.dumps(data, allow_nan=False)  # no NaN survives


def test_no_private_text_anywhere_in_the_file(filled, tmp_path):
    store, _ = filled
    data = L.build(store)
    secrets = L.private_strings(store, SECRET_PROFILE)
    assert {"late night political show zqxdontshow", "an old line zqxretired"} <= secrets
    assert L.private_hits(data, secrets) == []
    path = tmp_path / "out" / "lessons.json.gz"
    L.write(data, path)
    raw = json.dumps(L.load(path)).lower()
    for marker in ("zqxdontshow", "zqxretired", "zqxkeyword", "zqxreason", "zqxrelabel", "zqxnote"):
        assert marker not in raw, marker
    # the interest line's text only ever appears inside YouTube's own words, never elsewhere
    assert "zqxinterest" not in json.dumps({k: v for k, v in data.items() if k != "videos"})


def test_a_leak_is_caught(filled):
    store, _ = filled
    data = L.build(store)
    data["pools"][0]["rows"][0]["group"] = "Late night political show zqxdontshow"
    hits = L.private_hits(data, L.private_strings(store, SECRET_PROFILE))
    assert hits == [("late night political show zqxdontshow", "pools[0].rows[0].group")]


def test_youtube_words_and_feature_descriptions_are_not_leaks():
    # a one-word Interest that is also a channel name and a word in the feature descriptions
    data = {
        "features": {"lang_conf": "fastText confidence of the detected language"},
        "videos": {"V1": {"title": "PCA for spectra", "channel": "Chemometrics Lab"}},
        "pools": [
            {"rows": [{"group": "channel:chemometrics lab"}, {"group": "person:Chemometrics"}]}
        ],
        "filters": [{"features": {"clickbait_parts": {"bait_phrases": ["chemometrics lab"]}}}],
    }
    assert L.private_hits(data, {"chemometrics", "language"}) == []
    # the same word in a field that isn't YouTube's text is still a leak
    data["pools"][0]["rows"].append({"group": "chemometrics and spectroscopy"})
    assert L.private_hits(data, {"chemometrics"}) == [("chemometrics", "pools[0].rows[2].group")]


def test_cli_refuses_on_a_leak_and_writes_otherwise(filled, tmp_path, monkeypatch, capsys):
    store, _ = filled
    home = tmp_path
    (home / "profile.md").write_text(SECRET_PROFILE.text)
    monkeypatch.setenv("SIDEKICK_HOME", str(home))
    out = tmp_path / "x.json.gz"
    assert L.main(["--out", str(out), "--dry-run"]) == 0
    assert not out.exists()
    assert "Current videos in the export" in capsys.readouterr().out
    assert L.main(["--out", str(out)]) == 0 and out.exists()

    monkeypatch.setattr(
        L, "build", lambda s: {**L.load(out), "leak": "late night political show zqxdontshow"}
    )
    assert L.main(["--out", str(tmp_path / "y.json.gz")]) == 2
    assert not (tmp_path / "y.json.gz").exists()


def test_seed_label_gets_the_gate_score_of_its_time(store):
    from datetime import UTC, datetime, timedelta

    t0 = datetime(2026, 11, 1, tzinfo=UTC)
    p1 = parse_profile("## Interests\n- first interests zqxone\n")
    p2 = parse_profile("## Interests\n- second interests zqxtwo\n")
    store.save_profile_version(p1, ts=t0.isoformat())
    store.save_profile_version(p2, ts=(t0 + timedelta(days=5)).isoformat())
    for day, prof, score in ((0, p1, 0.10), (6, p2, 0.40)):
        cid = store.start_compute(
            CUR, trigger="cli", profile_hash=prof.hash, ts=t0 + timedelta(days=day)
        )
        store.set_gate(cid, mode="interest", score=score, interest="x", rep="e5-small-qp")
        store.finish_compute(cid, pages_fetched=1)
    store.add_label(CUR, "bad", kind="seed", ts=(t0 + timedelta(days=1)).isoformat())
    store.add_label(CUR, "good", kind="seed", ts=(t0 + timedelta(days=7)).isoformat())
    first, second = L.build(store)["labels"]["seed"]
    assert (first["answer"], first["gate_score"], first["profile_version"]) == ("no", 0.10, 1)
    assert (second["answer"], second["gate_score"], second["profile_version"]) == ("yes", 0.40, 2)
