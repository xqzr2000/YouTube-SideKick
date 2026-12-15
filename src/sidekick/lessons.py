"""``just export-lessons``: a frozen, public-safe export of real development data for the models
notebook (``notebooks/YouTube_SideKick_Models_Explained.ipynb``).

The public repo otherwise ships only synthetic data. This export lets each lesson in the
notebook run on what SideKick actually saw and decided, without the private folder. It holds:

- ``videos``: public YouTube metadata for every video below (title, channel, length, date,
  category, views, detected language, sponsor share) and ``text``, the exact string SideKick
  embeds (title, channel, keywords, start of the description).
- ``pools``: the newest ranked compute per current video, the same pools as ``just eval``: each
  candidate's logged features (``sidekick.rank.dataset.FEATURES``), v0 score, shown rank,
  diversity group and hand label (good / meh / bad).
- ``filters``: Stage A / B / C decisions of those computes: kept or not, the **kind** of each
  reason, and an allowlist of numeric features (similarities, clickbait, promo, language).
- ``labels``: every candidate label (current video, video, label, time) and every seed label
  (does the current video match an Interest: yes / partly / no), with the gate score.
- ``queries``: the search queries those computes ran (title-based ones only, see below).
- ``timing``: pages fetched and seconds for every finished compute (experiment E3).
- ``relabels``: first label vs blind relabel pairs (experiment E5, Cohen's κ).

**What is left out, by construction** (an allowlist, not a filter on text): the profile file
and every version of it (Interests, Rules, Don't-show lines), the Don't-show and Interests
line a score matched, rule values in reasons (``keyword:…`` becomes ``keyword``), label and
relabel reasons, 👎 notes, query text built from an Interest line, the raw page log and the
extension's events. A second pass, :func:`private_hits`, then searches every non-video field
of the export for each private string and refuses to write the file if one turns up.

What it does publish: which videos were current videos and what was labeled under them. The
command prints that list so the owner can read it before committing the file.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sidekick.config import Paths, ensure_home
from sidekick.embed.text import video_text
from sidekick.profile import Profile, parse_profile
from sidekick.profile.store import load_profile
from sidekick.rank.dataset import FEATURES, load_pools
from sidekick.store.db import Store

FORMAT_VERSION = 2  # 2: seed labels carry the gate score of their own time
DEFAULT_OUT = Path("data/lessons/sidekick_real.json.gz")

# Reason kinds whose value is a detected language or script code, not profile text.
_KEEP_VALUE = {"lang", "script"}

# Logged stage features that may leave the private folder. Everything else is dropped.
_STAGE_FEATURES = {
    # Stage A
    "duration_s",
    "views",
    "is_short",
    "is_live",
    "is_upcoming",
    "title_script",
    "title_lang",
    "title_lang_conf",
    # Stage B
    "enriched",
    "lang",
    "lang_conf",
    "lang_exempt",
    "sponsor_frac",
    "selfpromo_frac",
    "desc_chars",
    # Stage C
    "rep",
    "dont_show_sim",
    "downvoted_sim",
    "dont_show_sim_decayed",
    "downvoted_sim_decayed",
    "half_life_days",
    "interest_sim",
    "seed_sim",
    "clickbait",
    "clickbait_parts",
    "promo",
    "promo_groups",
    "dont_show_spared",
}
# Stage C context strings are reduced to a yes/no (the string says *why* it is news).
_BOOL_FEATURES = {"news_context": "news", "cand_news": "cand_news"}
# Query methods whose text comes from video titles, not from the profile. ``interest_x`` (and
# the older ``interest``) start with an Interests line, so their text is dropped.
_PUBLIC_QUERY_METHODS = {"topic", "keyphrase", "rocchio", "english", "crosslingual", "manual"}

_VIDEO_FIELDS = ("title", "channel", "duration_s", "category", "lang", "lang_conf", "sponsor_frac")


def _clean(x: Any) -> Any:
    """JSON-safe: NaN and inf become None, nested containers are cleaned too."""
    if isinstance(x, float):
        return None if math.isnan(x) or math.isinf(x) else round(x, 6)
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    return x


def reason_kinds(reason: str | None) -> list[str]:
    """``"keyword:secret;short;lang:de"`` → ``["keyword", "short", "lang:de"]``."""
    out = []
    for part in (reason or "").split(";"):
        part = part.strip()
        if not part:
            continue
        kind, _, value = part.partition(":")
        out.append(f"{kind}:{value}" if kind in _KEEP_VALUE and value else kind)
    return out


def stage_features(feats: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in feats.items() if k in _STAGE_FEATURES}
    for k, name in _BOOL_FEATURES.items():
        if k in feats:
            out[name] = bool(feats[k])
    return out


def public_lists(lists: Iterable[str]) -> list[str]:
    """Where a candidate came from, without query text: ``query:<text>`` → ``query``."""
    return sorted({x.split(":", 1)[0] if x.startswith("query:") else x for x in lists})


def _views(store: Store, video_id: str) -> int | None:
    row = store.conn.execute(
        "SELECT views FROM video_snapshots WHERE video_id = ? AND views IS NOT NULL "
        "ORDER BY ts DESC LIMIT 1",
        (video_id,),
    ).fetchone()
    return int(row[0]) if row else None


def _video(store: Store, video_id: str) -> dict[str, Any] | None:
    v = store.get_video(video_id)
    if not v:
        return None
    out = {k: v.get(k) for k in _VIDEO_FIELDS}
    out["published"] = (v.get("published_at") or "")[:10] or None
    out["views"] = _views(store, video_id)
    out["text"] = video_text(v)
    return out


def _pools(store: Store) -> list[dict[str, Any]]:
    out = []
    for p in load_pools(store, which="newest"):
        mode = store.conn.execute(
            "SELECT mode FROM computes WHERE compute_id = ?", (p.compute_id,)
        ).fetchone()
        out.append(
            {
                "compute_id": p.compute_id,
                "current_video": p.seed_id,
                "ts": p.ts,
                "kind": p.kind,
                "mode": mode[0] if mode else None,
                "rows": [
                    {
                        "video_id": r.video_id,
                        "label": r.label,
                        "v0_score": r.v0_score,
                        "v0_rank": r.v0_rank,
                        "group": r.group,
                        "features": {f: r.features.get(f) for f in FEATURES},
                    }
                    for r in p.rows
                ],
            }
        )
    return out


def _filters(store: Store, compute_ids: list[str]) -> list[dict[str, Any]]:
    out = []
    for cid in compute_ids:
        for vid, stage, kept, reason, feats in store.conn.execute(
            "SELECT video_id, stage, kept, reason, features FROM decisions "
            "WHERE compute_id = ? AND stage IN ('A', 'B', 'C') ORDER BY rowid",
            (cid,),
        ):
            out.append(
                {
                    "compute_id": cid,
                    "video_id": vid,
                    "stage": stage,
                    "kept": bool(kept),
                    "reasons": reason_kinds(reason),
                    "features": stage_features(json.loads(feats or "{}")),
                }
            )
    return out


def _source_lists(store: Store, compute_ids: list[str]) -> dict[str, dict[str, list[str]]]:
    """``{compute_id: {video_id: lists}}`` from the stage R features, without query text."""
    out: dict[str, dict[str, list[str]]] = {}
    for cid in compute_ids:
        for vid, feats in store.conn.execute(
            "SELECT video_id, features FROM decisions WHERE compute_id = ? AND stage = 'R'",
            (cid,),
        ):
            lists = json.loads(feats or "{}").get("lists") or []
            out.setdefault(cid, {})[vid] = public_lists(lists)
    return out


def _profile_versions(store: Store) -> dict[str, int]:
    """``{profile hash: 1, 2, 3, ...}`` in the order the versions were first seen. Only the
    number leaves the private folder, so a reader can tell which scores share a profile."""
    rows = store.conn.execute("SELECT hash FROM profile_versions ORDER BY ts, hash").fetchall()
    return {h: i for i, (h,) in enumerate(rows, 1)}


def _gate_at(store: Store, video_id: str, ts: str) -> tuple | None:
    """The gate score a seed label was answered against: the newest compute of that video at or
    before the label (else the first one after). Interests change over time, so the newest
    compute's score can belong to a later profile than the label."""
    cols = "gate_score, mode, gate_rep, ts, profile_hash"
    base = f"SELECT {cols} FROM computes WHERE current_video_id = ? AND gate_score IS NOT NULL"
    row = store.conn.execute(
        f"{base} AND ts <= ? ORDER BY ts DESC, rowid DESC LIMIT 1", (video_id, ts)
    ).fetchone()
    return (
        tuple(row)
        if row
        else (
            tuple(r)
            if (
                r := store.conn.execute(
                    f"{base} ORDER BY ts, rowid LIMIT 1", (video_id,)
                ).fetchone()
            )
            else None
        )
    )


def _labels(store: Store) -> dict[str, list[dict[str, Any]]]:
    cand = [
        {"current_video": seed, "video_id": vid, "label": lab, "ts": ts}
        for seed, vid, lab, ts in store.conn.execute(
            """SELECT c.current_video_id, l.video_id, l.label, l.ts FROM labels l
               JOIN computes c ON c.compute_id = l.compute_id
               WHERE l.kind = 'candidate' ORDER BY l.ts, l.label_id"""
        )
    ]
    answer = {"good": "yes", "meh": "partly", "bad": "no"}
    versions = _profile_versions(store)
    seeds = []
    for vid, lab, ts in store.conn.execute(
        "SELECT video_id, label, ts FROM labels WHERE kind = 'seed' ORDER BY ts, label_id"
    ):
        gate = _gate_at(store, vid, ts)
        seeds.append(
            {
                "video_id": vid,
                "answer": answer[lab],
                "ts": ts,
                "gate_score": gate[0] if gate else None,
                "mode": gate[1] if gate else None,
                "gate_rep": gate[2] if gate else None,
                "gate_ts": gate[3] if gate else None,
                "profile_version": versions.get(gate[4]) if gate else None,
            }
        )
    return {"candidate": cand, "seed": seeds}


def _queries(store: Store, compute_ids: list[str]) -> list[dict[str, Any]]:
    out = []
    for cid in compute_ids:
        for rnd, text, method, n in store.conn.execute(
            "SELECT round, query_text, method, n_results FROM queries WHERE compute_id = ? "
            "ORDER BY rowid",
            (cid,),
        ):
            public = method in _PUBLIC_QUERY_METHODS
            out.append(
                {
                    "compute_id": cid,
                    "round": rnd,
                    "method": method,
                    "query": text if public else None,
                    "n_results": n,
                }
            )
    return out


def _timing(store: Store) -> list[dict[str, Any]]:
    return [
        {"compute_id": cid, "ts": ts, "trigger": trig, "pages": pages, "seconds": ms / 1000}
        for cid, ts, trig, pages, ms in store.conn.execute(
            """SELECT compute_id, ts, trigger, pages_fetched, duration_ms FROM computes
               WHERE status = 'ok' AND pages_fetched IS NOT NULL AND duration_ms IS NOT NULL
               ORDER BY ts, rowid"""
        )
    ]


def _relabels(store: Store) -> list[dict[str, Any]]:
    rows = store.conn.execute(
        """SELECT c.current_video_id, l.video_id, l.label, l.ts, r.label, r.ts
           FROM relabels r JOIN labels l ON l.label_id = r.label_id
           LEFT JOIN computes c ON c.compute_id = l.compute_id
           ORDER BY r.ts, r.relabel_id"""
    ).fetchall()
    newest: dict[tuple, dict[str, Any]] = {}
    for seed, vid, old, old_ts, new, new_ts in rows:
        newest[(seed, vid, old_ts)] = {
            "current_video": seed,
            "video_id": vid,
            "first": old,
            "first_ts": old_ts,
            "relabel": new,
            "relabel_ts": new_ts,
        }
    return list(newest.values())


def build(store: Store) -> dict[str, Any]:
    """The whole export as a dict (nothing written)."""
    pools = _pools(store)
    cids = [p["compute_id"] for p in pools]
    lists = _source_lists(store, cids)
    for p in pools:
        for r in p["rows"]:
            r["lists"] = lists.get(p["compute_id"], {}).get(r["video_id"], [])
    filters = _filters(store, cids)
    labels = _labels(store)
    relabels = _relabels(store)
    ids: set[str] = set()
    for p in pools:
        ids.add(p["current_video"])
        ids.update(r["video_id"] for r in p["rows"])
    ids.update(f["video_id"] for f in filters)
    ids.update(x["video_id"] for x in labels["seed"])
    for x in labels["candidate"] + relabels:
        ids.update(i for i in (x["current_video"], x["video_id"]) if i)
    videos = {vid: v for vid in sorted(ids) if (v := _video(store, vid)) is not None}
    return _clean(
        {
            "format_version": FORMAT_VERSION,
            "exported": datetime.now(UTC).date().isoformat(),
            "features": FEATURES,
            "videos": videos,
            "pools": pools,
            "filters": filters,
            "labels": labels,
            "queries": _queries(store, cids),
            "timing": _timing(store),
            "relabels": relabels,
        }
    )


# -- privacy check ----------------------------------------------------------------------------


def _profile_strings(p: Profile) -> set[str]:
    r = p.rules
    return {
        *p.interests,
        *(d.text for d in p.dont_show),
        *r.exclude_channels,
        *r.exclude_keywords,
    }


def private_strings(store: Store, profile: Profile | None = None) -> set[str]:
    """Every string that must not appear outside the public video fields of the export: the
    lines of the current profile and of every stored profile version, label and relabel
    reasons, and 👎 notes. Very short strings (under 4 characters) are skipped: they would
    match everywhere and are never a whole profile line."""
    out: set[str] = set()
    if profile is not None:
        out |= _profile_strings(profile)
    for (content,) in store.conn.execute("SELECT content FROM profile_versions"):
        out |= _profile_strings(parse_profile(content))
    for sql in (
        "SELECT reason FROM labels WHERE reason IS NOT NULL",
        "SELECT reason FROM relabels WHERE reason IS NOT NULL",
        "SELECT note FROM feedback WHERE note IS NOT NULL",
    ):
        out |= {row[0] for row in store.conn.execute(sql)}
    return {s.strip().lower() for s in out if s and len(s.strip()) >= 4}


def _strings(obj: Any, path: str = "") -> Iterable[tuple[str, str]]:
    """``(path, text)`` for every string value and dict key in the export."""
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield f"{path}.{k}", str(k)
            yield from _strings(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _strings(v, f"{path}[{i}]")


_GROUP_PREFIX = ("channel:", "person:")


def _public_text(data: dict[str, Any]) -> str:
    """YouTube's own words in the export: titles and channels, casefolded."""
    parts = [
        f"{v.get('title') or ''}\n{v.get('channel') or ''}" for v in data.get("videos", {}).values()
    ]
    return "\n".join(parts).lower()


def private_hits(data: dict[str, Any], secrets: set[str]) -> list[tuple[str, str]]:
    """``(private string, field path)`` for each private string found in the export.

    Skipped, because they hold no profile text by construction: ``videos`` (YouTube's
    metadata), ``queries`` (title-based text only) and ``features`` (the feature descriptions,
    copied from the code). A hit is also allowed when the **whole** field value is YouTube's
    own text, i.e. it appears in some video's title or channel: a diversity group such as
    ``channel:chemometrics lab`` or ``person:Chemometrics`` is built from those, and a one-word
    Interest may well be such a word. Any other hit is a leak."""
    if not secrets:
        return []
    public = _public_text(data)
    hits = []
    for key, value in data.items():
        if key in ("videos", "queries", "features"):
            continue
        for path, text in _strings(value, key):
            low = text.lower()
            found = [s for s in secrets if s in low]
            if not found:
                continue
            bare = low
            for pre in _GROUP_PREFIX:
                if bare.startswith(pre):
                    bare = bare[len(pre) :]
            if bare and bare in public:
                continue
            hits.extend((s, path) for s in found)
    return sorted(set(hits))


def write(data: dict[str, Any], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as f:
        f.write(raw)
    return path.stat().st_size


def load(path: Path | str) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def summary(data: dict[str, Any]) -> list[str]:
    v = data["videos"]
    n_lab = sum(1 for p in data["pools"] for r in p["rows"] if r["label"])
    lines = [
        f"videos {len(v)} · pools {len(data['pools'])} ({n_lab} labeled rows) · "
        f"filter decisions {len(data['filters'])} · candidate labels "
        f"{len(data['labels']['candidate'])} · seed labels {len(data['labels']['seed'])} · "
        f"queries {len(data['queries'])} · timed computes {len(data['timing'])} · "
        f"relabels {len(data['relabels'])}",
        "",
        "Current videos in the export (these become public; read them before committing):",
    ]
    seeds = {p["current_video"] for p in data["pools"]} | {
        s["video_id"] for s in data["labels"]["seed"]
    }
    for vid in sorted(seeds, key=lambda i: (v.get(i) or {}).get("title") or i):
        meta = v.get(vid) or {}
        lines.append(f"  {vid}  {meta.get('title') or '?'}  ({meta.get('channel') or '?'})")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="just export-lessons", description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"default {DEFAULT_OUT}")
    ap.add_argument("--dry-run", action="store_true", help="check and summarize, write nothing")
    args = ap.parse_args(argv)
    paths: Paths = ensure_home()
    if not paths.db.exists():
        print(f"no database at {paths.db}", file=sys.stderr)
        return 1
    profile = load_profile(paths) if paths.profile.exists() else None
    with Store.open(paths) as store:
        data = build(store)
        hits = private_hits(data, private_strings(store, profile))
    if hits:
        print("Refusing to write: private text found in the export:", file=sys.stderr)
        for secret, path in hits[:20]:
            print(f"  - {secret[:60]!r} in {path}", file=sys.stderr)
        if len(hits) > 20:
            print(f"  … and {len(hits) - 20} more", file=sys.stderr)
        return 2
    for line in summary(data):
        print(line)
    if args.dry_run:
        print("\n(dry run: nothing written)")
        return 0
    size = write(data, args.out)
    print(f"\nwrote {args.out} ({size / 1024:.0f} KiB). Privacy check passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
