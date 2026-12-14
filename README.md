# YouTube-SideKick

A Chrome side-panel extension that cleans up YouTube's recommendations for the video you're watching.

Inspired by Andrej Karpathy's [HackerTube project](https://karpathy.bearblog.dev/hacker-tube/), which replaces YouTube's recommendation feed with videos that Hacker News commenters actually recommended.

https://github.com/user-attachments/assets/4c383c72-8002-434b-b403-070a67a8c993


## Overview

On a YouTube watch page, right-click and choose **"SideKick's Selection"** (or click the toolbar icon) to open the side panel. It shows 10 videos to watch next, picked for the video you're on. A local Python backend (running on Linux) handles the processing.

On the surface, SideKick is a browser extension. At its core, it's a data science project: I'm building a recommendation engine from scratch.

## Status

The extension works end to end. M0–M6 are done, and M7 is in progress.

- **M1–M2:** parsers, polite fetcher, profile, SQLite store, Stage A/B filters, enrichment
  (NB01, NB02).
- **M3:** hand labels, TF-IDF / LSA / e5 text representations, interest gate, Stage C soft
  filters (NB03, [E1](reports/E1-representations.md), [E2](reports/E2-interest-gate.md)).
- **M4:** topic anchor, `just recommend` with backfill rounds, v0 score, MMR with group caps
  ([E3 timing](reports/E3-timing.md)).
- **M5:** backend API and the Chrome extension; English-only rule for non-Latin titles, with
  English and cross-lingual searches for non-English videos.
- **First result ([E4 part 1](reports/E4-ranker.md)):** on 7 seed videos, 66 % of SideKick's
  top 10 were labeled good, against 49 % of YouTube's own first 10 up-next (bad: 14 % vs 31 %).
- **M6:** a labeling app (also for phones), offline evaluation (NDCG@10) and learned
  rankers. The learned rankers didn't beat v0 on held-out videos; dropping the performer cap
  and MMR did (NDCG@10 0.825 → 0.895, bad 15 % → 5 %; [E4 part 2](reports/E4-ranker.md)).
- **M7 so far:**
  - **No caps at all:** the course cap was judged by a rule fixed in advance and dropped
    once 8 lecture pools were labeled. SideKick's top 10 is now plain v0 score order:
    NDCG@10 **0.916** on 19 fully labeled pools (560 labels), against 0.814 with the M5 caps
    ([E4 addendum](reports/E4-ranker.md)).
  - **[E6](reports/E6-persistence.md):** YouTube keeps resurfacing unwanted videos through
    breadth, not stickiness: fresh, popular videos from a few channels, shown under unrelated
    current videos.
  - **[E5 part 1](reports/E5-drift.md):** 50 early labels answered again, blind, after 39
    days: agreement 68 %, κ 0.46, no drift shown. Good and bad answers held; "meh" didn't.

### Roadmap

- **M7, wrap-up:** `just demo`, which reproduces the method from a fresh clone on the
  synthetic sample (not my numbers, which depend on my private labels); a deterministic
  tie-break so a replay reconstructs the order that was shown; a model card; results in this
  README. E5 part 2 (should old 👎 fade?) waits for ≥ 40 👎 over ≥ 28 days.
- **M8a, telemetry:** an event for each list the panel actually shows, with clicks and 👎
  tied to the list and rank they came from, and retry-safe IDs; a SQL report that validates
  the events and reads the usage funnel (opened → shown → clicked → 👎).
- **M8b, an experiment:** does a light diversity rule make the lists better in use? Item
  labels can't measure whether a whole list is too repetitive, so this needs an online test.
  With one user, each panel compute is randomized between two policies, under a brief fixed
  in advance.
- **A case study** of the whole project, written for a product reader.

### How this is built

SideKick is an independent project built with an AI coding agent (Claude). I defined the
problem, made the product and evaluation decisions, built the labeled dataset, ran all
real-data experiments, and reviewed every PR. The agent wrote most of the pipeline and
extension code, and the project walkthrough notebook, which I reviewed and edited. I'm writing
the telemetry SQL report myself. The [dev log](docs/devlog.md)
records who did what, session by session.

See `docs/` for setup:

- [Windows 11 + Chrome + WSL2](docs/setup-windows-wsl2.md) (the development machine)
- [ChromeOS + Chrome + Crostini](docs/setup-chromeos.md) (worked on 2026-11-06; paused since
  2026-11-12)

**Start here:** the [project walkthrough](notebooks/YouTube_SideKick_Project_Walkthrough.ipynb)
([open in Colab](https://colab.research.google.com/github/xqzr2000/YouTube-SideKick/blob/main/notebooks/YouTube_SideKick_Project_Walkthrough.ipynb))
explains the whole project and runs the real pipeline on invented data in the browser.
[`marimo/`](marimo/) holds the working notebooks (marimo apps that run locally on your own
data, including the labeling app).

How it's being built, session by session: [dev log](docs/devlog.md).
The data science used along the way, technique by technique, with the evidence and where the
code is: [study log](docs/study-log.md).

Quick start (inside the Linux environment): `just sync && just test && just dev`, then open
`http://localhost:8000/health` in Chrome.

Useful commands: `just models` (one-time downloads: ~1 MB language ID, ~120 MB
multilingual-e5-small, ~13 MB spaCy `en_core_web_sm`), `just profile` (how your
`profile.md` is read), `just fetch <video-id>` (fetch, run Stage A + B and log one
compute), `just db` (what's in the database), `just label` (hand-label logged videos for the
experiments), `just sim` (what the text representations find similar; `--eval` scores them against your
labels), `just tune` (set the interest-gate and Stage C thresholds from your labels),
`just topic <video-id>` (the topic anchor of a video and how its candidates match it).
`just recommend <video-id>` runs one full compute (filters, a search round, more rounds when
too few videos survive, v0 score) and prints SideKick's top 10 (`--cold` skips the page
cache). `just e3` fits compute time against pages fetched and works out the largest
enrichment budget that stays under 90 s ([E3 report](reports/E3-timing.md)).
`just label --top10` labels SideKick's top 10 and YouTube's first 10 up-next, mixed, and
`just label --stats` then compares their precision@10.
`just label-app` opens the labeling app (M6) at `http://localhost:2718`: it labels each
current video's whole ranked pool, shown or not, with scores and ranks hidden. How it was
designed and built, as a study note: [labeling app guide](docs/labeling-app-guide.md).
`just eval` scores the ranking (NDCG@10, P@10, bad@10) on fully labeled pools against
baselines, with intervals over current videos (M6b); `just eval --learn` adds the learned
rankers and diversity variants on held-out current videos, `just eval --caps` a grid of
diversity-cap sizes (M6c), `just eval --queries` the label quality of past searches.
`just e6` asks why YouTube keeps showing unwanted videos: how sticky they are, how widely
they spread across current videos, which channels, and what happens after a 👎 (M7).
`just telemetry-sample` writes a synthetic database of panel events, with planted problems
to find, for checking SQL before running it on your own database ([event contract](docs/events.md)).
`just e5` compares the relabel queue's answers with the first ones (agreement, Cohen's κ,
drift vs noise) and checks the rule for fading old 👎 ([E5 report](reports/E5-drift.md)).
`just label-app-lan` serves it, password-protected, to other devices on your network (setup:
[WSL2 guide §8](docs/setup-windows-wsl2.md#8-label-from-another-device-on-your-network-the-chromebook)).

**Backend API (M5, for the side panel; `just dev` serves it on port 8000):**
- `POST /computes` starts a compute. Body: `{"video_id", "upnext": [...], "trigger"}`, where
  `upnext` is the signed-in list from the open tab. It returns a job to poll.
- `GET /computes/{job_id}` reports progress steps, then the 10 cards. `GET /computes/latest`
  returns the running or newest job.
- `POST /events` (M8a) records what the panel did: each list it put on screen
  (`slate_rendered`, with its own `exposure_id`), and each click or 👎 with the `exposure_id`
  and rank it came from. A 👎 needs a note, which is appended to `profile.md`. Every event has
  a client-generated id, so a retried request is stored once. See the
  [event contract](docs/events.md).
- `POST /feedback` records a `click` or a `downvote` without an exposure (the M5 call, kept
  for older extension builds).

Computes run one at a time. A request for another video waits in a queue, and a newer request
replaces the waiting one.

**Chrome extension (M5, `extension/`, WXT + TypeScript):** the right-click menu **SideKick's
Selection** (or the toolbar icon) opens a side panel. The panel reads the video and its
signed-in up-next list from the tab, shows progress while the backend computes, then shows 10
cards. A click plays the video in the same tab and recomputes; 👎 asks for a note that goes
into your profile. Each list shown, click and 👎 is sent to the backend as an event; if the
backend is down, clicks and shown lists wait in the extension and are sent when the panel next
opens. To build and load it, see section 7 of
[the WSL2 setup](docs/setup-windows-wsl2.md#7-the-chrome-extension-sidekicks-selection-m5)
(`just ext-install`, `just ext-win`).

## Scraping disclaimer

SideKick fetches public YouTube pages for personal, low-volume use (polite delays, a per-run
page cap, no bulk crawling). It uses no API key. Scraping YouTube may violate its Terms of
Service, which is a gray area; use it at your own risk.

## Privacy

Your profile, database and raw logs live in a private folder (`~/.sidekick/`, override with
`SIDEKICK_HOME`) and are never part of this repo. `data/sample/` holds synthetic data only.

## License

MIT
