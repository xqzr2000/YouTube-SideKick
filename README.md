# SideKick — Applied Data Science for Digital Products

**How do we know whether a recommendation helped someone?** SideKick explores that question
through recommendation systems, product analytics and experiment design.

SideKick began with a familiar frustration on YouTube. After watching a university lecture, how could I find the most relevant lectures or courses to continue learning when the recommendation feed was often cluttered with popular content, political commentary, and influencer-promoted videos?

Inspired by Andrej Karpathy's
[HackerTube](https://karpathy.bearblog.dev/hacker-tube/), I started testing whether a short
profile could improve YouTube's list of suggested videos.

The Chrome side panel gave me a working product to study. I recorded 846 judgments about
which videos I wanted to see. In the [ranking experiments](reports/E4-ranker.md), letting
more videos from the same course into the top ten improved the average ranking score
across eight lecture lists. But **would a whole list from one course feel helpful or repetitive?**
Rating each video separately couldn't tell me.

I use YouTube too infrequently to collect enough clicks for a meaningful study, so I ended
personal data collection. The next phase explores what clicks and watch time can tell us
about preferences, and how to test whether a product change improves the experience.

## Project roadmap

| Stage | Question | Status and evidence |
|---|---|---|
| 1. Build and evaluate a recommender | Which videos would I want next? | **Completed.** [YouTube walkthrough](notebooks/YouTube_SideKick_Project_Walkthrough.ipynb) and [offline experiments](reports/README.md). |
| 2. Measure user behavior | If the panel displays the same list twice, how many opportunities to click should we count? | **In progress.** [SQL exercises](notebooks/practice/SideKick_SQL_01.ipynb) use synthetic events. The [analysis](reports/sql/README.md) and diversity experiment design are pending. |
| 3. Test ranking methods across products | How much training data does a learned ranker need to beat a fixed score? | **Planned.** The [benchmark proposal](docs/benchmark-plan.md) starts with news clicks in MIND-small, then short-video watch ratios in KuaiRec. |

**Who did what.** I defined the problem, made the product and evaluation decisions, labeled
the data and ran the original experiments. Claude wrote most of the code. Codex prepared the
SQL exercises and helped draft the benchmark plan and this overview. The [dev log](docs/devlog.md)
records the original work, and the [study log](docs/study-log.md) links techniques to evidence.

## YouTube panel demo

https://github.com/user-attachments/assets/4c383c72-8002-434b-b403-070a67a8c993


### Problem statement

The original YouTube task is to choose ten videos given the current video and a short
profile. The panel runs locally. You can also explore the [notebooks](notebooks/README.md)
without installing the panel or sharing personal data.

The profile is a plain Markdown file, kept private on the user's machine:

```markdown
Interests
- Bayesian statistics
- reinforcement learning
- chemometrics

Rules
- language: en
- min_duration: 3m
- max_duration: 150m

Don't show me
- political commentary and election news
- reaction videos
```

A 👎 on a card in the panel asks for a short note and appends it under "Don't show me", so the
profile grows from use. A click on a card is the only positive signal.

The constraints I chose:

- **Filter first, then rank.** Start from YouTube's own up-next list, remove what I don't want,
  and search only to fill the gaps.
- **Everything runs locally on a CPU,** with no GPU. No paid APIs, no LLM calls, no YouTube API
  key. Every model is a small, classical one I can inspect.
- **One compute takes at most about 90 seconds,** and runs only when the panel opens or I ask
  for a new list.
- **Prioritize my stated preferences.** View counts are a deliberately weak feature.
- **Every decision is logged,** so each filter and ranking choice can be labeled and evaluated
  offline.


## Quick start

The [project walkthrough](notebooks/YouTube_SideKick_Project_Walkthrough.ipynb)
([open in Colab](https://colab.research.google.com/github/xqzr2000/YouTube-SideKick/blob/main/notebooks/YouTube_SideKick_Project_Walkthrough.ipynb))
runs the real pipeline in the browser on an invented set of videos.
The [models notebook](notebooks/YouTube_SideKick_Models_Explained.ipynb)
([open in Colab](https://colab.research.google.com/github/xqzr2000/YouTube-SideKick/blob/main/notebooks/YouTube_SideKick_Models_Explained.ipynb))
explains every model below from scratch and runs it on the real development data.

For SQL practice, [open the click-rate exercise in Colab](https://colab.research.google.com/github/xqzr2000/YouTube-SideKick/blob/main/notebooks/practice/SideKick_SQL_01.ipynb).
It includes a synthetic SQLite database with missing events and repeated presentations.

**Locally** (Linux, or WSL2 on Windows; needs [uv](https://docs.astral.sh/uv/) and
[just](https://just.systems/)):

```bash
git clone https://github.com/xqzr2000/YouTube-SideKick.git
cd YouTube-SideKick
just sync && just test     # install dependencies and run the tests
just init                  # create ~/.sidekick/ with a starter profile.md (never overwrites)
just models                # one-time downloads: fastText language ID, multilingual-e5-small, spaCy
just recommend <video-id>  # one full compute; prints SideKick's top 10
just dev                   # start the backend for the side panel on port 8000
```

Then open `http://localhost:8000/health` in Chrome. To build and load the extension
(`just ext-install`, `just ext-win`), see section 7 of the
[WSL2 setup](docs/setup-windows-wsl2.md#7-the-chrome-extension-sidekicks-selection-m5).
On a YouTube watch page, right-click and choose **SideKick's Selection** (or click the toolbar
icon) to open the panel.

Full setup: [Windows 11 + Chrome + WSL2](docs/setup-windows-wsl2.md) (the development machine)
or [ChromeOS + Crostini](docs/setup-chromeos.md) (paused since 2026-11-12).


## Data pipeline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/pipeline-dark.svg">
  <img src="docs/img/pipeline-light.svg" width="100%" alt="One compute in five steps, as medians over 37 real computes: collect 33 videos from the up-next lists and one search; hard filters leave 30; enrichment leaves 30; soft filters leave 28; the v0 score ranks them and 10 are shown.">
</picture>

Most videos survive the filters: the filters remove the few I clearly don't want, and the
ranker does most of the choosing, 10 out of about 28.

<details>
<summary><b>Stage by stage</b></summary>

| Step | What happens | Details |
|---|---|---|
| 1. Collect | The current video's watch page (signed out) gives its metadata and YouTube's up-next list; the panel adds the signed-in up-next list from your tab. Round 1 always runs one search: the topic query, plus an Interests query when the interest gate is on. | Pages are parsed from the JSON embedded in them, not from the HTML layout. The interest gate (e5) and the topic anchor (spaCy) are set here. |
| 2. Hard filters (Stage A) | Drops Shorts, live streams, videos too short or too long, titles mostly in a non-Latin script (when your profile's languages use Latin script), excluded channels and keywords, and videos you 👎'd. | Cheap fields only. A dropped video keeps all its reasons. |
| 3. Enrich (Stage B) | The best 25 by a cheap pre-score (topic, recurrence, list position) get their watch page, SponsorBlock data and a language check on title + description. | Enrichment is the slow step (about 2.7 s per uncached page); the rest pass through unenriched. Budget fitted from logged times ([E3](reports/E3-timing.md)). |
| 4. Soft filters (Stage C) | Drops videos too close to a Don't-show line or to a 👎'd video, and clickbait titles or promo descriptions. | Thresholds set from labels, precision first. |
| 5. Rank | The v0 score orders all survivors; the top 10 become cards. | Shown lists, clicks and 👎 (with a note) come back as events. |
| Search again (rounds 2-3) | Only when fewer than 10 videos survive and the compute is under 60 s: an expanded query and the up-next lists of the best survivors. | Never needed so far: round 1 always left more than 10. |

Every query, candidate, filter decision (with its reasons and scores) and shown list goes to
SQLite. Raw pages are kept for 90 days, so the pipeline can be replayed when the parser or a
feature changes. The numbers in the diagram come from `scripts/pipeline_funnel.py`, and
`scripts/make_pipeline_svg.py` draws it.

</details>


## Machine learning models

All models run on a CPU and are downloaded once into `~/.sidekick/models/` (`just models`). Each one is
built from scratch on a small example, checked against the library, and run on the real
development data in the [models notebook](notebooks/YouTube_SideKick_Models_Explained.ipynb).

| Model | What it does in SideKick | Code |
|---|---|---|
| fastText `lid.176.ftz` | Language of title + description (Stage B) | [`features/lang.py`](src/sidekick/features/lang.py) |
| `multilingual-e5-small` (int8 ONNX via fastembed) | Sentence embeddings: interest gate, Don't-show lines, 👎'd videos, similarity to the current video, English searches for non-English videos | [`embed/e5.py`](src/sidekick/embed/e5.py) |
| TF-IDF and LSA (scikit-learn) | Baselines for e5, fitted on my own logged videos; fallback when e5 isn't downloaded | [`embed/tfidf.py`](src/sidekick/embed/tfidf.py) |
| spaCy `en_core_web_sm` | Named entities and noun phrases for the topic anchor and its search query | [`topic/nlp.py`](src/sidekick/topic/nlp.py) |
| Hand-built text scores | Clickbait score for titles, promo score for descriptions | [`features/text_signals.py`](src/sidekick/features/text_signals.py) |
| Rocchio expansion | Pseudo-relevance feedback for the round 2-3 search query | [`recommend/queries.py`](src/sidekick/recommend/queries.py) |
| v0 score (shipped) | Hand-weighted sum of topic match, similarity to the current video, interest match, recurrence, same channel, persistence and views | [`recommend/score.py`](src/sidekick/recommend/score.py) |
| Logistic regression, LightGBM lambdarank | Learned rankers, trained and tested by leaving one current video out | [`rank/learn.py`](src/sidekick/rank/learn.py) |
| MMR with group caps | Diversity re-ranking | [`recommend/diversity.py`](src/sidekick/recommend/diversity.py) |

What the evaluations found:

- **e5 didn't clearly beat TF-IDF** for similarity to the current video: all representations
  scored AUC 0.75-0.78, because good next videos usually share course codes and lecturer names
  ([E1](reports/E1-representations.md)).
- **SideKick vs YouTube:** on 7 current videos, 66 % of SideKick's top 10 were labeled good,
  against 49 % of YouTube's first 10 up-next ([E4 part 1](reports/E4-ranker.md)).
- **Removing diversity caps improved the offline score.** On 19 fully labeled pools
  (560 labels), plain v0 scored 0.916 NDCG@10 against 0.814 with the M5 caps.
  SideKick now uses plain v0 without caps or MMR ([E4 addendum](reports/E4-ranker.md)).
- **The learned models showed no clear improvement.** On the later 20-pool snapshot, v0
  scored 0.905, linear LambdaRank 0.919 and LightGBM 0.906. Both paired 95% intervals
  for improvement included zero ([models notebook](notebooks/YouTube_SideKick_Models_Explained.ipynb)).
  The two evaluations used different sets of pools.

Each technique, with its evidence and where the code is: [study log](docs/study-log.md).


## Data labeling, and marimo on the phone

This is the part of data science that rarely makes it into a demo, and every model depends on
it. Each result above is measured against answers I gave by hand, and a learned ranker can only
be as good as the labels it trains on. So I treated labeling as real work: its own tool, design
decisions tied to the metric, and checks on the labels themselves.

**The labels.** 846 answers between 2026-11-04 and 2026-11-27, over the candidate pools of 22
current videos. Each one answers a single question: *while watching this video, would I want
that one shown next?* The answers are good, meh or bad (389 / 203 / 254), which count 2, 1 and 0
in NDCG@10.

**The app** is a marimo notebook ([`marimo/05_labeling.py`](marimo/05_labeling.py),
`just label-app`). Its design follows from how the labels are used:

- It finishes one current video's **whole candidate pool** before moving on, because a new
  ranker can move any candidate into its top 10, and an unlabeled video there is a hole in the
  metric.
- It works **blind**: each pool is shuffled once, and scores and ranks are hidden, so I can't
  tell what SideKick showed.
- It **checks itself**: a relabel queue asked 50 early questions again, blind, 39 days later.
  They agreed 68 % of the time (Cohen's κ 0.46), with no sign of drift; "meh" was the noisy
  answer ([E5](reports/E5-drift.md)).

**On the phone.** `just label-app-lan` serves the same app, password-protected, to devices on
the home network, and every answer goes into the one database on the PC
([WSL2 guide §8](docs/setup-windows-wsl2.md#8-label-from-another-device-on-your-network-the-chromebook)).
With one tap per answer, labeling stopped being a desk job: a few minutes on the couch, in bed
or between other things. A typical session lasted about 4 minutes (28 answers), at a median of
5 seconds per answer. 644 of the 846 labels came through the app.

<p align="center">
  <img src="docs/img/labeling-phone.png" width="280" alt="The labeling app on a phone: while watching a video, 'Would you want this shown next?', with one-tap buttons good, meh, bad and skip, and an undo button. Synthetic sample data.">
  <br><sub>The labeling app at iPhone size, on the synthetic sample.</sub>
</p>

### Build your own labeling app with marimo

Almost every data science project needs labels, and a small app of your own is often the
fastest way to get them. A marimo notebook is a plain Python file that also runs as a web app.
It is reactive: when a value changes, every cell that uses it runs again. A labeling app needs
five small parts:

1. **Data:** your items, in one fixed shuffled order.
2. **Storage:** an append-only SQLite table, one row per answer.
3. **State:** a counter (`mo.state`) that means "something changed, look again".
4. **Queue:** a cell that reads the counter, so it re-reads the table and picks the next
   unlabeled item.
5. **Screen and action:** show the item with answer buttons; saving an answer bumps the
   counter, and the next item appears.

Parts 3-5, condensed from [`marimo/examples/mini_labeler.py`](marimo/examples/mini_labeler.py)
(147 lines, no SideKick code):

```python
@app.cell
def _(mo):
    get_tick, set_tick = mo.state(0)  # "something changed, look again"
    return get_tick, set_tick


@app.cell
def _(ORDER, get_tick, labeled_ids):
    get_tick()  # reading the tick makes this cell rerun when it changes
    done = labeled_ids()
    queue = [i for i in ORDER if i not in done]
    item = queue[0] if queue else None
    return item, queue


@app.cell
def _(form, item, save, set_tick):
    if form is not None and form.value and form.value["label"]:
        save(item, form.value["label"], form.value["reason"])
        set_tick(lambda t: t + 1)  # the queue cell reruns: next item
```

Try it from a clone:

```bash
uv sync --group nb
uv run --group nb marimo edit marimo/examples/mini_labeler.py   # open it as a notebook and change it
uv run --group nb marimo run marimo/examples/mini_labeler.py    # use it as an app: http://localhost:2718
```

Answers go to `labels.db` in the current folder (set `MINI_LABELS_DB` to change it). To label
from a phone, serve it with `--host 0.0.0.0 --token-password <a password>`; in WSL2, first set
up the networking in [§8 of the WSL2 guide](docs/setup-windows-wsl2.md#8-label-from-another-device-on-your-network-the-chromebook).
The [labeling app guide](docs/labeling-app-guide.md) goes further: designing the question,
blind queues, [one tap per answer for phones](docs/labeling-app-guide.md#form--save-or-one-tap-per-answer),
testing the app, checking label quality, and exercises.

**The same pattern in a second domain.** My job-search project,
[Scout](https://github.com/xqzr2000/russells-scout), labels job postings yes / maybe / no on a
phone with the same approach: a marimo app over the project's own database
([`notebooks/label_app.py`](https://github.com/xqzr2000/russells-scout/blob/main/notebooks/label_app.py),
started by `ops/label-app.sh`). In both projects the code is public and the data is not: the
postings stay on Scout's machine, and screenshots and demos use synthetic data.


## Scraping disclaimer

SideKick fetches public YouTube pages, signed out, for personal, low-volume use: a 1-2 s
random delay between requests, a cap of 60 pages per compute, and no bulk crawling. It uses no
API key. The extension also reads the up-next list from your own open, signed-in YouTube tab;
that list goes only to the SideKick backend you run. Scraping YouTube may violate its Terms of
Service, which is a gray area; use it at your own risk.

SideKick also calls [SponsorBlock](https://sponsor.ajay.app/)'s public API (no account) for
community-marked sponsor segments. It asks by a 4-character hash prefix of the video id, so
SponsorBlock never learns which exact video was looked up.

## Privacy

Your profile, database, raw logs and downloaded models live in a private folder
(`~/.sidekick/`, override with `SIDEKICK_HOME`) and are never part of this repo.
`data/sample/` holds synthetic data only. The one exception is [`data/lessons/`](data/lessons/):
a frozen, allowlisted export of real pools, labels and filter decisions for the models notebook,
with no profile text and no notes, written only after an automatic privacy check
(`just export-lessons`).

## License

MIT
