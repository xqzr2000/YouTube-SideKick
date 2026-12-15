# Lesson data (real, frozen)

The data behind the models notebook
([`notebooks/YouTube_SideKick_Models_Explained.ipynb`](../../notebooks/YouTube_SideKick_Models_Explained.ipynb)). Each
lesson there teaches one model from scratch, then runs it on what SideKick actually saw and
decided during development. That needs real data, so this folder is the one place in the repo
that holds any. Everything else (`data/sample/`, the tests, the walkthrough's demo) is
synthetic.

`sidekick_real.json.gz` is written by the owner on the development machine:

```bash
just export-lessons --dry-run   # privacy check + summary, writes nothing
just export-lessons             # writes data/lessons/sidekick_real.json.gz
```

It is a one-off snapshot (format 2, exported 2026-12-15). It does not update as SideKick runs.
Video ages are computed on the export date, so a later export differs in those values even
with no new data.

## What's in it

| Key | What | Used by |
| --- | --- | --- |
| `videos` | Public YouTube metadata: title, channel, length, date, category, views, detected language, sponsor share, and `text` (the string SideKick embeds) | every lesson |
| `pools` | The newest ranked compute per current video: each candidate's 31 logged features, v0 score, shown rank, diversity group, hand label, source lists | ranking, evaluation |
| `filters` | Stage A / B / C decisions of those computes: kept, reason **kinds**, numeric features | filters, representations |
| `labels` | Candidate labels (good / meh / bad) and seed labels (yes / partly / no), each seed label with the gate score of its own time and that compute's profile **version number** | thresholds, interest gate |
| `queries` | Search queries built from video titles | topic anchor, Rocchio |
| `timing` | Pages fetched and seconds per finished compute | prediction interval (E3) |
| `relabels` | First label vs blind relabel | Cohen's κ (E5) |

## What's not in it

The export is built from an allowlist, so nothing below can get in:

- the profile file, and every stored version of it: Interests, Rules, Don't-show lines
- which Don't-show or Interests line a score matched, and rule values in filter reasons
  (`keyword:…` becomes `keyword`, `dont_show:…` becomes `dont_show`)
- query text that starts from an Interests line (`interest_x`): the method and result count
  stay, the text is `null`
- label and relabel reasons, 👎 notes, the raw page log, the panel's events

Then a second check searches every field for each of those private strings, and
`just export-lessons` refuses to write the file if it finds one, naming the field. It skips the
public video metadata, the title-based queries and the feature descriptions (code text), and
it accepts a match when the whole field value is YouTube's own words: a diversity group such as
`channel:chemometrics lab` comes from a channel name, and a one-word Interest can be that word.

**What it does make public:** which videos were current videos and what was labeled under
them. The command prints that list before writing, so the owner reads it before committing.
