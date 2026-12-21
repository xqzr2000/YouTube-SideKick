# Notebooks (Colab)

All three notebooks run in Colab without a YouTube account or a private database. The
walkthrough and models notebook install SideKick at pinned commits. The SQL practice
notebook includes its own synthetic SQLite database.

| Notebook | What it is | Open |
|---|---|---|
| [`YouTube_SideKick_Project_Walkthrough.ipynb`](YouTube_SideKick_Project_Walkthrough.ipynb) | The whole project: the problem, the data, one compute end to end on an invented YouTube, the labels and the labeling app, offline evaluation, learned rankers, the log analyses and the telemetry, with the recorded results from the reports | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xqzr2000/YouTube-SideKick/blob/main/notebooks/YouTube_SideKick_Project_Walkthrough.ipynb) |
| [`YouTube_SideKick_Models_Explained.ipynb`](YouTube_SideKick_Models_Explained.ipynb) | Every model SideKick uses, built from scratch on a small example and checked against the real library, then run on real titles, scores and labels, with the decision the data led to: language ID, text signals, thresholds, TF-IDF, LSA, e5 and contrastive learning, the interest gate, NER, key phrases, Rocchio, the v0 score, MMR, logistic regression, RankNet and LambdaRank, and the evaluation methods | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xqzr2000/YouTube-SideKick/blob/main/notebooks/YouTube_SideKick_Models_Explained.ipynb) |
| [SQL practice 01](practice/SideKick_SQL_01.ipynb) | Audit presentations, click attribution and position effects using synthetic events. The exercises are ready. The queries and interpretation are pending. | [Open in Colab](https://colab.research.google.com/github/xqzr2000/YouTube-SideKick/blob/main/notebooks/practice/SideKick_SQL_01.ipynb) |

**Authorship.** Claude wrote the walkthrough and models notebook. I reviewed and edited them.
Codex prepared the SQL practice notebook, including the sample setup and prompts. The
[SQL brief](../reports/sql/README.md) describes the work I plan to do.

The project's own analysis notebooks, which run locally on your private data with
[marimo](https://marimo.io), are in [`../marimo/`](../marimo/).
