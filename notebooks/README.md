# Notebooks (Colab)

Notebooks meant to be **read and run in the browser**, with nothing to install: each one
clones SideKick at a pinned commit and installs it in the Colab session. Neither sends a
request to YouTube or reads anything private: the walkthrough runs on invented data, and the
models notebook on a frozen, privacy-checked export of the real development data
([`../data/lessons/`](../data/lessons/)).

| Notebook | What it is | Open |
|---|---|---|
| [`YouTube_SideKick_Project_Walkthrough.ipynb`](YouTube_SideKick_Project_Walkthrough.ipynb) | The whole project: the problem, the data, one compute end to end on an invented YouTube, the labels and the labeling app, offline evaluation, learned rankers, the log analyses and the telemetry, with the recorded results from the reports | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xqzr2000/YouTube-SideKick/blob/main/notebooks/YouTube_SideKick_Project_Walkthrough.ipynb) |
| [`YouTube_SideKick_Models_Explained.ipynb`](YouTube_SideKick_Models_Explained.ipynb) | Every model SideKick uses, built from scratch on a small example and checked against the real library, then run on real titles, scores and labels, with the decision the data led to: language ID, text signals, thresholds, TF-IDF, LSA, e5 and contrastive learning, the interest gate, NER, key phrases, Rocchio, the v0 score, MMR, logistic regression, RankNet and LambdaRank, and the evaluation methods | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xqzr2000/YouTube-SideKick/blob/main/notebooks/YouTube_SideKick_Models_Explained.ipynb) |

**Authorship.** Both notebooks were written by Claude, the AI coding agent that wrote most of
SideKick's code, and reviewed and edited by me. Its "Who did what" section has
the details.

The project's own analysis notebooks, which run locally on your private data with
[marimo](https://marimo.io), are in [`../marimo/`](../marimo/).
