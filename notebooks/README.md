# Notebooks (Colab)

Notebooks meant to be **read and run in the browser**, with nothing to install: each one
clones SideKick at a pinned commit, installs it in the Colab session and runs on synthetic or
invented data. No private data and no requests to YouTube.

| Notebook | What it is | Open |
|---|---|---|
| [`YouTube_SideKick_Project_Walkthrough.ipynb`](YouTube_SideKick_Project_Walkthrough.ipynb) | The whole project: the problem, the data, one compute end to end on an invented YouTube, the labels and the labeling app, offline evaluation, learned rankers, the log analyses and the telemetry, with the recorded results from the reports | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xqzr2000/YouTube-SideKick/blob/main/notebooks/YouTube_SideKick_Project_Walkthrough.ipynb) |

**Authorship.** The walkthrough was written by Claude, the AI coding agent that wrote most of
SideKick's code, and reviewed and edited by me, the repo owner. Its "Who did what" section has
the details.

The project's own analysis notebooks, which run locally on your private data with
[marimo](https://marimo.io), are in [`../marimo/`](../marimo/).
