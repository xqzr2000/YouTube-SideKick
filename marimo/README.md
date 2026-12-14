# marimo notebooks

SideKick's working notebooks, as [marimo](https://marimo.io) apps (plain `.py` files). They run
locally on your own data in `~/.sidekick/`, and fall back to the synthetic sample in
`data/sample/` when there is none.

| Notebook | What it shows | Run |
|---|---|---|
| `01_candidates.py` | NB01: what YouTube hands SideKick before filtering (up-next and search pools) | `just nb` |
| `02_filters.py` | NB02: what the filters drop and why | `just nb marimo/02_filters.py` |
| `03_representations.py` | NB03: text representations scored against the labels | `just nb marimo/03_representations.py` |
| `05_labeling.py` | NB05: the labeling app (whole ranked pools, the relabel queue) | `just label-app` |
| `examples/mini_labeler.py` | A ~150-line labeling app with no SideKick code, for the [labeling app guide](../docs/labeling-app-guide.md) | `uv run --group nb marimo edit marimo/examples/mini_labeler.py` |

The Colab walkthrough for readers who don't want to install anything is in
[`../notebooks/`](../notebooks/YouTube_SideKick_Project_Walkthrough.ipynb).
