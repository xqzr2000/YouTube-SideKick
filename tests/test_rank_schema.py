"""The ranking code on a dataset that isn't YouTube: click labels and its own features."""

import random

import numpy as np
import pytest

from sidekick.rank import learn as Ln
from sidekick.rank import metrics as M
from sidekick.rank import rerank as R
from sidekick.rank.dataset import YOUTUBE, Pool, Row, Schema

NEWS = Schema("toy-news", ("title_sim", "noise"), {"click": 1, "no_click": 0})


def news_pools(n=40, size=12, seed=0):
    """Invented news lists: a click is more likely when the title fits the reader's history.
    The fixed score (``v0_score``) only sees noise, so a model that learns should beat it."""
    rnd = random.Random(seed)
    pools = []
    for k in range(n):
        rows = []
        for i in range(size):
            sim, noise = rnd.random(), rnd.random()
            label = "click" if sim + rnd.gauss(0, 0.15) > 0.75 else "no_click"
            feats = {"title_sim": sim, "noise": noise}
            rows.append(Row(f"N{k}-{i}", label, noise, None, feats, schema=NEWS))
        pools.append(Pool(f"imp{k}", f"user{k}", "", f"{k:03d}", "", rows, schema=NEWS))
    return M.evaluable(pools)


def test_gains_and_columns_come_from_the_schema():
    pool = news_pools(1)[0]
    assert {r.gain for r in pool.rows} == {0, 1}
    assert np.array(pool.matrix()).shape == (12, 2)
    assert pool.matrix()[0] == [pool.rows[0].features["title_sim"], pool.rows[0].features["noise"]]
    assert (YOUTUBE.top_gain, NEWS.top_gain) == (2, 1)


def test_precision_counts_clicks():
    rows = [Row("a", "click", 0.9, None, {}, schema=NEWS)]
    rows += [Row("b", "no_click", 0.1, None, {}, schema=NEWS)]
    pool = Pool("c", "u", "", "", "", rows, schema=NEWS)
    assert M.per_pool([pool], M.v0_score) == [{"seed_id": "u", "ndcg": 1.0, "p": 0.5, "bad": 0.5}]
    assert M.random_per_pool([pool], n=5)[0]["p"] == 0.5


@pytest.mark.parametrize("fit", [Ln.fit_logreg, Ln.fit_lgbm])
def test_rankers_train_on_another_dataset(fit):
    pools = news_pools()
    train, test = pools[:-10], pools[-10:]
    model = fit(train)
    assert list(model.importance) == ["title_sim", "noise"]
    assert model.importance["title_sim"] > abs(model.importance["noise"])
    learned = M.per_pool(test, R.picker(model.scorer(), None, caps=False, mmr=False))
    fixed = M.per_pool(test, M.v0_score)
    assert np.mean([r["ndcg"] for r in learned]) > np.mean([r["ndcg"] for r in fixed]) + 0.1
    assert [f for f, *_ in Ln.mean_importance([model.importance])][0] == "title_sim"


def test_feature_auc_uses_the_schema():
    auc = {name: a for name, a, _ in M.feature_auc(news_pools())}
    assert set(auc) == {"title_sim", "noise"}
    assert auc["title_sim"] > 0.9


def test_mixing_datasets_is_an_error():
    youtube = Pool("c", "s", "", "", "", [Row("v", "good", 1.0, None, {})])
    with pytest.raises(ValueError, match="toy-news, youtube"):
        Ln.fit_logreg([*news_pools(2), youtube])
