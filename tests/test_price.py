import numpy as np
import pytest

from src.features.build import feature_columns
from src.models import price

D = price.load()
FAST = {"linear": {}, "aft": {"max_depth": 2, "eta": 0.1, "rounds": 60, "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 0.3},
        "lgb": {"objective": "l2", "log": False, "num_leaves": 4, "learning_rate": 0.1, "rounds": 60}}


def test_summers_never_overlap():
    assert max(price.TRAIN) < min(price.TUNE) and max(price.TUNE) < min(price.TEST)
    past, new = D[D.summer < min(price.TEST)], D[D.summer.isin(price.TEST)]
    assert past.signed_date.max() < new.signed_date.min()
    assert set(D.summer) == {*price.TRAIN, *price.TUNE, *price.TEST}


def test_tuning_never_sees_the_test_summers(monkeypatch, tmp_path):
    seen = []

    def spy(rows, cols, p, seeds=None):
        seen.append(rows.summer.max())
        return lambda x: (seen.append(x.summer.max()), np.full(len(x), 0.05))[1], []

    monkeypatch.setattr(price, "FIT", {k: spy for k in price.FIT})
    monkeypatch.setattr(price, "CONFIG", tmp_path / "c.yaml")
    price.tune(D, n=2)
    assert max(seen) == max(price.TUNE)


def test_limits_become_ranges():
    lo, hi = price.bounds(D)
    assert (lo[D.floor] == 0).all() and np.isinf(hi[D.ceiling]).all()
    u = D.uncensored.to_numpy()
    assert (lo[u] == hi[u]).all() and not (D.floor & D.ceiling).any()


def test_max_deals_are_not_treated_as_exact_prices():
    """A max deal says "at least this", so the censored model should price those players higher than one told it is exact."""
    past = D[D.summer < 2023]
    exact = past.assign(ceiling=False)
    stars = past[past.ceiling]
    f = lambda rows: price.fit_aft(rows, feature_columns(), FAST["aft"], [0])[0](stars).mean()
    assert f(past) > f(exact)


@pytest.mark.parametrize("kind", ["linear", "aft", "lgb"])
def test_predictions_are_usable(kind):
    past, new = D[D.summer < 2023], D[D.summer == 2023]
    cols = price.LINEAR if kind == "linear" else feature_columns()
    pred = price.FIT[kind](past, cols, FAST[kind], [0])[0](new)
    assert np.isfinite(pred).all() and (pred >= 0).all() and pred.max() < 1


def test_score_ignores_minimum_and_max_deals_in_the_error():
    d = D[D.summer == 2024]
    pred = d.price.where(d.uncensored, 0.9)
    s = price.score(d, pred)
    assert s["mae"] == pytest.approx(0) and s["n_uncensored"] == d.uncensored.sum()
