import numpy as np
import pandas as pd
import pytest

from src.draft import potential, second_contract as sc
from src.draft.protect import score
from src.ingest.contracts import CURRENT, OUT
from src.models import price

POOL = pd.read_parquet(OUT / "protection.parquet")
H = pd.read_parquet(OUT / "worth_history.parquet")
X = pd.read_parquet(OUT / "rookie_stats.parquet")
SECOND = pd.read_parquet(OUT / "second_contracts.parquet").set_index("player_id")
EX = sc.examples(X, SECOND)


def test_history_has_one_row_per_player_and_season():
    assert not H.duplicated(["player_id", "season"]).any() and H.worth.notna().all()
    assert H.season.max() < CURRENT


def test_growth_pairs_only_use_known_outcomes():
    p = potential.pairs(H, 2020)
    assert (p.season + p.ahead).max() == 2020


def test_a_player_who_leaves_the_league_is_worth_nothing():
    h = pd.DataFrame({"player_id": [1, 1, 2], "season": [2018, 2019, 2018], "worth": [0.1, 0.2, 0.3]})
    p = potential.pairs(h, 2019).set_index(["player_id", "season", "ahead"]).later
    assert p[1, 2018, 1] == 0.2 and p[2, 2018, 1] == 0


def test_past_worth_never_looks_ahead():
    cut = potential.add_past_worth(H[H.season <= 2020])
    full = potential.add_past_worth(H)
    full = full[full.season <= 2020].reset_index(drop=True)
    for c in ("worth_before", "up_worth", "best_worth"):
        pd.testing.assert_series_equal(cut[c], full[c])


def test_no_nba_results_from_the_college_file():
    cols = pd.read_parquet(OUT / "prospects.parquet").columns
    assert not [c for c in cols if "nba" in c or "war" in c or "rapm" in c]


def test_second_contract_is_signed_after_the_stats():
    assert (EX.season.map(potential.PLAYOFF_END).where(EX.season < 2026, pd.Timestamp("2026-06-22")) < EX.settled).all()
    assert not EX.duplicated(["player_id", "season"]).any()
    assert EX.season.sub(EX["first"]).between(0, 3).all()


def test_busts_are_counted():
    assert (SECOND.second == 0).sum() >= 40 and SECOND.second.between(0, 0.5).all()


def test_second_contract_model_uses_no_outcome():
    assert not {"second", "settled", "worth", "first"} & set(sc.RIDGE + sc.TREES)


def test_option_upside_only_uses_earlier_contracts(monkeypatch):
    seen = []

    def spy(x):
        seen.append(x.settled.max())
        return lambda z: np.zeros(len(z))

    monkeypatch.setattr(sc, "fit", spy)
    o = pd.read_parquet(OUT / "option_prices.parquet")
    out = sc.at_decisions(X, o)
    first = o[o.rookie_scale].groupby(o.decision_date.dt.year).decision_date.min()
    assert out[o.rookie_scale].notna().all() and out[~o.rookie_scale].isna().all()
    assert len(seen) == len(first)
    assert seen == sorted(seen) and all(a < b for a, b in zip(seen, first))


def test_option_growth_only_uses_earlier_deals_and_seasons(monkeypatch):
    o = pd.read_parquet(OUT / "option_prices.parquet")
    o = o[o.year.isin([2021, 2024])]
    deals, limits = price.load(), []

    def measure(played, past):
        limits.append(past.signed_date.max())
        return H

    def fit(x):
        limits.append(int((x.season + x.ahead).max()))
        return lambda z: z.worth.to_numpy()

    monkeypatch.setattr(potential, "measure", measure)
    monkeypatch.setattr(potential, "fit_growth", fit)
    potential.growth(None, deals, o)
    for signed, season in zip(limits[::2], limits[1::2]):
        later = o[o.decision_date > potential.PLAYOFF_END[season]]
        assert signed < later.decision_date.min()


def test_upside_is_for_rookie_deals_only():
    assert POOL[POOL.rookie_deal].second.notna().all()
    assert (POOL[~POOL.rookie_deal].upside == 0).all() and POOL[~POOL.rookie_deal].second.isna().all()
    assert (POOL[POOL.rookie_deal].age < 27).all()


def test_upside_raises_the_score_by_its_weight():
    up = POOL.assign(upside=POOL.upside + 0.1)
    gain = score(up, 0.4, 1.1, 0.015, 0.25) - score(POOL, 0.4, 1.1, 0.015, 0.25)
    assert gain.to_numpy() == pytest.approx(0.11)
