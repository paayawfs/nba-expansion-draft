import json

import numpy as np
import pandas as pd
import pytest

from src.draft import pool as dp
from src.draft.protect import protect, season_values, total
from src.ingest.contracts import OUT

R = dp.rules()
POOL = pd.read_parquet(OUT / "protection.parquet")
ALL = pd.read_parquet(OUT / "current_players.parquet")


def test_no_team_protects_too_many():
    assert (POOL.groupby("team").protected.sum() <= R["protected_slots"]).all() and POOL.team.nunique() == 30


def test_every_team_exposes_enough():
    assert ((~POOL.protected).groupby(POOL.team).sum() >= R["min_exposed"]).all()


def test_small_team_still_exposes_someone():
    p = pd.DataFrame({"team": ["AAA"] * 5, "player_id": range(5)})
    assert protect(p, pd.Series(range(5)), {"protected_slots": 8, "min_exposed": 1}).sum() == 4
    assert protect(p, pd.Series(range(5)), {"protected_slots": 2, "min_exposed": 1}).tolist() == [False, False, False, True, True]


def test_no_free_agents_or_two_way_players():
    assert not POOL.status.isin(["UFA", "two-way"]).any()
    assert "Tidjane Salaun" not in set(POOL.player)


def test_rules_file_controls_who_is_eligible():
    assert dp.eligible(ALL, R).sum() == len(POOL)
    assert not (dp.eligible(ALL, {**R, "rfa_eligible": False}) & (ALL.status == "RFA")).any()
    assert (dp.eligible(ALL, {**R, "two_way_eligible": True}) & (ALL.status == "two-way")).any()


def test_each_player_appears_once_with_a_salary_and_price():
    assert POOL.player_id.is_unique
    assert (POOL[f"pct_{dp.FIRST}"] > 0).all() and POOL.price.between(0, 0.6).all()


def player(price, pcts, codes):
    d = {"price": price, "upside": 0.0, "seasons_with_team": 3, **{f"growth_{k}": 0.0 for k in (1, 2, 3, 4)}}
    for i, y in enumerate(dp.YEARS):
        d[f"pct_{y}"], d[f"code_{y}"] = (pcts + [0] * 5)[i], (codes + [None] * 5)[i]
    return next(pd.DataFrame([d]).itertuples())


def test_free_agent_version_adds_one_year_at_current_salary():
    r, f = dp.rules(), pd.read_parquet(OUT / "protection_free_agents.parquet")
    d = pd.read_parquet(OUT / "current_players.parquet")
    fa = f[f.free_agent]
    assert set(fa.player_id) == set(d[d.status == "UFA"].player_id) and set(f[~f.free_agent].player_id) == set(POOL.player_id)
    assert (fa[f"salary_{dp.FIRST}"] == fa.salary_now).all() and (fa.salary_now > 0).all()
    assert (fa[[f"pct_{y}" for y in dp.YEARS if y > dp.FIRST]] == 0).all().all() and (fa.later_value == 0).all()
    assert not f.status.isin(["UFA", "two-way"]).any() and f.player_id.is_unique
    assert (f.groupby("team").protected.sum() <= r["protected_slots"]).all() and ((~f.protected).groupby(f.team).sum() >= r["min_exposed"]).all()


def test_free_agent_version_leaves_everyone_elses_score_alone():
    f = pd.read_parquet(OUT / "protection_free_agents.parquet")
    a, b = POOL.set_index("player_id").score, f[~f.free_agent].set_index("player_id").score
    assert np.allclose(a, b.reindex(a.index))


def test_later_seasons_follow_the_options():
    v = lambda *a: season_values(player(*a), 0.4, 0.015)
    assert len(v(0.05, [0.2, 0.2, 0.2], [])) == 3  # bad money that is guaranteed all counts
    assert len(v(0.05, [0.2, 0.2], [None, "P"])) == 2  # an overpaid player takes his option
    assert len(v(0.30, [0.2, 0.2], [None, "P"])) == 1  # an underpaid one leaves
    assert len(v(0.05, [0.2, 0.2], [None, "T"])) == 1  # a team drops a bad option
    assert len(v(0.30, [0.2, 0.2], [None, "T"])) == 2  # and keeps a good one


def test_investment_rule_forgives_all_but_a_bad_contract():
    pool, rule = pd.DataFrame([player(0.20, [0.21], []), player(0.20, [0.30], [])]), {"salary": 0.05, "seasons": 1, "gap": 0.02}
    plain, kept = total(pool, 0.4, 1, 0.015, 0.25), total(pool, 0.4, 1, 0.015, 0.25, rule=rule)
    assert kept[0] == pytest.approx(0.185) and kept[0] > plain[0]
    assert kept[1] == pytest.approx(plain[1])


def test_investment_rule_is_used_only_if_it_predicts_later_years():
    w = json.loads((OUT / "weights.json").read_text())
    better = w["check"]["with_rule"]["log_loss"] < w["check"]["learned"]["log_loss"]
    assert better or w["rule"] is None


def test_later_seasons_count_less_and_come_from_data():
    v = json.loads((OUT / "later.json").read_text())
    assert v["weights"] == sorted(v["weights"], reverse=True) and all(0 < x < 1 for x in v["weights"])
    assert not {"later_season_weight", "invested_salary", "bad_contract_gap"} & set(R)


def test_a_missed_season_does_not_break_the_run():
    s = pd.DataFrame({"player_id": 1, "season": [2022, 2023, 2024, 2025, 2027], "team": ["SAC", "IND", "IND", "IND", "IND"]})
    assert dp.seasons_with(1, "IND", s) == 4 and dp.seasons_with(1, "SAC", s) == 0


def test_long_bad_deals_score_below_short_ones():
    p = pd.DataFrame([player(0.05, [0.2], []), player(0.05, [0.2, 0.2, 0.2], [])])
    s = total(p, 0.4, 1, 0.015, 0.25)
    assert s[1] < s[0]


def test_option_prices_only_use_earlier_deals(monkeypatch):
    from src.draft import weights
    from src.models import price
    seen = []

    def spy(past, cols, best):
        seen.append(past.signed_date.max())
        return lambda g: (seen.append(g.decision_date.min()), np.full(len(g), 0.05))[1], []

    monkeypatch.setattr(price, "fit_lgb", spy)
    x = pd.read_parquet(OUT / "team_options.parquet")
    monkeypatch.setattr(weights, "build", lambda rows, src: rows[["contract_id", "player_id", "signed_date"]])
    d = weights.decisions(None, price.load())
    assert all(a < b for a, b in zip(seen[::2], seen[1::2])) and len(seen) >= 16
    assert not d.resigned.any() and len(d) < len(x)


def test_fourth_year_counts_only_for_third_year_options():
    from src.draft.weights import season_after
    x = pd.DataFrame({"player_id": [1, 1, 2], "start_season": [2024, 2025, 2024], "rookie_scale": [True, True, False],
                      "price": [0.05, 0.06, 0.05], "growth": [0.02, 0.02, 0.02], "salary_pct": [0.02, 0.03, 0.02]})
    rookies = pd.DataFrame({"player_id": [1], "season": [2023], "seasons_in": [1]})  # entered in 2022, so 2024 is his third year
    out = season_after(x, x, rookies)
    assert out.next_price.tolist() == pytest.approx([0.07, 0, 0]) and out.next_salary.tolist() == pytest.approx([0.03, 0, 0])


def test_learning_counts_a_later_season_as_the_score_does():
    from src.draft.weights import charge
    count = json.loads((OUT / "later.json").read_text())["weights"][0]
    x = pd.DataFrame({"price": [0.10], "salary_pct": [0.04], "next_price": [0.12], "next_salary": [0.06], "years_with_team": [2]})
    both, alone = charge(x, None).iloc[0], player(0.10, [0.04, 0.06], [None, "T"])._replace(growth_1=0.02)
    learned = both.price - 0.3 * both.salary_pct
    assert total(pd.DataFrame([alone]), 0.3, 1, 0.0, count)[0] == pytest.approx(learned)


def test_saved_weights_come_from_decisions_with_the_fourth_year():
    from src.draft.weights import charge, fit
    x, w = pd.read_parquet(OUT / "option_prices.parquet"), json.loads((OUT / "weights.json").read_text())
    assert (x.next_salary > 0).sum() > 200
    again = fit(charge(x, w["rule"]), ["price", "salary_pct", "upside", "rookie_scale"])
    assert again["upside"] / again["price"] == pytest.approx(w["gamma"], rel=1e-3)


def test_learning_recovers_a_known_weight():
    from src.draft.weights import fit
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"price": rng.uniform(0, 0.2, 20000), "salary_pct": rng.uniform(0, 0.2, 20000)})
    z = 50 * x.price - 25 * x.salary_pct - 0.5
    x["exercised"] = (rng.uniform(size=len(x)) < 1 / (1 + np.exp(-z))).astype(int)
    w = fit(x, ["price", "salary_pct"])
    assert -w["salary_pct"] / w["price"] == pytest.approx(0.5, abs=0.05)


def test_qualifying_offers():
    cap = {2027: 164961000, 2028: 176000000}
    row = lambda s: pd.Series({"salary_now": s})
    q = lambda s, **k: dp.qualifying_offer(row(s), {"now": 0, "last": 0, "pick": 99, "rookie_deal": False, **k}, cap)
    assert q(5031669, pick=26, rookie_deal=True) == pytest.approx(5031669 * (1.4 + 0.2 * 25 / 29))
    assert q(13585523, pick=3, rookie_deal=True) < q(13585523, pick=3, rookie_deal=True, now=2500)
    assert q(2411090) == pytest.approx(2411090 * 1.35)
