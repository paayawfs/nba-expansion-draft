import numpy as np
import pandas as pd

from src.draft import injury
from src.draft.potential import NO_SALARY
from src.ingest.contracts import OUT

POOL = pd.read_parquet(OUT / "protection.parquet")


def row(age=25, last=0.05, before=0.8, earlier=0.9, minutes=2000):
    return {"age": age, "games_share_lag1": last, "games_share_lag2": before, "games_share_lag3": earlier, "minutes_lag2": minutes, "minutes_lag3": minutes}


def test_only_regulars_who_missed_most_of_the_season():
    f = pd.DataFrame([row(), row(before=0.4), row(last=0.7), row(minutes=600), row(before=0.4, earlier=0.3)])
    assert injury.seasons_back(f, {"missed": 0.35, "healthy": 0.5, "minutes": 1500}).tolist() == [1, 2, 0, 0, 0]


def test_recovery_fades_smoothly_with_age():
    r = injury.recovery(range(20, 41), injury.learned()["line"])
    assert (np.diff(r) <= 0).all() and r[0] > 0.8 and r[-1] == 0 and np.abs(np.diff(r)).max() < 0.2


def test_production_salary_ignores_previous_pay():
    assert not [c for c in NO_SALARY if "salary" in c]


def test_rule_changes_only_hurt_players():
    same = POOL.price == POOL.price_before_injury_rule
    assert same[~POOL.hurt].all() and POOL.hurt.sum() >= 5


def test_hurt_star_is_priced_near_his_healthy_level():
    p = POOL[POOL.player == "Jalen Williams"].iloc[0]
    assert p.hurt and p.price > p.price_before_injury_rule + 0.05
