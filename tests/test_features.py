import numpy as np
import pandas as pd
import pytest

from src.features.build import PLAYOFF_END, REG_END, build, feature_columns, last_season, load_sources
from src.ingest.contracts import OUT, season_of

F = pd.read_parquet(OUT / "features.parquet")
C = pd.read_parquet(OUT / "contracts.parquet")
BY_SEASON = ["totals", "stints", "playtype", "payroll"]


@pytest.fixture(scope="module")
def src():
    return load_sources()


def without_future(src, day, extension):
    """The sources as they stood the day before `day`. Written apart from the builder on purpose."""
    s = dict(src)
    done = list(range(1980, 2014)) + [y for y, end in REG_END.items() if end < day]
    for k in BY_SEASON:
        s[k] = s[k][s[k].season.isin(done)]
    s["playoffs"] = s["playoffs"][s["playoffs"].season.isin([y for y, end in PLAYOFF_END.items() if end < day])]
    for k in ("waivers", "injuries"):
        s[k] = s[k][s[k].date < day]
    # Pay for the season under way is known only to a player already under contract.
    s["salary"] = s["salary"][s["salary"].season <= season_of(day) - (0 if extension else 1)]
    s["cap"] = s["cap"][s["cap"].season <= season_of(day)]
    return s


def sample_days():
    d = C[["signed_date"]].assign(ext=C.deal_type.str.endswith("extension"), y=C.signed_date.dt.year, summer=C.signed_date.dt.month.between(6, 10))
    return d.groupby(["ext", "y", "summer"]).signed_date.agg(lambda x: x.sort_values().iloc[len(x) // 2]).reset_index()[["signed_date", "ext"]].itertuples(index=False)


def test_removing_the_future_changes_nothing(src):
    checked = 0
    for day, ext in sample_days():
        rows = C[(C.signed_date == day) & (C.deal_type.str.endswith("extension") == ext)]
        got = build(rows, without_future(src, day, ext)).reset_index(drop=True)
        want = F.set_index("contract_id").loc[rows.contract_id].reset_index()[got.columns]
        pd.testing.assert_frame_equal(got, want, check_dtype=False, obj=f"features signed {day.date()}")
        checked += len(rows)
    assert checked > 100


def test_the_leak_check_can_fail(src):
    """Guards the test above: removing a season the features do use must change them."""
    day = pd.Timestamp("2022-07-06")
    rows = C[C.signed_date == day]
    s = dict(src)
    s["totals"] = s["totals"][s["totals"].season != last_season(day)]
    got = build(rows, s)
    assert got.pts36_lag1.isna().all() and F[F.contract_id.isin(rows.contract_id)].pts36_lag1.notna().any()


def test_no_season_is_used_before_it_ends():
    assert (F.last_season.map(REG_END) < F.signed_date).all()
    early = F.signed_date <= F.last_season.map(PLAYOFF_END)
    assert F[early].playoff_minutes_lag1.isna().all()


def test_the_deal_being_predicted_is_not_a_feature():
    cols = set(feature_columns(optional=True))
    assert cols <= set(F.columns) and len(cols) == len(feature_columns(optional=True))
    banned = {"aav", "aav_cap_pct", "aav_pct_cap_at_signing", "years", "option", "signed_total", "total_value_seen", "first_salary",
              "first_cap_hit", "terms_status", "seasons_seen", "is_max", "is_min", "is_capped_extension", "cap_at_signing",
              "contract_id", "player_id", "signed_date", "last_season"}
    assert not cols & banned


def test_one_row_per_contract():
    assert F.contract_id.is_unique and set(F.contract_id) == set(C.contract_id)


def test_missing_is_not_zero():
    assert (F.injury_missing == 1).eq(F.injury_days_3y.isna()).all()
    assert (F.prev_salary_missing == 1).eq(F.prev_salary_cap_pct.isna()).all()
    assert F[F.signed_date > "2025-04-01"].injury_missing.all()
    sat_out = F[F.minutes_lag1 == 0]
    assert len(sat_out) and sat_out.pts36_lag1.isna().all()


def test_values_are_possible():
    lim = {"age": (18, 45), "height_in": (66, 90), "team_win_pct": (0.08, 0.92), "team_payroll_cap_pct": (0.6, 2.0), "team_age": (21, 34),
           "prev_salary_cap_pct": (0, 0.45), "injury_days_3y": (0, 1100), "position": (1, 5), "draft_pick": (1, 60), "nba_seasons": (0, 23)}
    for k in (1, 2, 3):
        lim.update({f"minutes_lag{k}": (0, 3300), f"games_share_lag{k}": (0, 1), f"ts_pct_lag{k}": (0, 1.0), f"pts36_lag{k}": (0, 45),
                    f"playoff_minutes_lag{k}": (0, 1200)})
    for c, (lo, hi) in lim.items():
        v = F[c].dropna()
        assert v.between(lo, hi).all(), (c, v.min(), v.max())
    assert np.isfinite(F[feature_columns()].astype(float).fillna(0)).all().all()


def test_namesake_profiles_are_rejected(src):
    bad = src["profile"][src["profile"].profile_rejected]
    ages = F.merge(C[["contract_id", "player"]], on="contract_id").set_index("player").age
    assert 36 < ages["Joe Johnson"].max() < 41 and ages["Juwan Morgan"].max() < 27
    assert 0 < len(bad) < 20


def test_team_records_match_real_results(src):
    from src.features.build import SITE, team_seasons
    r = pd.read_csv(SITE / "record.csv")  # every 2023-24 game
    home = r.HomePoints > r.AwayPoints
    won = pd.concat([home.groupby(r.HomeTeamAbbreviation).sum(), (~home).groupby(r.AwayTeamAbbreviation).sum()]).groupby(level=0).sum() / 82
    est = team_seasons(src)[0].xs(2024, level="season").team_win_pct
    gap = (won - est).abs()
    assert gap.notna().all() and gap.mean() < 0.02 and gap.max() < 0.07


def test_every_season_is_complete(src):
    """Catches a source that stopped part way through a season, as Fanspo did in 2025-26."""
    games = {2020: 1059, 2021: 1080}
    minutes = src["totals"].groupby("season").MIN.sum()
    for y in PLAYOFF_END:  # finished seasons only
        assert minutes[y] / (games.get(y, 1230) * 480) == pytest.approx(1, abs=0.02), y


def test_injury_days_skip_the_summer():
    from src.features.build import injury_features
    log = {1: pd.DataFrame({"date": pd.to_datetime(["2022-04-26", "2022-11-06"]), "out": [True, False], "injury": [True, False]})}
    assert injury_features(log, 1, pd.Timestamp("2023-07-07"))[:2] == (1, (PLAYOFF_END[2022] - pd.Timestamp("2022-04-26")).days)


def test_extensions_know_the_running_salary():
    ext = F[F.contract_id.str.endswith("extension")]
    assert ext.prev_salary_missing.mean() < 0.01
