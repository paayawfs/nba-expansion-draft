import pandas as pd
import pytest

from src.ingest.contracts import FIRST_SIGNING, KEEP, OUT, ROOT, season_of
from src.ingest.names import build_lookup, norm

T = {n: pd.read_parquet(OUT / f"{n}.parquet") for n in ["contracts", "contract_seasons", "cap", "players", "excluded_signings"]}
C, S = T["contracts"], T["contract_seasons"]


def test_contract_ids_unique():
    assert C.contract_id.is_unique
    assert not S.duplicated(["contract_id", "season"]).any()


def test_each_contract_joins_one_player_and_one_cap_season():
    m = C.merge(T["players"], on="player_id", validate="m:1").merge(
        T["cap"], left_on="start_season", right_on="season", validate="m:1")
    assert len(m) == len(C) and m.salary_cap.notna().all()


def test_only_allowed_deal_types_and_dates():
    assert set(C.deal_type) <= set(KEEP.values())
    assert (C.signed_date >= FIRST_SIGNING).all()


def test_no_player_has_two_deals_paying_the_same_full_season():
    m = S.merge(C[["contract_id", "player_id", "prorated", "start_season", "terms_status"]], on="contract_id")
    m = m[~((m.prorated) & (m.season == m.start_season)) & (m.terms_status != "waived")]
    d = m[m.duplicated(["player_id", "season"], keep=False)]
    assert d.empty, d[["contract_id", "season"]].to_string()


def test_seasons_are_consecutive_and_match_totals():
    g = S.groupby("contract_id")
    a = g.season.agg(["min", "max", "size"]).join(C.set_index("contract_id"))
    assert (a["max"] - a["min"] + 1 == a["size"]).all()
    assert (a["min"] == a.start_season).all() and (a["size"] == a.seasons_seen).all()
    assert (g.salary.sum() - C.set_index("contract_id").total_value_seen).abs().max() < 1


def test_lengths_and_prices_are_possible():
    assert C.seasons_seen.max() <= 5, C[C.seasons_seen > 5][["player", "signed_date"]].to_string()
    assert C[C.years_basis.isna()].years.isna().all()
    assert (C[C.years_basis == "seasons_paid"].terms_status == "complete").all()
    assert (C.years.dropna() <= 6).all() and (C.seasons_seen <= C.years.fillna(9)).all()
    known = C[C.aav_basis != "unknown"]
    assert known.aav_cap_pct.between(0.0075, 0.45).all()
    assert C[C.aav_basis == "unknown"].aav_cap_pct.isna().all()


def test_extensions_start_after_the_signing_season():
    e = C[C.deal_type.str.endswith("extension")]
    assert (e.start_season > e.signed_date.map(season_of)).all()


def test_max_and_min_do_not_overlap():
    assert not (C.is_max & C.is_min).any()


@pytest.mark.parametrize("d,season", [("2020-07-15", 2020), ("2020-11-22", 2021), ("2021-06-30", 2021), ("2021-08-06", 2022)])
def test_season_of(d, season):
    assert season_of(pd.Timestamp(d)) == season


def test_name_matching():
    assert norm("Nikola Jokić") == norm("Nikola Jokic")
    assert norm("Gary Trent Jr.") == norm("Gary Trent") == norm("Gary Trent WAIVED")
    assert build_lookup([("A B", 1), ("A. B", 2)]) == {}


@pytest.mark.parametrize("player_id,signed,start,seasons", [
    (203991, "2021-09-01", 2024, 2),   # Capela: 2023-24 and 2024-25
    (204060, "2019-10-21", 2022, 1),   # Ingles: 2021-22
    (203932, "2024-10-21", 2027, 3),   # Gordon: from 2026-27
    (2544, "2022-08-18", 2024, 1),     # James: opted out after 2023-24
])
def test_known_extension_seasons(player_id, signed, start, seasons):
    r = C[(C.player_id == player_id) & (C.signed_date == signed)].iloc[0]
    assert (r.start_season, r.seasons_seen) == (start, seasons)


def test_known_max_deals_are_flagged():
    for pid, signed in [(203999, "2018-07-09"), (201933, "2017-07-19"), (201142, "2019-07-07")]:
        r = C[(C.player_id == pid) & ((C.signed_date - pd.Timestamp(signed)).abs() <= pd.Timedelta(days=21))]
        assert len(r) == 1 and r.is_max.all(), pid


def deal(name, date):
    r = C[(C.player == name) & ((C.signed_date - pd.Timestamp(date)).abs() <= pd.Timedelta(days=7))]
    assert len(r) == 1, (name, date, len(r))
    return r.iloc[0]


def test_deals_missing_from_the_nba_feed():
    """Terms from press reports. Each was absent, or ran on into another deal."""
    for name, date, team, start, years in (
        ("Jimmy Butler III", "2025-02-06", "GSW", 2026, 2), ("Jimmy Butler III", "2021-08-07", "MIA", 2024, 3),
        ("Dennis Schroder", "2023-07-12", "TOR", 2024, 2), ("Dennis Schroder", "2025-07-07", "SAC", 2026, 3),
        ("Kyle Anderson", "2024-07-06", "MIN", 2025, 3), ("Jonas Valanciunas", "2024-07-06", "NOP", 2025, 3),
        ("James Harden", "2017-07-08", "HOU", 2020, 4),
    ):
        d = deal(name, date)
        assert (d.team, d.start_season, d.years) == (team, start, years), (name, date, d.team, d.start_season, d.years)


def test_signed_prices():
    for name, date, total in (("Bradley Beal", "2022-07-06", 251.0e6), ("Jimmy Butler III", "2021-08-07", 146.4e6), ("Ersan Ilyasova", "2017-07-21", 6.0e6),
                              ("John Wall", "2022-07-08", 13.28e6), ("Cade Cunningham", "2024-07-10", 224.2e6)):
        d = deal(name, date)
        assert abs(d.aav * d.years / total - 1) < 0.01, (name, d.aav, d.years)


def test_awards_after_signing_do_not_raise_the_price():
    r = C[C.raised_after_signing]
    assert {"Ben Simmons", "Luka Doncic", "Evan Mobley"} <= set(r.player)
    assert (r.aav_cap_pct <= 0.2901).all()


def test_cap_known_when_signed():
    p = pd.read_csv(ROOT / "config/cap_projections.csv", parse_dates=["reported"])
    assert p.source.str.startswith("https://").all()
    ext = C[C.deal_type.str.endswith("extension") & C.cap_at_signing.notna()]
    for r in ext.itertuples():
        if season_of(r.signed_date) != r.start_season:
            assert ((p.season == r.start_season) & (p.reported <= r.signed_date) & (p.projected_cap == r.cap_at_signing)).any(), r.contract_id


def test_decisions_are_labelled():
    d = pd.read_parquet(OUT / "decisions_raw.parquet")
    q = d[(d.decision_type == "qualifying_offer") & (d.outcome == "extended")]
    assert not q.text.str.contains("declin", case=False).any()
    assert d.outcome[d.decision_type != "offer_sheet_or_other"].notna().all()
