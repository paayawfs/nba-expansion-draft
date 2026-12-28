"""What was known about a player before his first NBA game: combine measurements and his college record.

Combine: NBA.com through hoopR, collected at github.com/ismayc/nba-season-data (commit b5b96b7).
College box scores and the ESPN to NBA player links: github.com/sportsdataverse/sportsdataverse-data (CC BY 4.0).
The link files also hold NBA results. Those columns are never read here.
"""
import numpy as np
import pandas as pd

from src.ingest.contracts import OUT, RAW

DIR = RAW / "prospects"
BOX = {"minutes": "min", "points": "pts", "rebounds": "reb", "assists": "ast", "steals": "stl", "blocks": "blk", "turnovers": "tov",
       "field_goals_attempted": "fga", "three_point_field_goals_attempted": "fg3a", "three_point_field_goals_made": "fg3m",
       "free_throws_attempted": "fta", "free_throws_made": "ftm"}


def combine():
    c = pd.read_csv(DIR / "combine.csv").sort_values("combine_year").groupby("player_id").last()
    c = c.where(c.wingspan.between(65, 105) | c.wingspan.isna())
    return pd.DataFrame({"wing_minus_height": c.wingspan - c.height_wo_shoes, "standing_reach": c.standing_reach})


def college():
    """Rates from a player's last college season, plus how long he stayed."""
    link = pd.read_parquet(DIR / "mens_college_seasons_to_nba.parquet", columns=["espn_id", "season", "nba_id", "draft_year", "box_bpm"])
    link = link.dropna(subset=["nba_id"]).astype({"nba_id": int, "espn_id": int})
    link = link[~(link.season > link.draft_year)]
    ids = set(link.espn_id)
    games = []
    for f in sorted((DIR / "college").glob("*.parquet")):
        g = pd.read_parquet(f, columns=["athlete_id", "season", *BOX])
        games.append(g[g.athlete_id.isin(ids) & (g.minutes > 0)])
    s = pd.concat(games).rename(columns=BOX).groupby(["athlete_id", "season"])[list(BOX.values())].sum().reset_index()
    d = link.merge(s, left_on=["espn_id", "season"], right_on=["athlete_id", "season"], how="left").sort_values("season")
    years = d.groupby("nba_id").season.nunique()
    d = d[d["min"] >= 100].groupby("nba_id").tail(1).set_index("nba_id")
    out = pd.DataFrame({f"col_{c}40": d[c] / d["min"] * 40 for c in ("pts", "reb", "ast", "stl", "blk", "tov")})
    out["col_ts"] = d.pts / (2 * (d.fga + 0.44 * d.fta)).replace(0, np.nan)
    out["col_fg3a_share"] = d.fg3a / d.fga.replace(0, np.nan)
    out["col_ft"] = (d.ftm + 0.70 * 40) / (d.fta + 40)
    out["col_bpm"], out["col_seasons"] = d.box_bpm, years.reindex(d.index)
    return out


def main():
    p = combine().join(college(), how="outer")
    p.index.name = "player_id"
    assert p.index.is_unique
    p.reset_index().to_parquet(OUT / "prospects.parquet", index=False)
    print("prospects", p.shape, p.notna().sum().to_dict())


if __name__ == "__main__":
    main()
