"""How a player's worth changes over the next one to four years.

Worth is the price model's answer for each player after each season, so every season can be measured the same way, not only
those that ended in a new deal. Previous salary is left out of it, so a big contract does not count as getting better.
A player who is out of the league is worth nothing.
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from src.features.build import PLAYOFF_END, build, feature_columns, last_season, load_sources
from src.ingest.contracts import CURRENT, OUT, RAW, ROOT
from src.models import price

START, LAST, AHEAD = 2014, CURRENT - 1, (1, 2, 3, 4)
NEAR = (1, 2, 3)  # potential is the average change over these years
NO_SALARY = [c for c in feature_columns() if c not in price.PREV_SALARY]
SKILLS = ["usage", "ts", "ft", "fg3", "fg3a36", "rim_share", "ft_rate", "ast_pct", "tov_pct", "oreb_pct", "dreb_pct", "stl36", "blk36",
          "foul36", "drives36", "pull_up_share", "unassisted2", "o_leb", "d_leb", "o_dpm", "d_dpm"]
GROUPS = {
    "basic": ["worth", "worth_before", "age", "pick", "seasons_in", "minutes", "minutes_before", "height_in", "ahead"],
    "skills": SKILLS,
    "improvement": ["up_worth", "up_minutes", "up_usage", "up_ts", "up_o_leb", "up_d_leb"],
    "body": ["weight", "wing_minus_height", "standing_reach", "position"],
    "before the NBA": ["draft_age", "col_pts40", "col_reb40", "col_ast40", "col_stl40", "col_blk40", "col_tov40", "col_ts", "col_fg3a_share",
                       "col_ft", "col_bpm", "col_seasons"],
    "role and health": ["games_share", "games_share_before", "career_minutes", "best_worth", "same_team", "team_win_pct", "team_age",
                        "team_position_minutes"]}
CONFIG = yaml.safe_load((ROOT / "config/potential.yaml").read_text())
COLS = [c for g in CONFIG["groups"] for c in GROUPS[g]]


def skills(paths):
    """Season rates. Free throws and threes are pulled towards the league average when a player took few."""
    use = ["PLAYER_ID", "year", "MIN", "USG_PCT", "TS_PCT", "FTM", "FTA", "FG3M", "FG3A", "FGA", "AtRimFrequency", "FT_RATE", "AST_PCT",
           "TM_TOV_PCT", "OREB_PCT", "DREB_PCT", "STL", "BLK", "PF", "DRIVES", "PULL_UP_FGA", "Assisted2sPct", "O_LEBRON", "D_LEBRON",
           "DARKO_O_DPM", "DARKO_D_DPM", "PLAYER_WEIGHT"]
    t = pd.concat([pd.read_parquet(f).reindex(columns=use) for f in paths], ignore_index=True)
    t[use] = t[use].apply(pd.to_numeric, errors="coerce")
    m, shots = t.MIN.replace(0, np.nan) / 36, t.FGA.replace(0, np.nan)
    return pd.DataFrame({
        "player_id": t.PLAYER_ID.astype(int), "season": t.year.astype(int), "mins": t.MIN, "usage": t.USG_PCT, "ts": t.TS_PCT,
        "ft": (t.FTM.fillna(0) + 0.77 * 50) / (t.FTA.fillna(0) + 50), "fg3": (t.FG3M.fillna(0) + 0.35 * 150) / (t.FG3A.fillna(0) + 150),
        "fg3a36": t.FG3A / m, "rim_share": t.AtRimFrequency, "ft_rate": t.FT_RATE, "ast_pct": t.AST_PCT, "tov_pct": t.TM_TOV_PCT,
        "oreb_pct": t.OREB_PCT, "dreb_pct": t.DREB_PCT, "stl36": t.STL / m, "blk36": t.BLK / m, "foul36": t.PF / m, "drives36": t.DRIVES / m,
        "pull_up_share": t.PULL_UP_FGA / shots, "unassisted2": 1 - t.Assisted2sPct, "o_leb": t.O_LEBRON, "d_leb": t.D_LEBRON,
        "o_dpm": t.DARKO_O_DPM, "d_dpm": t.DARKO_D_DPM, "weight": t.PLAYER_WEIGHT.where(t.PLAYER_WEIGHT > 0)})


def worth_model(deals):
    return price.fit_lgb(deals, NO_SALARY, yaml.safe_load(price.CONFIG.read_text())["lgb"])[0]


def describe(f, profile, season, worth, skill, prospects):
    """What the growth model reads. Undrafted players count as pick 61. `skill` holds season rates up to `season`."""
    pro = profile.reindex(f.player_id)
    out = pd.DataFrame({"player_id": f.player_id.to_numpy(), "season": season, "worth": worth})
    for c, v in {"age": f.age, "height_in": f.height_in, "position": f.position, "minutes": f.minutes_lag1.fillna(0),
                 "minutes_before": f.minutes_lag2.fillna(0), "games_share": f.games_share_lag1.fillna(0),
                 "games_share_before": f.games_share_lag2, "same_team": f.same_team, "team_win_pct": f.team_win_pct, "team_age": f.team_age,
                 "team_position_minutes": f.team_position_minutes}.items():
        out[c] = v.to_numpy()
    out["pick"], out["seasons_in"] = pro.draft_pick.fillna(61).to_numpy(), out.season - pro.entered.to_numpy()
    draft_day = pd.to_datetime(pro.draft_year.map(lambda y: f"{int(y)}-06-25" if pd.notna(y) else None))
    out["draft_age"] = ((draft_day - pro.birth_date).dt.days / 365.25).to_numpy()
    s = skill.sort_values("season").drop_duplicates(["player_id", "season"]).copy()
    s["career_minutes"] = s.groupby("player_id").mins.cumsum()
    before = s[["player_id", "season", "usage", "ts", "o_leb", "d_leb"]].assign(season=s.season + 1)
    # A player who sat the season out keeps the rates from his last one.
    out = pd.merge_asof(out.sort_values("season"), s.drop(columns="mins"), on="season", by="player_id")
    out = out.merge(before, on=["player_id", "season"], how="left", suffixes=("", "_was"), validate="one_to_one")
    for c in ("usage", "ts", "o_leb", "d_leb"):
        out[f"up_{c}"] = out[c] - out.pop(f"{c}_was")
    out["up_minutes"] = (out.minutes - out.minutes_before).where(out.seasons_in > 0)
    return out.merge(prospects, on="player_id", how="left", validate="many_to_one")


def add_past_worth(h):
    """Worth one season earlier and the best so far. Needs every season of a player in one table."""
    h = h.sort_values(["player_id", "season"]).reset_index(drop=True)
    g = h.groupby("player_id")
    h["worth_before"] = g.worth.shift(1).where(g.season.diff() == 1)
    h["up_worth"], h["best_worth"] = h.worth - h.worth_before, g.worth.cummax()
    return h


def entered(profile, totals):
    """First season a player could have played. A first-round pick who sat out up to two years still counts from his draft."""
    first = totals.groupby("player_id").season.min().reindex(profile.index)
    link = pd.read_parquet(RAW / "prospects/nba_players_from_college.parquet", columns=["nba_id", "draft_year"]).dropna()
    drafted = profile.draft_year.fillna(pd.Series(link.draft_year.to_numpy(), link.nba_id.astype(int)).groupby(level=0).first())
    wait = first - (drafted + 1)
    return first.where(~((profile.draft_pick <= 30) & wait.between(1, 2)), drafted + 1).fillna(drafted + 1)


def seasons_played(src):
    """One row for every player and season from 2014 to 2026, including seasons he sat out before returning."""
    src = {**src, "injuries": src["injuries"].iloc[:0]}  # not used, and the log needs season dates before 2014
    tot = src["totals"]
    pro = src["profile"].assign(entered=entered(src["profile"], tot))
    now = pd.read_parquet(RAW / "current/totals_2027.parquet", columns=["PLAYER_ID"]).PLAYER_ID
    last = tot.groupby("player_id").season.max()
    last[last.index.isin(now)] = CURRENT
    team = tot.set_index(["player_id", "season"]).team.to_dict()
    rows = []
    for pid, end in last.items():
        years = range(int(pro.entered[pid]), int(min(end, LAST)) + 1)
        club = next((team[pid, y] for y in years if (pid, y) in team), None)
        for y in years:
            club = team.get((pid, y), club)
            if y >= START and club:
                rows.append((pid, y, club))
    r = pd.DataFrame(rows, columns=["player_id", "season", "team"])
    r["signed_date"] = r.season.map(PLAYOFF_END) + pd.Timedelta(days=1)
    r["start_season"], r["deal_type"], r["acquired_by_team_id"] = r.season + 1, "standard", None
    r["contract_id"] = r.player_id.astype(str) + "_" + r.season.astype(str)
    f = build(r, src)
    skill = skills(sorted((RAW / "year_totals").glob("*.parquet")))
    return f, describe(f, pro, r.season.to_numpy(), np.nan, skill, pd.read_parquet(OUT / "prospects.parquet"))


def measure(played, deals):
    """Put a worth on every season, using a yardstick fitted on these deals."""
    f, h = played
    worth = pd.Series(worth_model(deals)(f), pd.MultiIndex.from_arrays([f.player_id, f.last_season]))
    return add_past_worth(h.assign(worth=worth.reindex(pd.MultiIndex.from_frame(h[["player_id", "season"]])).to_numpy()))


def pairs(h, until):
    """Each season matched with worth 1 to 4 years later, using only outcomes known by `until`."""
    w = h.set_index(["player_id", "season"]).worth
    out = []
    for k in AHEAD:
        x = h[h.season + k <= until].assign(ahead=k)
        x["later"] = w.reindex(pd.MultiIndex.from_arrays([x.player_id, x.season + k])).fillna(0).to_numpy()
        out.append(x)
    return pd.concat(out, ignore_index=True)


def fit_growth(x, p=CONFIG["model"], cols=COLS, seeds=range(5)):
    """Predict the change in worth. Squared error, so the answer is the average outcome, busts included."""
    p = dict(p)
    rounds = p.pop("rounds")
    base = {"objective": "l2", "verbose": -1, "num_threads": 4, "bagging_freq": 1, "bagging_fraction": 0.7, "deterministic": True}
    data = lgb.Dataset(x[cols].astype(float), x.later - x.worth, free_raw_data=False)
    models = [lgb.train({**base, **p, "seed": s}, data, rounds) for s in seeds]
    return lambda z: np.clip(z.worth + np.mean([m.predict(z[cols].astype(float)) for m in models], axis=0), 0, None)


def age_curve(x):
    """Simple rival: the average change at each age."""
    age = lambda z: z.age.round().clip(19, 38)
    c = (x.later - x.worth).groupby([age(x), x.ahead]).mean()
    return lambda z: np.clip(z.worth + c.reindex(pd.MultiIndex.from_arrays([age(z), z.ahead])).fillna(0).to_numpy(), 0, None)


def test(played, deals):
    """Forecast from 2022-2025 with models that saw nothing later, then compare with what happened by 2026."""
    h, out = measure(played, deals[deals.signed_date < "2022-06-01"]), []
    full = [c for g in GROUPS.values() for c in g]
    for season in range(2022, LAST):
        past, new = pairs(h, season), pairs(h, LAST)
        new = new[new.season == season].copy()
        new["no change"], new["average for his age"] = new.worth, age_curve(past)(new)
        new["basic inputs"] = fit_growth(past, cols=GROUPS["basic"])(new)
        new["chosen inputs"], new["every input"] = fit_growth(past)(new), fit_growth(past, cols=full)(new)
        out.append(new)
    return pd.concat(out, ignore_index=True)


def forecast(grow, now):
    """Expected change in worth one to four years ahead, one column each."""
    return pd.DataFrame({f"growth_{k}": grow(now.assign(ahead=k)) - now.worth for k in AHEAD}).set_index(now.player_id)


def growth(played, deals, x):
    """Average change expected over the next three years at each option decision, from what was known before it."""
    end = {**PLAYOFF_END, 2026: pd.Timestamp("2026-06-22")}  # the shared table has a late placeholder; the draft was on June 23
    season = x.decision_date.map(last_season)
    season -= [int(d <= end[s]) for d, s in zip(x.decision_date, season)]  # playoffs still under way
    out = pd.Series(np.nan, x.index)
    for s, g in x.groupby(season):
        h = measure(played, deals[deals.signed_date < g.decision_date.min()])
        h = h[h.season <= s]
        ahead = forecast(fit_growth(pairs(h, s)), h[h.season == s])[[f"growth_{k}" for k in NEAR]].mean(axis=1)
        out[g.index] = ahead.reindex(g.player_id).to_numpy()
    return out


def main():
    played, deals = seasons_played(load_sources()), price.load()
    measure(played, deals).to_parquet(OUT / "worth_history.parquet", index=False)
    test(played, deals).to_parquet(OUT / "growth_test.parquet", index=False)


if __name__ == "__main__":
    main()
