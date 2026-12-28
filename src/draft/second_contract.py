"""What share of the cap a first-round pick gets on his second contract, learned from his stats on the rookie deal.

One row for each season a player finished on his rookie deal, matched with the deal he signed next. Players drafted from 2013
to 2022. A player who got no second contract counts as zero. The answer is the average of a ridge regression and LightGBM.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.draft.potential import AHEAD, SKILLS, fit_growth, forecast, measure, pairs, seasons_played
from src.features.build import PLAYOFF_END, load_sources
from src.ingest.contracts import OUT
from src.models import price

CLASSES = range(2014, 2024)  # first seasons; later classes are still on their rookie deals
MINIMUM = 0.013
RIDGE = ["pts_pg", "reb_pg", "ast_pg", "stl36", "blk36", "ts", "minutes", "age", "log_pick", "usage", "o_dpm", "d_dpm", "o_leb", "d_leb",
         "seasons_in", "best_minutes"]
GROWS = ["pts_pg", "minutes", "age", "o_dpm"]  # these may matter more or less as the deal goes on
TREES = ["age", "pick", "seasons_in", "minutes", "minutes_before", "games_share", "career_minutes", "height_in", "position", "team_win_pct",
         "pts_pg", "reb_pg", "ast_pg", "pts36", "reb36", "ast36", "up_minutes", "up_usage", "up_ts", "up_o_leb", "up_d_leb"] + SKILLS
SETTINGS = {"objective": "l2", "verbose": -1, "num_leaves": 6, "min_data_in_leaf": 20, "learning_rate": 0.03, "feature_fraction": 0.4,
            "bagging_freq": 1, "bagging_fraction": 0.7, "lambda_l2": 5, "num_threads": 4, "deterministic": True}


def outcomes(h, totals):
    """Each first-round pick's second contract: share of the cap, and the day it was settled."""
    p = h.assign(first=h.season - h.seasons_in).groupby("player_id").agg(first=("first", "first"), pick=("pick", "first"))
    p = p[(p.pick <= 30) & p["first"].isin(CLASSES)]
    c = pd.read_parquet(OUT / "contracts.parquet", columns=["player_id", "signed_date", "start_season", "aav_cap_pct"])
    c = c.join(p["first"], on="player_id", how="inner")
    c = c[c.start_season >= c["first"] + 2].sort_values("signed_date").groupby("player_id").first().drop(columns="first")
    p = p.join(c)
    none = p.signed_date.isna()
    stayed = totals.groupby("player_id").season.max().reindex(p.index) >= p["first"] + 4  # played on, on deals too small to be listed
    p["second"] = p.aav_cap_pct.where(~none, np.where(stayed, MINIMUM, 0.0))
    p["settled"] = p.signed_date.fillna(pd.to_datetime((p["first"] + 3).astype(int).astype(str) + "-10-20"))
    # Drop deals with no price, and first deals we see too late to be the second contract.
    return p[p.second.notna() & ~(p.start_season > p["first"] + 5)][["first", "second", "settled"]]


def stats(h, f):
    """Add per-game and per-36 scoring, rebounds and assists. `f` holds the price model's features for the same rows."""
    per = f[["player_id", "last_season", "pts36_lag1", "reb36_lag1", "ast36_lag1"]].set_axis(["player_id", "season", "pts36", "reb36", "ast36"], axis=1)
    x = h.merge(per, on=["player_id", "season"], how="left", validate="one_to_one").sort_values(["player_id", "season"])
    for c in ("pts", "reb", "ast"):
        x[f"{c}_pg"] = x[f"{c}36"] * x.minutes / 36 / 82  # per team game, so missed games count against him
    x["best_minutes"], x["log_pick"] = x.groupby("player_id").minutes.cummax(), np.log(x.pick)
    return x


def examples(x, out):
    x = x.merge(out, left_on="player_id", right_index=True)
    end = x.season.map({**PLAYOFF_END, 2026: pd.Timestamp("2026-06-22")})
    return x[(x.season >= x["first"]) & (x.season <= x["first"] + 3) & (end < x.settled)].reset_index(drop=True)


def fit(x, seeds=range(5)):
    def table(z):
        q = z[RIDGE].astype(float)
        return q.assign(**{f"{c}_later": q[c] * q.seasons_in for c in GROWS})
    a = table(x)
    mean, sd, base = a.mean(), a.std(), x.second.mean()
    scale = lambda z: ((table(z) - mean) / sd).fillna(0).to_numpy()
    m = scale(x)
    with np.errstate(all="ignore"):
        w = np.linalg.solve(m.T @ m + 10 * np.eye(m.shape[1]), m.T @ (x.second.to_numpy() - base))
    data = lgb.Dataset(x[TREES].astype(float), x.second, free_raw_data=False)
    trees = [lgb.train({**SETTINGS, "seed": s}, data, 200) for s in seeds]

    def predict(z):
        line = np.clip(base + (scale(z) * w).sum(axis=1), 0, None)
        return (line + np.clip(np.mean([t.predict(z[TREES].astype(float)) for t in trees], axis=0), 0, None)) / 2
    return predict


def at_decisions(x, decisions):
    """Predicted second contract at each option decision on a rookie deal, from contracts settled before it."""
    end = {**PLAYOFF_END, 2026: pd.Timestamp("2026-06-22")}
    rows, ex = decisions[decisions.rookie_scale], examples(x, pd.read_parquet(OUT / "second_contracts.parquet").set_index("player_id"))
    season = rows.decision_date.map(lambda d: max(y for y, e in end.items() if e < d))
    out = pd.Series(np.nan, decisions.index)
    for s, g in rows.groupby(season):
        now = x[x.season == s].set_index("player_id", drop=False)
        known = g.player_id.isin(now.index)
        out[g.index[known]] = fit(ex[ex.settled < g.decision_date.min()])(now.loc[g.player_id[known]])
    return out


def test(x, ex, played, deals):
    """After each season from 2020 to 2025, predict contracts not yet signed, using only those already signed."""
    out = []
    for s in range(2020, 2026):
        past, new = ex[ex.settled < PLAYOFF_END[s]], ex[ex.season == s].copy()
        h = measure(played, deals[deals.signed_date < PLAYOFF_END[s]])
        h = h[h.season <= s]
        now = h[h.season == s]
        g = forecast(fit_growth(pairs(h, s)), now).assign(growth_0=0.0, worth=now.worth.to_numpy()).reindex(new.player_id)
        ahead = (new["first"] + 3 - s).clip(0, max(AHEAD)).astype(int)
        new["worth now"] = g.worth.to_numpy()
        new["worth now plus growth"] = np.clip(new["worth now"] + [g[f"growth_{k}"].iloc[i] for i, k in enumerate(ahead)], 0, None)
        band = lambda z: pd.cut(z.pick, [0, 5, 14, 30]).astype(str)
        new["draft position"] = band(new).map(past.second.groupby(band(past)).mean())
        new["second-contract model"] = fit(past)(new)
        out.append(new)
    return pd.concat(out, ignore_index=True)


def main():
    src, deals = load_sources(), price.load()
    played = seasons_played(src)
    f, h = played
    outcomes(h, src["totals"]).reset_index().to_parquet(OUT / "second_contracts.parquet", index=False)
    x = stats(h.drop(columns="worth"), f)
    x.to_parquet(OUT / "rookie_stats.parquet", index=False)
    ex = examples(x, pd.read_parquet(OUT / "second_contracts.parquet").set_index("player_id"))
    print("players", ex.player_id.nunique(), "rows", len(ex))
    test(x, ex, played, deals).to_parquet(OUT / "second_contract_test.parquet", index=False)


if __name__ == "__main__":
    main()
