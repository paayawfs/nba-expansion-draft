"""Who each team could protect or lose in June 2027, what he is owed, and what he is worth.

`python -m src.draft.pool free_agents` builds a what-if version that keeps each expiring player for 2027-28 at his current salary.
"""
import sys

import numpy as np
import pandas as pd
import yaml

from src.draft import injury, potential, second_contract
from src.features.build import HUSTLE, PLAYOFF_END, RATES, build, load_sources, profiles, read_totals
from src.ingest.contracts import CURRENT, OUT, RAW, ROOT, load_feed
from src.ingest.names import norm
from src.models import price

SITE = RAW / "site_data"
FIRST = CURRENT + 1  # 2027-28, the first season a new team would pay for
YEARS = range(FIRST, FIRST + 5)
NICKNAMES = {"Mohamed Bamba": "Mo Bamba", "Cameron Thomas": "Cam Thomas"}
label = lambda y: f"{y - 1}-{str(y)[2:]}"


def rules():
    return yaml.safe_load((ROOT / "config/rules.yaml").read_text())


def current_players():
    """Everyone under contract now, with his status and salary for each season from 2027-28."""
    s = pd.read_csv(SITE / "nba_salaries.csv")
    o = pd.read_csv(SITE / "nba_options.csv").drop_duplicates(["spotrac_id", "Team", "Player"])
    d = s.merge(o[["spotrac_id", "Team", "Player"] + [label(y) for y in range(CURRENT, FIRST + 5)]], on=["spotrac_id", "Team", "Player"],
                how="left", suffixes=("", "_code"), validate="many_to_one")
    d = d[~d.Player.str.contains("WAIVED") & (d[label(CURRENT) + "_code"] != "D") & (d[label(FIRST) + "_code"] != "D")].copy()
    now = pd.read_parquet(RAW / "current/totals_2027.parquet", columns=["PLAYER_ID", "PLAYER_NAME"])
    feed = load_feed().dropna(subset=["name"])
    ids = {**{norm(n): i for n, i in zip(feed.name, feed.player_id)}, **{norm(n): i for n, i in zip(now.PLAYER_NAME, now.PLAYER_ID)}}
    ids.update({norm(a): ids[norm(b)] for a, b in NICKNAMES.items()})
    d["player_id"] = d.nba_id.fillna(d.Player.map(norm).map(ids))
    fix = pd.read_csv(ROOT / "config/status_overrides.csv").set_index(["player", "team"]).status
    out = pd.DataFrame({"player_id": d.player_id, "player": d.Player, "team": d.Team, "salary_now": d[label(CURRENT)]})
    clean = lambda v: None if str(v) in ("0", "0.0", "nan") else str(v)
    out["status"] = [clean(v) for v in d[label(FIRST) + "_code"]]
    out["status"] = [fix.get((p, t), c) for p, t, c in zip(out.player, out.team, out.status)]
    out.loc[~(out.salary_now > 0), "status"] = "two-way"
    out["status"] = out.status.fillna("signed").replace({"P": "player option", "T": "team option", "NG": "not guaranteed"})
    for y in YEARS:
        out[f"salary_{y}"] = d[label(y)].fillna(0)
        out[f"code_{y}"] = [clean(v) for v in d[label(y) + "_code"]]
    return out.reset_index(drop=True)


def qualifying_offer(p, stats, cap):
    """Estimated 2027-28 offer. First-round rates run from 140% (pick 1) to 160% (pick 30) of the last salary.

    Starter status shifts some offers. It is judged on minutes alone: 2,000 this season at the current pace, or on average over two.
    """
    rate = lambda n: 1.40 + 0.20 * (n - 1) / 29
    scale = {9: 7805900, 15: 6904203, 21: 5414034}  # fourth-year pay for those picks in the 2023 draft
    at = {n: v * rate(n) for n, v in scale.items()}
    starter = max(stats["now"], (stats["now"] + stats["last"]) / 2) >= 2000
    pick, rookie = stats["pick"], stats["rookie_deal"]
    if rookie and pick <= 30:
        own = p.salary_now * rate(pick)
        if pick <= 14 and not starter:
            return min(own, at[15])
        return max(own, at[9]) if pick >= 10 and starter else own
    minimum = 2449421 * cap[FIRST] / cap[CURRENT] + 200000
    return max(at[21] if starter else 0, 1.35 * p.salary_now, minimum)


def season_on_pace(src):
    """Add 2026-27 as if everyone keeps his pace to 82 games. The draft comes after the season, so a finished season is what teams would see."""
    now = read_totals([RAW / "current/totals_2027.parquet"])
    now["season"] = CURRENT
    pace = 82 / now.groupby("team").GP.transform("max")
    for c in ["GP", "W", "MIN", "OffPoss", "POTENTIAL_AST", "less_6ft_def_FGA_LT_06"] + RATES + list(HUSTLE):
        now[c] = now[c] * pace
    # DPM is not published for this season yet. Carry the last value; for rookies, read it off this season's LEBRON.
    old = src["totals"].sort_values("season")
    fit_on = old[(old.season == CURRENT - 1) & (old.MIN >= 500)]
    for dpm, leb in (("DARKO_O_DPM", "O_LEBRON"), ("DARKO_D_DPM", "D_LEBRON")):
        slope, base = np.polyfit(fit_on[leb], fit_on[dpm], 1)
        now[dpm] = now.player_id.map(old.dropna(subset=[dpm]).groupby("player_id")[dpm].last()).fillna(base + slope * now[leb])
    out = dict(src)
    out["totals"] = pd.concat([src["totals"], now], ignore_index=True)
    out["profile"] = profiles(src["info"], out["totals"])
    out["stints"] = pd.concat([src["stints"], now[["player_id", "season", "team"]]]).drop_duplicates()
    last = src["playoffs"][src["playoffs"].season == CURRENT - 1].assign(season=CURRENT)  # assume the same playoff minutes again
    out["playoffs"] = pd.concat([src["playoffs"][src["playoffs"].season < CURRENT], last])
    s = pd.read_csv(SITE / "nba_salaries.csv").drop_duplicates(["Player", "Team"])
    pay = s.groupby("Team")[label(CURRENT)].sum().rename_axis("team").reset_index(name="cap_hit").assign(season=CURRENT)
    out["payroll"] = pd.concat([src["payroll"][src["payroll"].season < CURRENT], pay])
    return out


def growth(f, now, deals):
    """Expected change in worth for each player, one to four years after the draft, and his predicted second contract."""
    h = pd.read_parquet(OUT / "worth_history.parquet")
    files = sorted((RAW / "year_totals").glob("*.parquet")) + [RAW / "current/totals_2027.parquet"]
    skill, t = potential.skills(files).set_index(["player_id", "season"]), now["totals"].set_index(["player_id", "season"])
    for a, b in (("mins", "MIN"), ("o_dpm", "DARKO_O_DPM"), ("d_dpm", "DARKO_D_DPM")):  # full-season minutes, carried DPM
        skill[a] = t[b].reindex(skill.index)
    pro = now["profile"].assign(entered=potential.entered(now["profile"], now["totals"]))
    today = potential.describe(f, pro, CURRENT, potential.worth_model(deals)(f), skill.reset_index(), pd.read_parquet(OUT / "prospects.parquet"))
    grow = potential.fit_growth(potential.pairs(h, CURRENT - 1))
    seen = potential.add_past_worth(pd.concat([h, today], ignore_index=True))
    ahead = [potential.forecast(grow, seen[seen.season == s]).reindex(f.player_id) for s in (CURRENT, CURRENT - 1)]
    past = pd.read_parquet(OUT / "rookie_stats.parquet")
    per = f.set_index("player_id")[["pts36_lag1", "reb36_lag1", "ast36_lag1"]].reset_index().assign(last_season=CURRENT)
    today = second_contract.stats(seen[seen.season == CURRENT].dropna(subset=["pick"]), per)
    today["best_minutes"] = today.minutes.clip(lower=today.player_id.map(past.groupby("player_id").minutes.max()).fillna(0))
    predict = second_contract.fit(second_contract.examples(past, pd.read_parquet(OUT / "second_contracts.parquet").set_index("player_id")))
    for a, x in zip(ahead, (today, past[past.season == CURRENT - 1])):
        a["second"] = pd.Series(predict(x), x.player_id.to_numpy()).reindex(a.index)
    return ahead


def seasons_with(pid, team, stints):
    """Straight seasons with his team up to now. A season he missed entirely does not break the run."""
    mine = stints[stints.player_id == pid].groupby("season").team.agg(set)
    n = 0
    for season in sorted(mine.index, reverse=True):
        if team not in mine[season]:
            break
        n += 1
    return n


def keep_free_agents(d):
    """What if: every unrestricted free agent stays with his team for one more season at his current salary."""
    d, ufa = d.copy(), d.status == "UFA"
    d.loc[ufa, f"salary_{FIRST}"], d.loc[ufa, f"code_{FIRST}"] = d.salary_now[ufa], None
    d["free_agent"], d.loc[ufa, "status"] = ufa, "one-year what-if"
    return d


def eligible(d, r):
    bad = pd.Series(False, index=d.index)
    for status, allowed in (("UFA", r["ufa_eligible"]), ("RFA", r["rfa_eligible"]), ("two-way", r["two_way_eligible"]),
                            ("player option", r["option_players_eligible"]), ("team option", r["option_players_eligible"])):
        bad |= (d.status == status) & (not allowed)
    return ~bad


def main(free_agents=False):
    r, d = rules(), current_players()
    d = keep_free_agents(d) if free_agents else d.assign(free_agent=False)
    d["eligible"] = eligible(d, r)
    pool = d[d.eligible].copy()
    assert pool.player_id.notna().all(), pool[pool.player_id.isna()].player.tolist()
    pool["player_id"] = pool.player_id.astype(int)
    src = load_sources()
    cap = dict(zip(src["cap"].season, src["cap"].cap))
    now = season_on_pace(src)
    t = now["totals"].set_index(["player_id", "season"])
    pick, first = now["profile"].draft_pick, t.reset_index().groupby("player_id").season.min()
    for i, p in pool[pool.status == "RFA"].iterrows():
        stats = {"now": t.MIN.get((p.player_id, CURRENT), 0), "last": t.MIN.get((p.player_id, CURRENT - 1), 0),
                 "pick": pick.get(p.player_id, 99), "rookie_deal": first.get(p.player_id, 0) >= CURRENT - 3 and p.salary_now > 4.5e6}
        stats["pick"] = 99 if pd.isna(stats["pick"]) else stats["pick"]
        pool.loc[i, f"salary_{FIRST}"] = qualifying_offer(p, stats, cap)
    for y in YEARS:
        pool[f"pct_{y}"] = pool[f"salary_{y}"] / cap[y]

    rows = pool[["player_id", "team"]].assign(contract_id=pool.player_id.astype(str), signed_date=pd.Timestamp(r["draft_date"]), deal_type="standard",
                                              start_season=FIRST, acquired_by_team_id=None)
    deals = price.load()
    predict = potential.worth_model(deals)  # production only, without previous salary
    f = build(rows, now, {**PLAYOFF_END, CURRENT: pd.Timestamp("2027-06-20")})
    # The same players judged only on seasons already finished, to see who depends on this season's first months.
    g = build(rows.assign(signed_date=pd.Timestamp("2026-12-28")), src)
    g[["years_with_team", "same_team"]] = f[["years_with_team", "same_team"]]
    pool["price"], pool["price_last_season"] = predict(f), predict(g)
    ahead, before = growth(f, now, deals)
    before = before.where(before.notna(), ahead)  # rookies have no finished season to forecast from
    hurt = injury.learned()
    well = injury.when_healthy(rows.reset_index(drop=True), f, now, injury.seasons_back(f, hurt["cut"]))
    pool["price_before_injury_rule"], pool["hurt"] = pool.price, np.isin(np.arange(len(pool)), well.index)
    if len(well):
        w = injury.recovery(f.age[well.index], hurt["line"])
        fixed = pool.price.to_numpy().copy()
        fixed[well.index] += w * (predict(well) - fixed[well.index])
        pool["price"] = fixed
        ahead.iloc[well.index] += (before.iloc[well.index] - ahead.iloc[well.index]).fillna(0).mul(w, axis=0)
    pool["seasons_with_team"] = [seasons_with(p.player_id, p.team, now["stints"]) for p in pool.itertuples()]
    for c in ahead:
        pool[c], pool[f"{c}_last_season"] = ahead[c].to_numpy(), before[c].to_numpy()
    # First-round picks from 2024 to 2026 are still on their rookie deals in 2027-28. Those from 2023 are not.
    pro = now["profile"].assign(entered=potential.entered(now["profile"], now["totals"])).reindex(pool.player_id)
    pool["rookie_deal"] = ((pro.draft_pick <= 30) & pro.entered.between(CURRENT - 2, CURRENT)).to_numpy()
    # Second contracts are learned from first-round picks, so nobody else gets one.
    for tail in ("", "_last_season"):
        pool[f"second{tail}"] = pool[f"second{tail}"].where(pool.rookie_deal)
        pool[f"upside{tail}"] = (pool[f"second{tail}"] - pool[f"price{tail}"]).fillna(0)
    pool["minutes"], pool["games_share"] = f.minutes_lag1.fillna(0).to_numpy(), f.games_share_lag1.fillna(0).to_numpy()
    pool["minutes_last_season"], pool["age"] = f.minutes_lag2.fillna(0).to_numpy(), f.age.to_numpy()
    pool["seasons_finished"] = g.nba_seasons.to_numpy()
    pool.to_parquet(OUT / ("draft_pool_free_agents.parquet" if free_agents else "draft_pool.parquet"), index=False)
    if not free_agents:
        d.to_parquet(OUT / "current_players.parquet", index=False)
    print("players", len(d), d.status.value_counts().to_dict(), "eligible", len(pool))


if __name__ == "__main__":
    main("free_agents" in sys.argv[1:])
