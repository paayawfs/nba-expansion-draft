"""One row of features per contract, using only what was known before the signing date.

Stats are season totals, so only seasons that ended before the signing are used.
A signing in January sees last season, not the season under way.
"""
import gzip
import html
import json
import re

import numpy as np
import pandas as pd
import yaml

from src.ingest.contracts import CURRENT, OUT, RAW, ROOT, SEASON, load_current, load_feed, load_salaries, season_of
from src.ingest.names import norm

SITE = RAW / "site_data"
TEAMS = json.loads((ROOT / "config/teams.json").read_text())
MIN_MINUTES = 50  # rates from fewer minutes are noise, so they are left missing
REG_END = {y: d[1] for y, d in SEASON.items()}
REG_END.update({2014: pd.Timestamp("2014-04-16"), 2015: pd.Timestamp("2015-04-15"),
                2016: pd.Timestamp("2016-04-13"), 2017: pd.Timestamp("2017-04-12")})
# Last day of the playoffs. 2026 is set late on purpose, so nothing slips in early.
PLAYOFF_END = {y: pd.Timestamp(d) for y, d in {
    2014: "2014-06-15", 2015: "2015-06-16", 2016: "2016-06-19", 2017: "2017-06-12", 2018: "2018-06-08",
    2019: "2019-06-13", 2020: "2020-10-11", 2021: "2021-07-20", 2022: "2022-06-16", 2023: "2023-06-12",
    2024: "2024-06-17", 2025: "2025-06-22", 2026: "2026-06-30"}.items()}
INJURY_LOG_END = pd.Timestamp("2025-01-12")  # last date the log covers
RATES = ["PTS", "REB", "AST", "STL", "BLK", "TOV"]
# Tracking of box-outs and contested shots changed over the years, so these are set against that season's league rate.
HUSTLE = {"hustle_DEFLECTIONS": "deflections_rel", "hustle_SCREEN_ASSISTS": "screen_assists_rel",
          "hustle_BOX_OUTS": "box_outs_rel", "hustle_CONTESTED_SHOTS": "contested_shots_rel"}
HUSTLE_FROM = 2017  # 2016 holds hustle numbers for under a third of players
MIN_RIM_SHOTS = 40
POS = {"PG": 1, "SG": 2, "SF": 3, "PF": 4, "C": 5}
NOT_INJURY = r"^placed on il$|illness|protocol|covid|\brest\b|flu\b|personal|conditioning|suspen|coach|birth|bereave"


def last_season(date):
    """The latest season whose regular season ended before this date."""
    return max(y for y, d in REG_END.items() if d < date)


def fanspo_pages():
    """Teams played for each season, and birth date, height and draft slot."""
    teams, info = [], []
    for path in sorted((RAW / "fanspo_stats").glob("*.gz")):
        pid, page = int(path.name.split(".")[0]), gzip.decompress(path.read_bytes()).decode()
        m = re.search(r'"nba_PlayerInfo:[0-9a-f-]+":', page)
        if m:
            o, _ = json.JSONDecoder().raw_decode(page, m.end())
            ft, inch = o.get("heightFeet"), o.get("heightInches")
            info.append({"player_id": pid, "birth_date": (o.get("birthDate") or "")[:10] or None,
                         "height_in": ft * 12 + (inch or 0) if ft else None, "draft_pick": o.get("draftPickNum") or None})
        for r in re.findall(r"<tr.*?</tr>", page, re.S):
            c = [html.unescape(re.sub("<[^>]+>", "", x)).strip() for x in re.findall(r"<td.*?</td>", r, re.S)]
            if len(c) > 2 and re.match(r"\d{4}-\d\d$", c[0]):
                teams.append({"player_id": pid, "season": int(c[0][:4]) + 1, "team": c[1]})
    info = pd.DataFrame(info)
    info["birth_date"] = pd.to_datetime(info.birth_date)
    return pd.DataFrame(teams), info


def profiles(info, totals):
    """Fixed facts per player. NBA totals give height and draft slot; Fanspo gives the birth date.

    Fanspo gives a few players the profile of a namesake. Season ages show which.
    """
    last = totals.sort_values("season").groupby("player_id").last()
    born = (totals.season - totals.AGE).groupby(totals.player_id).median() - 1
    out = info.drop_duplicates("player_id").set_index("player_id")
    out = out.reindex(out.index.union(last.index))
    born = born.reindex(out.index)
    out["profile_rejected"] = out.birth_date.notna() & born.notna() & ~(out.birth_date.dt.year - born).between(-0.5, 1.5)
    out.loc[out.profile_rejected, ["height_in", "draft_pick"]] = np.nan
    guess = (out.profile_rejected | out.birth_date.isna()) & born.notna()
    out.loc[guess, "birth_date"] = pd.to_datetime(born[guess].astype(int).astype(str) + "-07-01")
    nba = out.index.isin(last.index)
    out["height_in"] = last.PLAYER_HEIGHT_INCHES.reindex(out.index).fillna(out.height_in)
    out["draft_pick"] = pd.to_numeric(last.DRAFT_NUMBER, errors="coerce").reindex(out.index).where(nba, out.draft_pick)
    out["draft_pick"] = out.draft_pick.where(out.draft_pick > 0)
    out["draft_year"] = pd.to_numeric(last.DRAFT_YEAR, errors="coerce").reindex(out.index)
    return out


TOTALS = ["PLAYER_ID", "year", "TEAM_ABBREVIATION", "GP", "W", "MIN", "AGE", "PLAYER_HEIGHT_INCHES", "DRAFT_NUMBER", "DRAFT_YEAR", "TS_PCT", "OffPoss",
          "POTENTIAL_AST", "on-ball-time%", "O_LEBRON", "D_LEBRON", "DARKO_O_DPM", "DARKO_D_DPM", "Pos", "less_6ft_def_PLUSMINUS",
          "less_6ft_def_FGA_LT_06"] + RATES + list(HUSTLE)


def read_totals(paths):
    t = pd.concat([pd.read_parquet(f).reindex(columns=TOTALS) for f in paths], ignore_index=True)
    return t.rename(columns={"PLAYER_ID": "player_id", "year": "season", "TEAM_ABBREVIATION": "team"}).astype({"player_id": int})


def load_sources():
    """Every input as a plain table, so a test can remove the future from it."""
    read = lambda n: pd.read_csv(SITE / f"{n}.csv", low_memory=False)
    src = {}
    src["totals"] = read_totals(sorted((RAW / "year_totals").glob("*.parquet")))
    teams, info = fanspo_pages()
    src["info"], src["profile"] = info, profiles(info, src["totals"])
    # Fanspo lists every team in a season but stops early in 2025-26, so the NBA's last team is added.
    src["stints"] = pd.concat([teams, src["totals"][["player_id", "season", "team"]]]).drop_duplicates()
    src["playtype"] = read("playtype").rename(columns={"PLAYER_ID": "player_id", "year": "season"})
    ps = read("passing_ps").rename(columns={"nba_id": "player_id", "year": "season", "Minutes": "minutes"})
    src["playoffs"] = ps[["player_id", "season", "minutes"]]
    pay = read("nba_payroll_history")
    pay = pay[pay.section.isin(["active", "exempt", "dead_money"])]
    src["payroll"] = pay.groupby(["team", "season_end"]).cap_hit.sum().reset_index().rename(columns={"season_end": "season"})
    src["cap"] = read("cap").rename(columns={"year": "season", "Salary Cap": "cap"})[["season", "cap"]]

    feed = load_feed()
    sal, _, _, _, lookup, *_ = load_salaries(feed)
    # The salary history stops last season. Pay for the season under way comes from the current contracts.
    for pid, deals in load_current(lookup)[0].items():
        now = [r["seasons"][CURRENT][0] for r in deals if not r["dead"] and CURRENT in r["seasons"]]
        if now:
            sal[(pid, CURRENT)] = (max(now), "current_contracts")
    src["salary"] = pd.DataFrame([(p, y, s) for (p, y), (s, _) in sal.items()], columns=["player_id", "season", "salary"])
    src["waivers"] = feed[feed.kind == "Waive"][["player_id", "date"]]
    a = pd.read_csv(RAW / "injuries/injuries_2010-2020.csv", parse_dates=["Date"])
    b = pd.read_csv(RAW / "injuries/injury_data.csv", parse_dates=["Date"])
    log = pd.concat([a[a.Date < b.Date.min()], b], ignore_index=True)
    who = log.Relinquished.fillna(log.Acquired)
    log["player_id"] = [next((lookup[norm(x)] for x in str(n).split("/") if norm(x) in lookup), None) for n in who]
    log["out"] = log.Relinquished.notna()
    log["injury"] = log.out & ~log.Notes.fillna("placed on il").str.lower().str.strip().str.contains(NOT_INJURY)
    src["injuries"] = log.dropna(subset=["player_id"]).rename(columns={"Date": "date"})[["player_id", "date", "out", "injury"]]
    return src


def player_seasons(src):
    """One row per player and season, rates per 36 minutes or relative to that season's average."""
    x = src["totals"].set_index(["player_id", "season"])
    season = x.index.get_level_values("season")
    p = pd.DataFrame({"gp": x.GP, "minutes": x.MIN, "pos": x.Pos, "team": x.team})
    p["games_share"] = (x.GP / season.map(team_games(src).groupby("season").median())).clip(upper=1)
    for k in RATES:
        p[k.lower() + "36"] = x[k] / x.MIN * 36
    p["ts_pct"], p["on_ball_pct"], p["pot_ast100"] = x.TS_PCT, x["on-ball-time%"], x.POTENTIAL_AST / x.OffPoss * 100
    p["o_lebron"], p["d_lebron"], p["o_dpm"], p["d_dpm"] = x.O_LEBRON, x.D_LEBRON, x.DARKO_O_DPM, x.DARKO_D_DPM
    for col, name in HUSTLE.items():
        ok = x[col].notna()
        league = x[col][ok].groupby("season").sum() / x.MIN[ok].groupby("season").sum()
        p[name] = (x[col] / x.MIN / season.map(league)).where(season >= HUSTLE_FROM)
    p["rim_fg_diff"] = x.less_6ft_def_PLUSMINUS.where(x.less_6ft_def_FGA_LT_06 >= MIN_RIM_SHOTS)

    t = src["playtype"].pivot_table(index=["player_id", "season"], columns="playtype", values="Poss", aggfunc="sum").fillna(0)
    pick = lambda *c: t.reindex(columns=c).sum(axis=1) / t.sum(axis=1)
    p = p.join(pd.DataFrame({"creation_share": pick("iso", "pr_ball", "post"), "roll_man_share": pick("pr_roll"), "off_screen_share": pick("off_screen")}))
    p.loc[~(p.minutes >= MIN_MINUTES), [c for c in p if c not in ("gp", "minutes", "games_share", "pos", "team")]] = np.nan
    return p.sort_index()


def team_games(src):
    return src["totals"].groupby(["season", "team"]).GP.max()


def team_seasons(src):
    """Win %, payroll, and minutes-weighted age for each team and season, and the roster behind them."""
    r = src["totals"][["player_id", "season", "team", "GP", "W", "MIN", "AGE", "Pos"]].copy()
    n = src["stints"].groupby(["player_id", "season"]).team.nunique()
    r["one_team"] = [n.get(k, 0) == 1 for k in zip(r.player_id, r.season)]
    top = r[r.one_team].sort_values(["GP", "player_id"], ascending=False).groupby(["team", "season"]).head(3)
    g = top.groupby(["team", "season"])[["W", "GP"]].sum()
    out = pd.DataFrame({"team_win_pct": g.W / g.GP})
    pay = src["payroll"].merge(src["cap"], on="season")
    out["team_payroll_cap_pct"] = pay.assign(v=pay.cap_hit / pay.cap).set_index(["team", "season"]).v
    out["team_age"] = (r.AGE * r.MIN).groupby([r.team, r.season]).sum() / r.MIN.groupby([r.team, r.season]).sum()
    return out, r


def injury_features(log, pid, date):
    """Spells and days out over the three years before the signing. Missing if the log does not cover them."""
    start = date - pd.DateOffset(years=3)
    mine = log.get(pid)
    if mine is None or date > INJURY_LOG_END + pd.Timedelta(days=60):
        return np.nan, np.nan, 1
    mine = mine[mine.date < date]
    if mine.empty:
        return np.nan, np.nan, 1
    days, spells, back = 0, 0, pd.Timestamp.min
    for d in mine[mine.injury & (mine.date >= start)].date:
        if d < back:
            continue
        later = mine[~mine.out & (mine.date > d)].date
        y = season_of(d)
        over = REG_END[y] if d <= REG_END[y] else PLAYOFF_END[y]  # the summer is not time missed
        back = min(later.min() if len(later) else over, max(over, d), date)
        spells, days = spells + 1, days + (back - d).days
    return spells, days, 0


def build(rows, src, playoff_end=PLAYOFF_END):
    """Features for rows of the contracts table. In a sign-and-trade the team is the one that ends up with the player."""
    ps = player_seasons(src)
    teams, roster = team_seasons(src)
    lagged = yaml.safe_load((ROOT / "config/features.yaml").read_text())["lagged"]
    cols = [c for c in lagged["core"] + lagged["detail"] if c != "playoff_minutes"]
    info = src["profile"]
    seasons = {p: dict(zip(g.index.get_level_values("season"), g.to_dict("records"))) for p, g in ps.groupby("player_id")}
    stints = src["stints"].groupby(["player_id", "season"]).team.agg(set).to_dict()
    post = src["playoffs"].groupby(["player_id", "season"]).minutes.max().to_dict()
    salary = src["salary"].set_index(["player_id", "season"]).salary.to_dict()
    cap = dict(zip(src["cap"].season, src["cap"].cap))
    waived = {p: list(g.date) for p, g in src["waivers"].groupby("player_id")}
    log = {p: g.sort_values("date") for p, g in src["injuries"].groupby("player_id")}
    depth = {k: g for k, g in roster.groupby(["team", "season"])}
    out = []
    for r in rows.itertuples():
        d, pid = r.signed_date, r.player_id
        team = TEAMS[str(int(r.acquired_by_team_id))] if pd.notna(r.acquired_by_team_id) else r.team
        last, mine = last_season(d), seasons.get(pid, {})
        past = [y for y in mine if y <= last]
        f = {"contract_id": r.contract_id, "player_id": pid, "signed_date": d, "last_season": last}
        for k in (1, 2, 3):
            y = last - k + 1
            row = mine.get(y)
            for c in cols:
                f[f"{c}_lag{k}"] = row[c] if row else np.nan
            if not row and past and min(past) < y:  # had played before, then sat out: a true zero
                f[f"minutes_lag{k}"] = f[f"games_share_lag{k}"] = 0.0
            played = f[f"minutes_lag{k}"] == f[f"minutes_lag{k}"]
            if y == last and d <= playoff_end[y]:
                f[f"playoff_minutes_lag{k}"] = np.nan  # playoffs still under way
                f[f"o_dpm_lag{k}"] = f[f"d_dpm_lag{k}"] = np.nan  # DPM may count playoff games
            else:
                f[f"playoff_minutes_lag{k}"] = (post.get((pid, y), 0) or 0) if played else np.nan

        i = info.loc[pid] if pid in info.index else None
        f["age"] = (d - i.birth_date).days / 365.25 if i is not None and pd.notna(i.birth_date) else np.nan
        f["height_in"] = i.height_in if i is not None else np.nan
        pos = next((mine[y]["pos"] for y in sorted(past, reverse=True) if isinstance(mine[y]["pos"], str)), None)
        f["position"] = POS.get(pos, np.nan)
        f["draft_pick"] = i.draft_pick if i is not None else np.nan
        f["undrafted"] = float(pd.isna(i.draft_pick)) if i is not None and not i.profile_rejected else np.nan
        f["nba_seasons"] = len(past)
        n = 0
        while team in stints.get((pid, last - n), ()):
            n += 1
        f["years_with_team"], f["same_team"] = n, int(n > 0)

        # An extension is signed under a running deal, so that season's pay is already known.
        y = min(season_of(d), r.start_season - 1) if r.deal_type.endswith("extension") else r.start_season - 1
        s = salary.get((pid, y))
        f["prev_salary_cap_pct"] = s / cap[y] if s else np.nan
        f["prev_salary_missing"] = int(not s)
        f["waived_last_year"] = int(any(0 < (d - w).days <= 365 for w in waived.get(pid, [])))
        f["injury_spells_3y"], f["injury_days_3y"], f["injury_missing"] = injury_features(log, pid, d)

        t = teams.loc[(team, last)] if (team, last) in teams.index else None
        for c in ("team_win_pct", "team_payroll_cap_pct", "team_age"):
            f[c] = t[c] if t is not None else np.nan
        g = depth.get((team, last))
        f["team_position_minutes"] = g[(g.Pos == pos) & (g.player_id != pid)].MIN.sum() if g is not None and pos else np.nan
        out.append(f)
    return pd.DataFrame(out)


def feature_columns(optional=False):
    """The columns the price model reads."""
    c = yaml.safe_load((ROOT / "config/features.yaml").read_text())
    cols = [f"{x}_lag{k}" for k in (1, 2, 3) for x in c["lagged"]["core"]] + [f"{x}_lag1" for x in c["lagged"]["detail"]]
    for group in ("profile", "contract_history", "team"):
        cols += c[group]
    return cols + (c["optional"] if optional else [])


def main():
    rows = pd.read_parquet(OUT / "contracts.parquet")
    f = build(rows, load_sources())
    f.to_parquet(OUT / "features.parquet", index=False)
    print("features", f.shape, "model columns", len(feature_columns()))


if __name__ == "__main__":
    main()
