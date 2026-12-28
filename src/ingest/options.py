"""Team option decisions: keep a player at a stated salary, or let him go."""
import json
import re

import pandas as pd

from src.ingest.contracts import OUT, RAW, ROOT, load_feed
from src.ingest.fanspo import money

AMOUNT = re.compile(r"\$\s*([\d.,]+)\s*(million|k|thousand|M)?")
SEASON = re.compile(r"for (?:the )?(20\d\d)")
ALIAS = {"UTH": "UTA", "BRK": "BKN", "PHO": "PHX", "CHO": "CHA", "NOH": "NOP", "SA": "SAS", "NY": "NYK", "GS": "GSW", "NO": "NOP"}


def build():
    d = pd.read_parquet(OUT / "decisions_raw.parquet")
    kept = (d.decision_type == "team_option") & (d.outcome == "exercised")
    # Player options read "Declined $X option with Team". Team options start with the team, or say "Team Option".
    let_go = (d.outcome == "declined") & (d.decision_type == "option_or_offer") & (
        d.text.str.contains("Team Option", case=False) | d.text.str.match(r"^\s*[A-Z][\w .']+\([A-Z]{2,3}\)\s+(has )?declin"))
    let_go &= ~d.text.str.contains("Player Option|Qualifying|mutual", case=False)
    x = d[kept | let_go].copy()
    x["exercised"] = kept[x.index].astype(int)
    amount = x.text.str.extract(AMOUNT)
    x["salary"] = [money(a, u) if isinstance(a, str) else None for a, u in zip(amount[0], amount[1])]
    x["start_season"] = pd.to_numeric(x.text.str.extract(SEASON)[0]) + 1
    x["team"] = x.text.str.extract(r"\(([A-Z]{2,3})\)")[0].replace(ALIAS)
    x["signed_date"] = x.decision_date
    teams = json.loads((ROOT / "config/teams.json").read_text())
    dropped = {"no salary, season or team stated": int((x.salary.isna() | x.start_season.isna() | ~x.team.isin(teams.values())).sum())}
    x = x[x.salary.notna() & x.start_season.notna() & x.team.isin(teams.values())].astype({"start_season": int})
    x = x.sort_values("decision_date").drop_duplicates(["player_id", "start_season"], keep="last")
    cap = pd.read_csv(RAW / "site_data/cap.csv").set_index("year")["Salary Cap"]
    x["salary_pct"] = x.salary / x.start_season.map(cap)
    feed = load_feed()
    s = feed[(feed.kind == "Signing") & ~feed.ctype.isin(["Two-Way Contract", "10-Day Contract"])]
    s = {p: list(zip(g.date, g.team_id)) for p, g in s.groupby("player_id")}
    code = {v: int(k) for k, v in teams.items()}
    x["resigned"] = [not e and any(0 <= (dt - d0).days <= 120 and t == code[tm] for dt, t in s.get(p, []))
                     for e, p, d0, tm in zip(x.exercised, x.player_id, x.decision_date, x.team)]
    x["contract_id"] = "opt_" + x.player_id.astype(str) + "_" + x.start_season.astype(str)
    x["deal_type"], x["acquired_by_team_id"] = "standard", None
    # Rookie-scale options are decided by 31 October, a year before the season they cover.
    x["rookie_scale"] = [(pd.Timestamp(s - 1, 7, 1) - d0).days > 180 for s, d0 in zip(x.start_season, x.decision_date)]
    return x.reset_index(drop=True), dropped


if __name__ == "__main__":
    x, dropped = build()
    x.to_parquet(OUT / "team_options.parquet", index=False)
    print(len(x), dropped, x.groupby(["exercised", "resigned", "rookie_scale"]).size())
