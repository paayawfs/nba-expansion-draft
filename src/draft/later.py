"""How much a later season on a contract counts: the share of players still with the same team that many seasons on.

Uses every contract season from 2016-17 on, and only seasons the deal still covered when the count began.
"""
import json

import pandas as pd

from src.features.build import load_sources, season_of
from src.ingest.contracts import CURRENT, OUT, RAW


def stays(src):
    """One row per player, season and number of seasons ahead: was he still with that team? Seasons he did not play are left out."""
    now = pd.read_parquet(RAW / "current/totals_2027.parquet", columns=["PLAYER_ID", "TEAM_ABBREVIATION"])
    teams = src["stints"].groupby(["player_id", "season"]).team.agg(set).to_dict()
    ended = src["totals"].set_index(["player_id", "season"]).team.to_dict()  # the team he finished the season with
    for (p, y), t in ended.items():
        teams.setdefault((p, y), set()).add(t)
    out = {}
    for p, g in pd.read_parquet(RAW / "fanspo_terms.parquet").sort_values("date").groupby("player_id"):
        end = None
        for r in g.itertuples():
            signed = season_of(r.date)
            start = r.stated_start if pd.notna(r.stated_start) else end + 1 if r.extension and end and end >= signed else signed
            end = int(start + (4 if r.rookie_scale and not r.extension else r.signed_years) - 1)
            for y in range(max(int(start), 2017), end):
                for z in range(y + 1, min(end, CURRENT - 1) + 1):
                    if (p, y) in ended and (p, z) in teams:
                        out[p, y, z - y] = ended[p, y] in teams[p, z]
    return pd.DataFrame([(*k, v) for k, v in out.items()], columns=["player_id", "season", "ahead", "stayed"])


if __name__ == "__main__":
    d = stays(load_sources()).query("ahead <= 4").groupby("ahead").stayed.agg(["mean", "size"])
    (OUT / "later.json").write_text(json.dumps({"weights": d["mean"].tolist(), "counts": d["size"].tolist()}))
    print(d)
