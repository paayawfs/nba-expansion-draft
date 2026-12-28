"""Production salary for players who are hurt.

A regular who then missed most of a season is judged partly on his last healthy one. How far to go back towards it depends on his
age. That, and who counts as regular, hurt and healthy, are all learned from what such players were paid.
"""
import json
from itertools import product

import numpy as np
import pandas as pd
import yaml

from src.draft.potential import NO_SALARY
from src.features.build import PLAYOFF_END, build, load_sources
from src.ingest.contracts import OUT
from src.models import price

# Cut-offs to try: missed (share of games below which he is hurt), healthy (share that makes a season healthy), minutes.
GRID = [dict(zip(("missed", "healthy", "minutes"), c)) for c in product((0.2, 0.35, 0.5, 0.65), (0.5, 0.65), (500, 1000, 1500, 2000))]


def learned():
    return json.loads((OUT / "injury.json").read_text())


def recovery(age, line):
    """Share of the way back to his healthy level, between none and all. A straight line in age."""
    return np.clip(line[0] + line[1] * (np.asarray(age, float) - 27), 0, 1)


def seasons_back(f, cut):
    """How many seasons to go back to his last healthy one. Zero for players the rule does not cover."""
    regular = f[["minutes_lag2", "minutes_lag3"]].max(axis=1) >= cut["minutes"]
    hurt = regular & (f.games_share_lag1.fillna(0) < cut["missed"])
    k = np.select([f.games_share_lag2 >= cut["healthy"], f.games_share_lag3 >= cut["healthy"]], [1, 2], 0)
    return pd.Series(np.where(hurt, k, 0), f.index)


def when_healthy(rows, f, src, back):
    """Features as they stood `back` seasons earlier, at each player's age now. Indexed like `f`."""
    out = []
    src = {**src, "injuries": src["injuries"].iloc[:0]}
    for k in (1, 2):
        i = back.index[back == k]
        if len(i):
            r = rows.loc[i].assign(signed_date=[PLAYOFF_END[y - k] + pd.Timedelta(days=1) for y in f.last_season[i]],
                                   start_season=rows.start_season[i] - k)
            out.append(build(r, src).set_index(i).assign(age=f.age[i]))
    return pd.concat(out) if out else f.iloc[:0]


def learn(src, deals):
    """Choose the cut-offs and the weight that best predict what players were paid, each summer judged by the others."""
    d = deals[(deals.deal_type != "rest_of_season") & (deals.summer >= 2019) & (deals.minutes_lag2.notna() | deals.minutes_lag3.notna())].copy()
    keep = ["contract_id", "player_id", "team", "deal_type", "start_season", "acquired_by_team_id"]
    old = {k: when_healthy(d[keep], d, src, pd.Series(np.where(d.last_season - k >= min(PLAYOFF_END), k, 0), d.index)) for k in (1, 2)}
    best = yaml.safe_load(price.CONFIG.read_text())["lgb"]
    for s, g in d.groupby("summer"):
        predict = price.fit_lgb(deals[deals.summer < s], NO_SALARY, best)[0]  # prices from earlier deals only
        d.loc[g.index, "now"] = predict(g)
        for k in (1, 2):
            i = g.index.intersection(old[k].index)
            d.loc[i, f"then_{k}"] = predict(old[k].loc[i])
    b, summers, tried = (d.price - d.now).to_numpy(), d.summer.to_numpy(), []
    age = d.age.to_numpy()

    def fit(i, a):
        i = i[a[i] != 0]
        return np.linalg.lstsq(np.column_stack([a[i], a[i] * (age[i] - 27)]), b[i], rcond=None)[0] if len(i) > 2 else np.zeros(2)

    for cut in GRID:
        k = seasons_back(d, cut).to_numpy()
        a = np.where(k == 1, d.then_1 - d.now, np.where(k == 2, d.then_2 - d.now, 0.0))
        pred = np.zeros(len(d))
        for s in np.unique(summers):
            pred[summers == s] = recovery(age[summers == s], fit(np.flatnonzero(summers != s), a)) * a[summers == s]
        tried.append((float((b ** 2 - (b - pred) ** 2).sum()), cut, a, k > 0))
    gain, cut, a, hurt = max(tried, key=lambda t: t[0])
    if gain <= 0:
        return {"cut": cut, "line": [0.0, 0.0]}
    who, rng = np.flatnonzero(hurt), np.random.default_rng(0)
    line = fit(who, a)
    draws = [fit(rng.choice(who, len(who)), a) for _ in range(2000)]
    ages = (22, 25, 28, 31, 34)
    return {"cut": cut, "line": [float(v) for v in line], "deals": len(who), "gain": gain, "recovery": {g: [float(recovery(g, line)), *np.percentile([recovery(g, l) for l in draws], [2.5, 97.5]).tolist()] for g in ages},
            "paid": float(d.price[hurt].mean()), "predicted": float(d.now[hurt].mean())}


if __name__ == "__main__":
    out = learn(load_sources(), price.load())
    (OUT / "injury.json").write_text(json.dumps(out, indent=1))
    print(out)
