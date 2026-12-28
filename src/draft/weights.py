"""Learn how much teams weigh a player's salary and his potential against his worth, from team option decisions.

chance of keeping = logistic(a * predicted price + g * upside - b * salary + c * rookie-scale + d)
alpha = b / a: how many points of worth one point of salary cancels out.
gamma = g / a: how many points of worth now one point of upside is worth.
upside = predicted second contract - predicted price, for players on rookie deals. Zero for everyone else.
"""
import json
from itertools import product

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize
from scipy.stats import rankdata

from src.draft import potential, second_contract
from src.features.build import build, load_sources
from src.ingest.contracts import OUT
from src.models import price

FIRST, CHECK_FROM = 2019, 2024  # two summers of prices to learn from; the last three years test the fit


def decisions(src, deals):
    """Option decisions with a price from a model that saw only deals signed before the decision."""
    x = pd.read_parquet(OUT / "team_options.parquet")
    x = x[(x.decision_date.dt.year >= FIRST) & ~x.resigned].reset_index(drop=True)
    x["year"] = x.decision_date.dt.year
    f = build(x, src).drop(columns=["player_id", "signed_date"])
    x = x.merge(f, on="contract_id", validate="one_to_one")
    # Production only: without his previous salary, so a player gets no credit for having been paid a lot.
    best, cols = yaml.safe_load(price.CONFIG.read_text())["lgb"], potential.NO_SALARY
    x["price"] = np.nan
    # One model for each batch of decisions, trained on what was signed before the batch began.
    for _, g in x.groupby([x.year, x.decision_date.dt.month >= 9]):
        past = deals[deals.signed_date < g.decision_date.min()]
        x.loc[g.index, "price"] = price.fit_lgb(past, cols, best)[0](g)
    return x


def fit(x, cols):
    """Logistic regression without shrinkage, since the ratio of two weights is what matters."""
    m = np.column_stack([x[c].to_numpy(float) * 100 for c in cols if c != "rookie_scale"]
                        + [x[c].to_numpy(float) for c in cols if c == "rookie_scale"] + [np.ones(len(x))])
    y = x.exercised.to_numpy(float)
    loss = lambda w: np.logaddexp(0, m @ w).sum() - y @ (m @ w)
    grad = lambda w: m.T @ (1 / (1 + np.exp(-(m @ w))) - y)
    with np.errstate(all="ignore"):
        w = minimize(loss, np.zeros(m.shape[1]), jac=grad, method="BFGS").x
    return dict(zip([c for c in cols if c != "rookie_scale"] + [c for c in cols if c == "rookie_scale"] + ["base"], w))


def chance(x, w):
    z = w["base"] + sum(w[c] * x[c].astype(float) * (1 if c == "rookie_scale" else 100) for c in w if c != "base")
    return 1 / (1 + np.exp(-z))


def auc(y, s):
    r, n = rankdata(s), y.sum()
    return float((r[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


RULES = [dict(zip(("salary", "seasons", "gap"), c)) for c in product((0, .03, .05, .08, .1, .15), (1, 2, 3), (0, .02, .04, .06, .08, .1))]


def forgiven(salary, worth, seasons, rule):
    """Players a team is invested in: paid enough, there long enough, and not overpaid by more than the gap."""
    return (salary >= rule["salary"]) & (seasons >= rule["seasons"]) & (salary - worth <= rule["gap"])


def charge(x, rule):
    """Salary as teams seem to see it: nothing for a player they are invested in, unless his deal is bad enough."""
    return x if rule is None else x.assign(salary_pct=x.salary_pct.where(~forgiven(x.salary_pct, x.price, x.years_with_team, rule), 0.0))


def loss(x, w):
    p = chance(x, w)
    return -np.log(np.where(x.exercised == 1, p, 1 - p))


def choose_rule(x, cols):
    """The cut-offs that best predict each year's decisions from the other years. None if no rule beats having none."""
    score = lambda z: sum(loss(z[z.year == y], fit(z[z.year != y], cols)).sum() for y in z.year.unique())
    tried = [(score(charge(x, r)), i, r) for i, r in enumerate(RULES) if forgiven(x.salary_pct, x.price, x.years_with_team, r).any()]
    best, none = min(tried), score(x)
    return (best[2], float(none - best[0])) if best[0] < none else (None, 0.0)


def learn(x):
    full = ["price", "salary_pct", "upside", "rookie_scale"]
    raw = x
    # Trying many cut-offs always finds one that looks good. Keep it only if one chosen on early years also predicts later ones better.
    old, new = raw[raw.year < CHECK_FROM], raw[raw.year >= CHECK_FROM]
    early, (candidate, gain) = choose_rule(old, full)[0], choose_rule(raw, full)
    later_loss = lambda r: float(loss(charge(new, r), fit(charge(old, r), full)).mean())
    rule = candidate if early and later_loss(early) < later_loss(None) else None
    x = charge(raw, rule)
    w = fit(x, full)
    rng, ids = np.random.default_rng(0), x.player_id.unique()
    groups = {p: g for p, g in x.groupby("player_id")}
    ratio, grow = [], []
    for _ in range(400):
        b = fit(pd.concat([groups[p] for p in rng.choice(ids, len(ids))]), full)
        ratio.append(-b["salary_pct"] / b["price"] if b["price"] > 0 else np.nan)
        grow.append(b["upside"] / b["price"] if b["price"] > 0 else np.nan)
    out = {"decisions": len(x), "declined": int((x.exercised == 0).sum()), "weights": w, "alpha": -w["salary_pct"] / w["price"],
           "alpha_range": [float(v) for v in np.nanpercentile(ratio, [2.5, 97.5])], "gamma": w["upside"] / w["price"], "gamma_range": [float(v) for v in np.nanpercentile(grow, [2.5, 97.5])], "rule": rule, "rule_tried": candidate, "rule_gain": gain, "failed_resamples": int(np.isnan(ratio).sum())}
    y = new.exercised.to_numpy()
    ll = lambda p: float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    out["check"] = {"n": len(new), "declined": int((y == 0).sum())}
    for name, cols in {"learned": full, "with_rule": full, "growth_for_all": ["price", "salary_pct", "growth", "rookie_scale"], "no_potential": ["price", "salary_pct", "rookie_scale"], "price_only": ["price", "rookie_scale"], "salary_only": ["salary_pct", "rookie_scale"], "rookie_scale_only": ["rookie_scale"]}.items():
        use = early if name == "with_rule" or (name == "learned" and rule) else None
        p = chance(charge(new, use), fit(charge(old, use), cols))
        out["check"][name] = {"auc": auc(y, p), "log_loss": ll(p)}
        for k, g in new.assign(p=p).groupby("rookie_scale"):
            out["check"][name]["auc_rookie_scale" if k else "auc_other"] = auc(g.exercised.to_numpy(), g.p)
    return out


def main():
    src, deals = load_sources(), price.load()
    x = decisions(src, deals)
    x["growth"] = potential.growth(potential.seasons_played(src), deals, x)
    print("no forecast, left out:", int(x.growth.isna().sum()))
    x = x[x.growth.notna()].reset_index(drop=True)
    second = second_contract.at_decisions(pd.read_parquet(OUT / "rookie_stats.parquet"), x)
    x["upside"] = (second - x.price).where(x.rookie_scale, 0.0)
    assert x.upside.notna().all()
    x[["contract_id", "player_id", "team", "decision_date", "year", "rookie_scale", "salary_pct", "price", "growth", "upside", "years_with_team", "exercised"]].to_parquet(OUT / "option_prices.parquet", index=False)
    out = learn(x)
    (OUT / "weights.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
