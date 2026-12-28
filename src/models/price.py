"""Stage 1: what a player's next deal costs, as a share of the cap.

Train on summers 2017-2022, choose settings on 2023-2024, test on 2025-2026.
  python -m src.models.price tune   picks settings on the tuning summers and writes config/price_model.yaml
  python -m src.models.price test   fits with those settings and scores the test summers
  python -m src.models.price explain   SHAP values for the main model on the test summers
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml

from src.features.build import feature_columns
from src.ingest.contracts import OUT, ROOT

CONFIG = ROOT / "config/price_model.yaml"
TRAIN, TUNE, TEST = range(2017, 2023), range(2023, 2025), range(2025, 2027)
SEEDS = range(5)
TIERS = {"under 5%": (0, 0.05), "5-10%": (0.05, 0.10), "10-20%": (0.10, 0.20), "over 20%": (0.20, 1)}
PREV_SALARY = ["prev_salary_cap_pct", "prev_salary_missing"]
LINEAR = ["prev_salary_cap_pct", "prev_salary_missing", "age", "minutes_lag1"]


def load():
    """Priced deals with their features. `summer` is the offseason a deal belongs to, June to May."""
    f = pd.read_parquet(OUT / "features.parquet")
    c = pd.read_parquet(OUT / "contracts.parquet").drop(columns=["player_id", "signed_date"])
    d = f.merge(c, on="contract_id", validate="one_to_one")
    d = d[d.aav_cap_pct.notna()].copy()
    d["summer"] = d.signed_date.dt.year - (d.signed_date.dt.month < 6)
    d["price"] = d.aav_cap_pct
    d["ceiling"] = d.is_max | d.is_capped_extension  # worth at least this
    d["floor"] = d.is_min  # worth at most this
    d["uncensored"] = ~d.ceiling & ~d.floor
    return d.sort_values(["signed_date", "contract_id"]).reset_index(drop=True)


def bounds(d):
    """The range each deal's true price lies in."""
    return np.where(d.floor, 0.0, d.price), np.where(d.ceiling, np.inf, d.price)


def weights(d, half_life):
    """Recent summers count for more. No half-life means equal weight."""
    return np.ones(len(d)) if not half_life else 0.5 ** ((d.summer.max() - d.summer) / half_life).to_numpy()


def fit_aft(d, cols, p, seeds=SEEDS):
    p = dict(p)
    rounds, half = p.pop("rounds"), p.pop("half_life", None)
    lo, hi = bounds(d)
    m = xgb.DMatrix(d[cols].astype(float), label_lower_bound=lo, label_upper_bound=hi, weight=weights(d, half))
    base = {"objective": "survival:aft", "tree_method": "hist", "base_score": float(d.price.median()), "nthread": 4}
    models = [xgb.train({**base, **p, "seed": s}, m, rounds) for s in seeds]
    return lambda x: np.exp(np.mean([np.log(b.predict(xgb.DMatrix(x[cols].astype(float)))) for b in models], axis=0)), models


def fit_lgb(d, cols, p, seeds=SEEDS):
    """Plain regression. It takes minimum and max deals at face value."""
    p = dict(p)
    rounds, half, log = p.pop("rounds"), p.pop("half_life", None), p.pop("log")
    y = np.log(d.price) if log else d.price
    data = lgb.Dataset(d[cols].astype(float), y, weight=weights(d, half), free_raw_data=False)
    base = {"verbose": -1, "num_threads": 4, "bagging_freq": 1, "deterministic": True}
    models = [lgb.train({**base, **p, "seed": s}, data, rounds) for s in seeds]
    back = np.exp if log else (lambda v: np.clip(v, 0, None))
    return lambda x: np.mean([back(b.predict(x[cols].astype(float))) for b in models], axis=0), models


def fit_linear(d, cols, p, seeds=None):
    """Least squares on previous salary, age and minutes. Gaps take the training median."""
    if p.get("uncensored_only"):
        d = d[d.uncensored]
    med = d[cols].median()
    mat = lambda x: np.column_stack([np.ones(len(x)), x[cols].fillna(med).to_numpy(float)])
    coef = np.linalg.lstsq(mat(d), d.price.to_numpy(), rcond=None)[0]
    return lambda x: np.clip((mat(x) * coef).sum(axis=1), 0, None), [dict(zip(["intercept"] + cols, coef))]


FIT = {"linear": fit_linear, "aft": fit_aft, "lgb": fit_lgb}


def score(d, pred):
    """MAE in points of cap on uncensored deals, and rank correlation within each summer."""
    d = d.assign(pred=pred)
    u = d[d.uncensored]
    err = (u.pred - u.price).abs() * 100
    rank = lambda x: float(x.pred.corr(x.price, method="spearman"))
    out = {"n": len(d), "n_uncensored": len(u), "mae": float(err.mean()), "bias": float((u.pred - u.price).mean() * 100),
           "rank_all": {int(s): rank(g) for s, g in d.groupby("summer")},
           "rank_uncensored": {int(s): rank(g) for s, g in u.groupby("summer")}, "tiers": {}}
    for name, (lo, hi) in TIERS.items():
        t = (u.price >= lo) & (u.price < hi)
        out["tiers"][name] = {"n": int(t.sum()), "mae": float(err[t].mean()), "bias": float((u.pred - u.price)[t].mean() * 100)}
    low, top = d[d.floor], d[d.ceiling]
    out["minimum_predicted_under_3pct"] = float((low.pred < 0.03).mean())
    out["ceiling_mean_shortfall"] = float((top.price - top.pred).clip(lower=0).mean() * 100)
    return out


def draw(rng, kind):
    """One random set of settings."""
    pick = lambda *v: v[rng.integers(len(v))]
    if kind == "aft":
        return {"aft_loss_distribution": pick("normal", "logistic", "extreme"), "aft_loss_distribution_scale": pick(0.1, 0.2, 0.3, 0.5, 0.8),
                "max_depth": pick(2, 3, 4, 5), "eta": pick(0.03, 0.06), "min_child_weight": pick(1, 5, 15), "subsample": pick(0.6, 0.8),
                "colsample_bytree": pick(0.3, 0.6, 0.9), "lambda": pick(1, 5, 20), "rounds": pick(100, 200, 400, 800)}
    return {"objective": pick("l1", "l2"), "log": pick(True, False), "num_leaves": pick(4, 8, 16, 31), "learning_rate": pick(0.03, 0.06),
            "min_data_in_leaf": pick(5, 10, 20, 40), "bagging_fraction": pick(0.6, 0.8), "feature_fraction": pick(0.3, 0.6, 0.9),
            "lambda_l2": pick(1, 5, 20), "rounds": pick(100, 200, 400, 800)}


def tune(d, n=60):
    """Pick every setting on the tuning summers. The test summers are dropped before anything is fitted."""
    d = d[d.summer <= max(TUNE)]
    fit_rows, tune_rows = d[d.summer.isin(TRAIN)], d[d.summer.isin(TUNE)]
    cols = feature_columns()
    mae = lambda kind, p, c, rows=fit_rows, seeds=SEEDS: score(tune_rows, FIT[kind](rows, c, p, seeds)[0](tune_rows))["mae"]
    best, log = {}, {}
    log["linear"] = {str(o): mae("linear", {"uncensored_only": o}, LINEAR) for o in (False, True)}
    best["linear"] = {"uncensored_only": log["linear"]["True"] < log["linear"]["False"]}

    def search(kind):
        rng = np.random.default_rng(0)
        tried = [(mae(kind, p, cols, seeds=[0]), i, p) for i, p in enumerate(draw(rng, kind) for _ in range(n))]
        again = sorted((mae(kind, p, cols), i, p) for _, i, p in sorted(tried)[:8])  # the best few, averaged over seeds
        p = again[0][2]
        log[kind] = {"best": again[0][0], "median_try": float(np.median([t[0] for t in tried]))}
        log[kind]["start_2020"] = mae(kind, p, cols, fit_rows[fit_rows.summer >= 2020])
        for h in (2, 4):
            log[kind][f"half_life_{h}"] = mae(kind, {**p, "half_life": h}, cols)
        log[kind]["with_draft_pick"] = mae(kind, p, cols + ["draft_pick", "undrafted"])
        log[kind]["with_injury_log"] = mae(kind, p, cols + ["injury_spells_3y", "injury_days_3y", "injury_missing"])
        log[kind]["without_previous_salary"] = mae(kind, p, [c for c in cols if c not in PREV_SALARY])
        best[kind] = p

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(search, ("aft", "lgb")))
    plain = lambda v: v.item() if hasattr(v, "item") else v
    CONFIG.write_text("# Chosen on the 2023 and 2024 summers by `python -m src.models.price tune`. Do not edit after seeing test results.\n"
                      + yaml.safe_dump({k: {a: plain(b) for a, b in best[k].items()} for k in FIT}, sort_keys=False))
    return log


def test(d):
    """Fit on everything before the test summers with the chosen settings, then score the test summers."""
    best = yaml.safe_load(CONFIG.read_text())
    past, new = d[d.summer < min(TEST)], d[d.summer.isin(TEST)].copy()
    cols = feature_columns()
    no_prev = [c for c in cols if c not in PREV_SALARY]
    runs = {"linear": ("linear", LINEAR), "aft": ("aft", cols), "lgb": ("lgb", cols), "aft_no_prev_salary": ("aft", no_prev), "lgb_no_prev_salary": ("lgb", no_prev)}
    res = {}
    for name, (kind, c) in runs.items():
        new[f"pred_{name}"] = FIT[kind](past, c, best[kind])[0](new)
        res[name] = score(new, new[f"pred_{name}"])
    # How sure is the gain over the baseline? Resample players, since some signed twice.
    u = new[new.uncensored]
    rng, ids = np.random.default_rng(0), u.player_id.unique()
    for name in list(runs)[1:]:
        gain = ((u.pred_linear - u.price).abs() - (u[f"pred_{name}"] - u.price).abs()) * 100
        per = gain.groupby(u.player_id).agg(["sum", "size"]).loc[ids].to_numpy()
        boot = [per[k].sum(axis=0) for k in rng.integers(len(ids), size=(4000, len(ids)))]
        res[name]["gain_over_linear"] = [float(gain.mean())] + [float(v) for v in np.percentile([a / b for a, b in boot], [2.5, 97.5])]
    new[["contract_id", "player", "team", "signed_date", "summer", "price", "floor", "ceiling", "uncensored"] + [c for c in new if c.startswith("pred_")]].to_parquet(OUT / "price_test_predictions.parquet", index=False)
    return res


def explain(d, kind="lgb"):
    """SHAP values for the test summers in points of cap, overall and by winning and losing teams.

    The three seasons of one feature are added together before averaging.
    """
    past, new = d[d.summer < min(TEST)], d[d.summer.isin(TEST)]
    cols = feature_columns()
    models = FIT[kind](past, cols, yaml.safe_load(CONFIG.read_text())[kind])[1]
    x = new[cols].astype(float)
    sv = np.mean([b.predict(x, pred_contrib=True)[:, :-1] for b in models], axis=0) * 100
    sv = pd.DataFrame(sv, columns=cols, index=new.index).T.groupby(lambda c: c.split("_lag")[0]).sum().T
    win = new.team_win_pct >= 0.5
    out = pd.DataFrame({"all": sv.abs().mean(), "winning_teams": sv[win].abs().mean(), "losing_teams": sv[~win].abs().mean()})
    print("deals by winning teams", int(win.sum()), "losing teams", int((~win).sum()))
    return json.loads(out.sort_values("all", ascending=False).round(3).to_json(orient="index"))


if __name__ == "__main__":
    what = sys.argv[1]
    result = {"tune": tune, "test": test, "explain": explain}[what](load())
    (OUT / f"price_{what}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
