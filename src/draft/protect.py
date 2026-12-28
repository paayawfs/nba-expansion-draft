"""Stage 2: score every eligible player and pick who each team protects."""
import json

import pandas as pd

from src.draft.pool import FIRST, YEARS, rules
from src.ingest.contracts import OUT, ROOT

ALPHAS, LATER = (0, 0.25, 0.5, 0.75, 1), (0, 0.5, 1)


def learned():
    """Weights on salary and potential, and the break-even line in shares of the cap, from team option decisions."""
    w = json.loads((OUT / "weights.json").read_text())
    return w["alpha"], w["gamma"], -w["weights"]["base"] / w["weights"]["price"] / 100, w["alpha_range"], w["gamma_range"]


def season_values(p, alpha, line, tail=""):
    """What each season on the deal is worth to the team: worth that year, minus weighted salary, minus the break-even line.

    Worth moves along the player's expected path. A player option after 2027-28 counts only when he is overpaid by then, since
    otherwise he leaves. A team option or an unguaranteed season counts only when it is worth having. Nothing after a season
    that is not reached counts.
    """
    out = []
    for k, y in enumerate(YEARS):
        pct, code = getattr(p, f"pct_{y}"), getattr(p, f"code_{y}")
        if not pct > 0:
            break
        worth = max(0, getattr(p, "price" + tail) + (getattr(p, f"growth_{k}{tail}") if k else 0))
        v = worth - alpha * pct - line
        if y > FIRST and ((code == "P" and worth > pct) or (code in ("T", "NG") and v <= 0)):
            break
        out.append(v)
    return out


def score(pool, alpha, gamma, line, later, tail=""):
    v = [season_values(p, alpha, line, tail) for p in pool.itertuples()]
    return pd.Series([x[0] + later * sum(x[1:]) for x in v], index=pool.index) + gamma * pool["upside" + tail]


def protect(pool, s, r):
    """The highest scores on each team, up to the limit, always leaving at least `min_exposed` players."""
    out = pd.Series(False, index=pool.index)
    for _, g in pool.assign(s=s).sort_values(["s", "player_id"], ascending=[False, True]).groupby("team"):
        out[g.index[:max(0, min(r["protected_slots"], len(g) - r["min_exposed"]))]] = True
    return out


def main():
    r, pool = rules(), pd.read_parquet(OUT / "draft_pool.parquet")
    alpha, gamma, line, (low, high), (g_low, g_high) = learned()
    beta = r["later_season_weight"]
    pool["score"] = score(pool, alpha, gamma, line, beta)
    pool["now_value"] = score(pool, alpha, 0, line, 0)
    pool["later_value"] = score(pool, alpha, 0, line, beta) - pool.now_value
    pool["protected"] = protect(pool, pool.score, r)
    runs = {f"alpha {a}": score(pool, a, gamma, line, beta) for a in ALPHAS}
    runs.update({"alpha low": score(pool, max(0, low), gamma, line, beta), "alpha high": score(pool, high, gamma, line, beta)})
    runs.update({"upside low": score(pool, alpha, g_low, line, beta), "upside high": score(pool, alpha, g_high, line, beta),
                 "upside 0": score(pool, alpha, 0, line, beta)})
    runs.update({f"later {b}": score(pool, alpha, gamma, line, b) for b in LATER})
    runs["last season only"] = score(pool, alpha, gamma, line, beta, "_last_season")
    runs.update({"by price": pool.price, "by minutes": pool.minutes})
    picks = {k: protect(pool, s, r) for k, s in runs.items()}
    same = pd.DataFrame({k: {"changed": int((p & ~pool.protected).sum()), "teams changed": int(pool.team[p != pool.protected].nunique())} for k, p in picks.items()}).T
    for k in ("alpha", "later", "upside"):
        pool[f"depends_on_{k}"] = pd.concat([p != pool.protected for n, p in picks.items() if n.startswith(k)], axis=1).any(axis=1)
    # Close call: the choice flips somewhere inside the range the option decisions support, or with the weight on later seasons.
    near = [p for n, p in picks.items() if n in ("alpha low", "alpha high", "upside low", "upside high") or n.startswith("later")]
    pool["close_call"] = pd.concat([p != pool.protected for p in near], axis=1).any(axis=1)
    pool["depends_on_this_season"] = picks["last season only"] != pool.protected
    pool["rank"] = pool.groupby("team").score.rank(ascending=False, method="first").astype(int)
    pool = pool.sort_values(["team", "rank"])
    pool.to_parquet(OUT / "protection.parquet", index=False)
    same.to_csv(OUT / "protection_runs.csv")
    keep = ["team", "rank", "player", "protected", "status", "age", "price", f"pct_{FIRST}", "rookie_deal", "second", "upside", "now_value", "later_value", "score",
            "close_call", "depends_on_alpha", "depends_on_later", "depends_on_upside", "depends_on_this_season"]
    names = {f"pct_{FIRST}": "salary", "price": "predicted_price", "second": "predicted_second_contract"}
    pool[keep].rename(columns=names).round(4).to_csv(ROOT / "reports/protection_lists.csv", index=False)
    print(f"alpha {alpha:.2f} gamma {gamma:.2f} line {line:.4f} protected {int(pool.protected.sum())} exposed {int((~pool.protected).sum())}")
    print(same)


if __name__ == "__main__":
    main()
