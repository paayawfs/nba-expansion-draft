"""Build the contracts tables from NBA.com signings and season salaries.

Seasons are named by the year they end in: 2018 means 2017-18.
Fanspo gives the length and total as signed. Season salaries give the exact
yearly pay. Where a deal has no Fanspo match, length is known only if every
season was played out (`terms_status` is `complete`).
"""
import json
from pathlib import Path

import pandas as pd

from src.ingest.names import build_lookup, norm

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data/raw", ROOT / "data/processed"
FIRST_SIGNING = "2017-07-01"
MIN_PRICE = 0.0075  # the lowest full-season minimum is about 0.8% of the cap
CURRENT = 2027  # 2026-27, the season under way in the snapshot

KEEP = {
    "Contract": "standard",
    "Rest-of-Season Contract": "rest_of_season",
    "Rookie Scale Extension": "rookie_extension",
    "Veteran Extension": "veteran_extension",
}
IGNORE = {"10-Day Contract", "Substitute Player Contract"}  # do not end another deal
EXT = {"rookie_extension", "veteran_extension"}
VET_EXT_TYPES = {"VET-EXT", "DVET-EXT", "EXT", "extend-and-trade"}

# Regular season start and end, used to annualise prorated deals.
SEASON = {
    2018: ("2017-10-17", "2018-04-11"), 2019: ("2018-10-16", "2019-04-10"),
    2020: ("2019-10-22", "2020-08-14"), 2021: ("2020-12-22", "2021-05-16"),
    2022: ("2021-10-19", "2022-04-10"), 2023: ("2022-10-18", "2023-04-09"),
    2024: ("2023-10-24", "2024-04-14"), 2025: ("2024-10-22", "2025-04-13"),
    2026: ("2025-10-21", "2026-04-12"), 2027: ("2026-10-20", "2027-04-11"),
}
SEASON = {k: tuple(map(pd.Timestamp, v)) for k, v in SEASON.items()}


def season_of(d):
    """Season a signing on date d belongs to. The 2019-20 season ran to October 2020."""
    if pd.Timestamp("2020-07-01") <= d < pd.Timestamp("2020-10-12"):
        return 2020
    return d.year + (d.month >= 7)


def load_feed():
    rows = json.loads((RAW / "nba/movement.json").read_text())["NBA_Player_Movement"]["rows"]
    f = pd.DataFrame(rows)
    f["date"] = pd.to_datetime(f.TRANSACTION_DATE)
    f = f[f.PLAYER_ID.fillna(0) > 0].copy()
    f["player_id"], f["team_id"] = f.PLAYER_ID.astype(int), f.TEAM_ID.astype(int)
    f["text"], f["kind"] = f.TRANSACTION_DESCRIPTION, f.Transaction_Type
    f["ctype"] = f.text.str.extract(r" to an? (.*?)\.?$")[0]
    f["name"] = f.text.str.extract(r"(?:signed|waived|received|claimed) (?:guard|forward|center) (.*?)(?: to an? | from |\.?$)")[0]
    return f.drop_duplicates(["player_id", "date", "kind", "team_id", "text"])


def load_salaries(feed):
    """One salary per player-season, with where it came from and its contract type."""
    sd = RAW / "site_data"
    master = pd.read_csv(sd / "nba_salaries_master.csv")
    pay = pd.read_csv(sd / "nba_payroll_history.csv")
    cross = pd.read_csv(sd / "sal_crosswalk.csv")
    yearly = pd.read_csv(sd / "year_salaries.csv").dropna(subset=["salary"])

    known = master.dropna(subset=["nba_id"])
    recent = known[known.year >= 2010]
    lookup = build_lookup(
        list(zip(recent.player, recent.nba_id))
        + list(feed.dropna(subset=["name"])[["name", "player_id"]].itertuples(index=False, name=None))
    )
    by_id = dict(zip(cross.spotrac_id, cross.nba_id))
    pay["player_id"] = [by_id.get(i) or lookup.get(norm(n)) for i, n in zip(pay.spotrac_id, pay.player)]
    unmatched = pay[pay.player_id.isna()][["player", "season_end", "team", "section"]]

    active = pay[pay.section.isin(["active", "exempt"]) & pay.player_id.notna() & (pay.cap_hit > 0)]
    active = active.sort_values("cap_hit").drop_duplicates(["player_id", "season_end"], keep="last").copy()
    # Cap hits include trade and performance bonuses, which can come after signing.
    active["pay"] = active[["cap_hit", "base_salary"]].min(axis=1)
    sal, top = {}, {}
    for df, pid, yr, col, src in (
        (known, "nba_id", "year", "salary", "master"),
        (yearly, "nba_id", "year", "salary", "year_salaries"),
        (active, "player_id", "season_end", "pay", "payroll_history"),
    ):
        for p, y, s in zip(df[pid], df[yr], df[col]):
            if s > 0:
                sal[(int(p), int(y))] = (float(s), src)
                top[(int(p), int(y))] = max(float(s), top.get((int(p), int(y)), 0))
    dead = pay[pay.section.isin(["active", "exempt", "dead_money"]) & pay.player_id.notna()]
    for p, y, s in zip(dead.player_id, dead.season_end, dead.cap_hit.fillna(0)):
        top[(int(p), int(y))] = max(float(s), top.get((int(p), int(y)), 0))
    types = {(int(p), int(y)): t for p, y, t in zip(active.player_id, active.season_end, active.type) if isinstance(t, str)}
    first = known.groupby("nba_id").year.min().to_dict()
    paid = pay[pay.section.isin(["active", "exempt", "dead_money"]) & pay.player_id.notna() & (pay.cap_hit > 0)]
    by_team = paid.assign(player_id=paid.player_id.astype(int)).groupby(["player_id", "season_end", "team"]).cap_hit.max().to_dict()
    now = active[active.season_end == CURRENT - 1]
    r = now.base_salary / now.cap_hit
    less_bonus = {int(p): x for p, x in zip(now.player_id, r) if 0.7 < x < 0.995}
    return sal, types, {int(k): int(v) for k, v in first.items()}, unmatched, lookup, top, by_team, less_bonus


def load_terms():
    t = pd.read_parquet(RAW / "fanspo_terms.parquet")
    t["team"] = t.team.replace({"UTH": "UTA"})
    return {p: list(g.itertuples()) for p, g in t.groupby("player_id")}


def add_missing_signings(evs, terms, team_ids):
    """Add deals Fanspo reports that the NBA.com feed lacks, mostly sign-and-trades."""
    out = list(evs)
    for m in terms:
        if m.date < pd.Timestamp(FIRST_SIGNING) or pd.isna(m.signed_total) or m.team not in team_ids:
            continue
        if any(e.kind == "Signing" and e.ctype not in IGNORE and abs((e.date - m.date).days) <= 45 for e in out):
            continue
        ctype = "Contract"
        if m.extension:
            ctype = "Rookie Scale Extension" if m.rookie_scale else "Veteran Extension"
        date = m.date
        if m.sign_and_trade:  # deals agreed in June are signed when the trade goes through
            date = next((e.date for e in evs if e.kind == "Trade" and 0 <= (e.date - m.date).days <= 45), date)
        out.append(evs[0]._replace(kind="Signing", ctype=ctype, date=date, team_id=team_ids[m.team], text="fanspo signing"))
    return sorted(out, key=lambda e: (e.date, e.kind != "Signing"))


def expected_average(pays, n):
    """Average pay over n years, carrying on the raise seen in the first two seasons."""
    if not pays:
        return None
    raise_ = pays[1] - pays[0] if len(pays) > 1 and abs(pays[1] / pays[0] - 1) <= 0.085 else 0.05 * pays[0]
    return pays[0] + raise_ * (n - 1) / 2


def match_terms(terms, date, kind, pays):
    """The Fanspo entry for one signing. Several entries can revise the same deal."""
    ext = kind in EXT
    near = [m for m in terms if abs((m.date - date).days) <= 14 and m.extension == ext]
    near = near or [m for m in terms if abs((m.date - date).days) <= 3]
    priced = [m for m in near if m.signed_total > 0]
    if not priced:
        return near[-1] if near else None
    each = lambda m: m.signed_total / m.signed_years
    if kind == "rookie_extension":
        return min(priced, key=each)  # the larger figures assume award bonuses
    if not pays:
        return priced[-1]
    return min(priced, key=lambda m: abs(each(m) - expected_average(pays, m.signed_years)))


def signed_price(m, kind, rows, full, cap):
    """Average yearly base pay as signed, or None to keep the average of seasons seen."""
    if m is None or not m.signed_total > 0:
        return None
    each, n = m.signed_total / m.signed_years, m.signed_years
    if each / cap < 0.03 and n <= 2:
        return None  # near the minimum the player earns more than the team is charged
    if not full:
        return each
    spread = 0.08 * (n - 1) / 2  # raises are at most 8% of the first salary a year
    first = full[0]
    if kind == "rookie_extension" and each < 0.97 * first:
        return each  # an award after signing raised the pay
    if len(full) >= n:
        return None
    return each if first * (1 - spread) * 0.985 <= each <= first * (1 + spread) * 1.015 else None


def load_current(lookup):
    """Salaries and option codes from 2026-27 on, by player and team."""
    sd = RAW / "site_data"
    s, o = pd.read_csv(sd / "nba_salaries.csv"), pd.read_csv(sd / "nba_options.csv")
    abbr = [c for c in s.columns if c[:2] == "20" and int(c[:4]) >= 2026]
    out, bad = {}, []
    codes = {(r.spotrac_id, r.Team): r for _, r in o.iterrows()}
    for _, r in s.iterrows():
        pid = r.nba_id if pd.notna(r.nba_id) else lookup.get(norm(r.Player))
        if pd.isna(pid) or pid is None:
            bad.append({"player": r.Player, "season_end": CURRENT, "team": r.Team, "section": "current"})
            continue
        code = codes.get((r.spotrac_id, r.Team))
        seasons = {}
        for c in abbr:
            k = code[c] if code is not None and c in code.index else "0"
            if pd.notna(r[c]) and r[c] > 0:
                seasons[int(c[:4]) + 1] = (float(r[c]), None if str(k) in ("0", "0.0", "nan") else str(k))
        dead = "WAIVED" in r.Player or (len(seasons) > 1 and sum(v[1] == "D" for v in seasons.values()) >= len(seasons) - 1)
        out.setdefault(int(pid), []).append({"team": r.Team, "seasons": seasons, "dead": dead})
    return out, bad


def extension_start(pid, now, sal, types):
    """First season after `now` that looks like a new deal, or None."""
    get = lambda y: sal.get((pid, y), (None,))[0]
    for y in range(now + 1, now + 5):
        a, b = types.get((pid, y - 1)), types.get((pid, y))
        if b in VET_EXT_TYPES and a and a != b:
            return y, "type_change"
    jump = lambda a, b: a and b and abs(b / a - 1) > 0.085
    for y in range(now + 1, now + 5):
        s0, s1, s2 = get(y - 2), get(y - 1), get(y)
        if s1 is None or s2 is None:
            break
        if s0 and abs((s2 - s1) - (s1 - s0)) <= 0.01 * s1:
            continue  # same yearly raise, so the same deal
        if jump(s1, s2):
            return y, "salary_jump"
        if s0 and abs(s1 / s0 - 1) <= 0.085:
            # A flat option year can look like a changed raise. The real start follows it.
            return (y + 1, "salary_jump") if s1 == s2 and jump(s2, get(y + 1)) else (y, "raise_change")
    return None, None


def add_sign_and_trades(evs, pid, sal, types, rejects, unconfirmed):
    """The feed records some sign-and-trades only as a trade. Add the missing signing."""
    out = list(evs)
    starts = set()
    for e in evs:
        if e.kind == "Signing" and KEEP.get(e.ctype) == "rookie_extension":
            starts.add(season_of(e.date) + 1)
        elif e.kind == "Signing" and KEEP.get(e.ctype) == "veteran_extension":
            starts.add(extension_start(pid, season_of(e.date), sal, types)[0])
    signed = [season_of(e.date) for e in evs if e.kind == "Signing" and e.ctype not in IGNORE and KEEP.get(e.ctype) not in EXT]
    waived = [season_of(e.date) for e in evs if e.kind == "Waive"]
    rookie = {season_of(e.date) + k for e in evs if e.ctype == "Rookie Scale Contract" for k in range(4)}
    done = set()
    for t in evs:
        y = season_of(t.date)
        if t.kind != "Trade" or t.date < pd.Timestamp(FIRST_SIGNING) or t.date >= SEASON[y][0] or y in done:
            continue
        if any(e.kind == "Signing" and abs((e.date - t.date).days) <= 45 for e in evs):
            continue
        s0, s1, s2 = (sal.get((pid, k), (None,))[0] for k in (y - 2, y - 1, y))
        if not s1 or not s2:
            continue
        typed = types.get((pid, y)) == "S&T" and types.get((pid, y - 1)) != "S&T"
        same_raise = s0 and abs((s2 - s1) - (s1 - s0)) <= 0.01 * s1
        breaks = max(s1, s2) > 4e6 and abs(s2 / s1 - 1) > 0.12 and not same_raise and y not in starts
        if (typed or breaks) and y not in rookie and (pid, t.date) not in rejects:
            # These deals must run three years or more, so the next season should match.
            s3 = sal.get((pid, y + 1), (None,))[0]
            if not s3 or abs(s3 / s2 - 1) > 0.12 or y + 1 in signed or y in waived:
                unconfirmed.append(t)
                continue
            done.add(y)
            out.append(t._replace(kind="Signing", ctype="Contract", text="inferred sign-and-trade"))
    return sorted(out, key=lambda e: (e.date, e.kind != "Signing"))


def build():
    feed = load_feed()
    sal, types, first_season, unmatched, lookup, top, by_team, less_bonus = load_salaries(feed)
    current, bad = load_current(lookup)
    team_abbr = json.loads((ROOT / "config/teams.json").read_text())
    for pid, rows in current.items():
        live = [r for r in rows if not r["dead"]] or []
        for r in sorted(live, key=lambda r: sum(v[0] for v in r["seasons"].values())):
            for y, (s, _) in r["seasons"].items():
                sal[(pid, y)] = (s, "current_contracts")

    cap = pd.read_csv(RAW / "site_data/cap.csv").rename(columns={
        "year": "season", "Salary Cap": "salary_cap", "Luxury Tax": "tax_line",
        "1st Apron": "first_apron", "2nd Apron": "second_apron"})
    cap = cap[["season", "salary_cap", "tax_line", "first_apron", "second_apron"]].sort_values("season")
    cap["projected"] = cap.season > CURRENT
    cap_of = dict(zip(cap.season, cap.salary_cap))

    ov = pd.read_csv(ROOT / "config/extension_overrides.csv", parse_dates=["signed_date"])
    overrides = {(r.player_id, r.signed_date): r.start_season for r in ov.itertuples()}
    all_terms, team_ids = load_terms(), {v: int(k) for k, v in team_abbr.items()}
    proj = pd.read_csv(ROOT / "config/cap_projections.csv", parse_dates=["reported"]).sort_values("reported")
    rj = pd.read_csv(ROOT / "config/not_sign_and_trade.csv", parse_dates=["trade_date"])
    rejects, unconfirmed = set(zip(rj.player_id, rj.trade_date)), []
    contracts, seasons, excluded = [], [], []

    def drop(ev, reason):
        excluded.append({"player_id": ev.player_id, "player": ev.name_, "signed_date": ev.date, "ctype": ev.ctype, "reason": reason})

    feed = feed.rename(columns={"name": "name_"}).sort_values(["player_id", "date"])
    for pid, g in feed.groupby("player_id"):
        terms = all_terms.get(pid, [])
        evs = add_missing_signings(list(g.itertuples()), terms, team_ids)
        evs = add_sign_and_trades(evs, pid, sal, types, rejects, unconfirmed)
        claims = [e.date for e in evs if e.kind == "AwardOnWaivers"]
        waives = [e.date for e in evs if e.kind == "Waive"
                  and not any(0 <= (c - e.date).days <= 5 for c in claims)]
        deals = []
        for e in evs:
            if e.kind == "ContractConverted":
                deals.append((e, None, season_of(e.date), "converted"))
            if e.kind != "Signing" or e.ctype in IGNORE:
                if e.kind == "Signing" and e.date >= pd.Timestamp(FIRST_SIGNING):
                    drop(e, "excluded type")
                continue
            kind, now = KEEP.get(e.ctype), season_of(e.date)
            how = "signing_date"
            if kind == "rookie_extension":
                now, how = now + 1, "rookie_extension_rule"
            elif kind == "veteran_extension":
                fixed = overrides.get((pid, e.date))
                now, how = (fixed, "override") if fixed else extension_start(pid, now, sal, types)
            deals.append((e, kind, now, how))
        for i, (e, kind, start, how) in enumerate(deals):
            if e.date < pd.Timestamp(FIRST_SIGNING):
                continue
            if kind is None:
                drop(e, "converted two-way" if e.kind == "ContractConverted" else "excluded type")
                continue
            if start is None:
                drop(e, "extension start not found")
                continue
            later = [d for d in deals[i + 1:] if d[2] is not None and d[0].date > e.date]
            nxt = min((d[2] for d in later), default=None)
            nxt_date = later[0][0].date if later else None
            waived = next((w for w in waives if w >= e.date and (nxt_date is None or w <= nxt_date or kind in EXT)), None)
            last = 2099
            status = "complete"
            if nxt is not None and nxt > start:
                last, status = nxt - 1, "ended_by_new_deal"
            elif nxt is not None and not (waived is not None):
                drop(e, "replaced before it began")
                continue
            resigned_same = False
            if waived is not None:
                w = season_of(waived)
                in_season = waived >= SEASON[w][0] if w in SEASON else True
                wl = w if in_season else w - 1
                if wl < start:
                    drop(e, "waived before the season")
                    continue
                if wl <= last:
                    last, status = wl, "waived"
                    resigned_same = any(d[2] == wl for d in later)
            opens, closes = SEASON[start] if start in SEASON else (None, None)
            prorated = kind not in EXT and opens is not None and e.date > opens + pd.Timedelta(days=3)
            pays = [sal[(pid, k)][0] for k in (start, start + 1) if (pid, k) in sal and k <= last]
            m = match_terms(terms, e.date, kind, pays)
            if m is not None and start + m.signed_years - 1 < last:
                last = start + m.signed_years - 1
                status = "complete" if status != "waived" else status
            rows, y = [], start
            while y <= last and (pid, y) in sal:
                s, src = sal[(pid, y)]
                if y > CURRENT - 1 and start < CURRENT and src == "current_contracts" and pid in less_bonus:
                    s, src = s * less_bonus[pid], "current_contracts_less_bonuses"
                prev = rows[-1][1] if rows else None
                if prev and not (len(rows) == 1 and prorated) and max(s, prev) > 4e6 and abs(s / prev - 1) > 0.25 \
                        and not (y == last and resigned_same):
                    # A renegotiation, or a buyout and new deal the feed does not show.
                    status = "salary_break"
                    break
                if y == last and resigned_same:
                    prev = rows[-1][1] if rows else None
                    if prev is None or abs(s / prev - 1) > 0.1:
                        # Two deals share this season. The larger amount is the older deal.
                        paid = by_team.get((pid, y, team_abbr.get(str(e.team_id))))
                        big = paid or top.get((pid, y), s)
                        if prev is not None and abs(big / prev - 1) > 0.1:
                            break
                        s, src = big, "payroll_by_team" if paid else ("ambiguous_" if prev is None else "") + "largest_of_sources"
                rows.append((y, s, src))
                y += 1
            if not rows and (pid, start, team_abbr.get(str(e.team_id))) in by_team:
                rows = [(start, by_team[(pid, start, team_abbr.get(str(e.team_id)))], "payroll_by_team")]
            if m is not None and m.signed_total > 0 and len(rows) == m.signed_years:
                # Undo the bonus adjustment where the signed total shows it was not needed.
                raw = [(y_, s / less_bonus[pid], "current_contracts") if src.endswith("less_bonuses") else (y_, s, src) for y_, s, src in rows]
                miss = lambda rs: abs(sum(r[1] for r in rs) - m.signed_total)
                rows = raw if miss(raw) < miss(rows) else rows
            if not rows:
                drop(e, "no salary found")
                continue
            if status == "complete" and y <= CURRENT and (pid, y) not in sal:
                status = "ends_when_salary_ends"

            full = [s for y_, s, _ in rows if not (prorated and y_ == start)]
            if full:
                aav, basis = sum(full) / len(full), "mean_of_full_seasons"
            else:
                left = max((closes - e.date).days, 1) / (closes - opens).days
                aav, basis = rows[0][1] / left, "annualised"
                if left < 0.1 or aav / cap_of[start] > 0.1:
                    aav, basis = None, "unknown"  # too few days to scale up reliably
            unsure = rows[0][2].startswith("ambiguous") or rows[0][2] == "payroll_by_team"
            if m is not None and m.signed_total > 0 and kind == "standard" and rows[0][1] > 1.5 * m.signed_total / m.signed_years:
                unsure = True  # this is an earlier team's larger salary
            signed = signed_price(m, kind, rows, [] if unsure else full, cap_of[start])
            if signed is not None and not prorated:
                aav, basis = signed, "signed_terms"
                if unsure:
                    rows = [(y_, signed, "signed_terms") for y_, _, _ in rows]
                    top[(pid, start)] = signed
            if aav is not None and aav / cap_of[start] < MIN_PRICE:
                aav, basis = None, "unknown"  # below any full-season minimum: only part was paid
            known = proj[(proj.season == start) & (proj.reported <= e.date)].projected_cap
            cap_then = cap_of[start] if season_of(e.date) == start else known.iloc[-1] if len(known) else None
            trade = next((t for t in evs if t.kind == "Trade" and 0 <= (t.date - e.date).days <= 7), None)
            cid = f"{pid}_{e.date:%Y%m%d}_{kind}"
            prior = sal.get((pid, start - 1), (None,))[0]
            contracts.append({
                "contract_id": cid, "player_id": pid, "player": e.name_, "team_id": e.team_id,
                "team": team_abbr.get(str(e.team_id)), "signed_date": e.date, "deal_type": kind,
                "start_season": start, "seasons_seen": len(rows), "start_basis": "inferred_sign_and_trade" if e.text == "inferred sign-and-trade" else "fanspo_signing" if e.text == "fanspo signing" else how,
                "years": m.signed_years if m is not None else len(rows) if status == "complete" else None,
                "years_basis": "signed_terms" if m is not None else "seasons_paid" if status == "complete" else None,
                "option": m.option if m is not None else None,
                "signed_total": m.signed_total if m is not None else None,
                "cap_at_signing": cap_then, "aav_pct_cap_at_signing": aav / cap_then if aav and cap_then else None,
                "total_value_seen": sum(s for _, s, _ in rows), "aav": aav, "aav_basis": basis,
                "aav_cap_pct": aav / cap_of[start] if aav else None, "first_salary": rows[0][1],
                "first_cap_hit": max(rows[0][1], top.get((pid, start), 0)), "prior_salary": prior,
                "prorated": prorated, "terms_status": status,
                "acquired_by_team_id": trade.team_id if trade and kind == "standard" else None,
                "service_years": start - first_season[pid] if first_season.get(pid, 9999) < start else 0,
                "salary_ambiguous": rows[0][2].startswith("ambiguous"), "source": "nba.com signing + site_Data salary" + (" + fanspo terms" if m is not None else ""),
            })
            live = [r for r in current.get(pid, []) if not r["dead"]]
            opt = {y_: c for r in live for y_, (_, c) in r["seasons"].items()}
            for y_, s, src in rows:
                c = opt.get(y_)
                seasons.append({
                    "contract_id": cid, "season": y_, "salary": s,
                    "option_type": {"P": "player", "T": "team"}.get(c),
                    "guaranteed": None if y_ < CURRENT else c != "NG", "source": src})

    for t in unconfirmed:
        excluded.append({"player_id": t.player_id, "player": t.name_, "signed_date": t.date, "ctype": "Trade",
                         "reason": "trade only, Fanspo lists no signing" if t.player_id in all_terms else "possible sign-and-trade, not confirmed"})
    c, cs = pd.DataFrame(contracts), pd.DataFrame(seasons)
    dup = c.duplicated("contract_id")
    c, cs = c[~dup], cs.drop_duplicates(["contract_id", "season"])
    c = flag_limits(c, cap_of)
    ids = pd.DataFrame(sorted(set(c.player_id)), columns=["player_id"])
    names = c.sort_values("signed_date").drop_duplicates("player_id", keep="last").set_index("player_id").player
    players = ids.assign(name=ids.player_id.map(names))
    log = pd.concat([unmatched, pd.DataFrame(bad)], ignore_index=True)
    return c.reset_index(drop=True), cs.reset_index(drop=True), cap, players, pd.DataFrame(excluded), log


def flag_limits(c, cap_of):
    """Mark deals at a league limit. These drive censoring in stage 1."""
    c = c.copy()
    pct = c.first_salary / c.start_season.map(cap_of)
    hit = c.first_cap_hit / c.start_season.map(cap_of)  # a max can include bonuses
    tier = c.service_years.map(lambda y: 0.25 if y < 7 else 0.30 if y < 10 else 0.35)
    ratio = c.first_salary / c.prior_salary
    big = pct > 0.2
    c["is_max"] = ((hit >= tier - 0.002) | (big & (ratio.between(1.049, 1.051)) & (pct > tier - 0.02))) & ~c.prorated
    lim = c.signed_date.map(lambda d: 1.4 if d >= pd.Timestamp("2023-07-01") else 1.2)
    # Low earners can extend for a share of the league average, one fixed figure a year.
    vet = (c.deal_type == "veteran_extension") & ~c.is_max
    pay = c.first_salary.round()
    same = c[vet].groupby([c.start_season, pay]).player_id.nunique()
    fixed = {k for k, n in same.items() if n >= 2 and k[1] % 100000}
    average_rule = pd.Series([k in fixed for k in zip(c.start_season, pay)], index=c.index) & (ratio > 1)
    c["is_capped_extension"] = vet & (((ratio / lim - 1).abs() < 0.005) | average_rule)
    # A rookie extension at the max is worth at least the 25% max. Awards can lift it later.
    rookie_max = (c.deal_type == "rookie_extension") & c.is_max
    floor = 0.25 * (1 + 0.04 * (c.years.fillna(5).astype(float) - 1))
    c["raised_after_signing"] = rookie_max & (pct > 0.252)
    for col in ("aav_cap_pct", "aav_pct_cap_at_signing"):
        c.loc[rookie_max, col] = c[col].where(~(c[col] > floor), floor)[rookie_max]
    # Minimum salaries repeat exactly across players; negotiated ones do not.
    std = c[~c.prorated & (pct < 0.025)]
    n = std.groupby(["start_season", "first_salary"]).size()
    scale = set(n[n >= 3].index)
    mode = std.groupby("start_season").first_salary.agg(lambda s: s.mode().max()).to_dict()
    at = [(y, s) in scale or s <= mode.get(y, 0) for y, s in zip(c.start_season, c.first_salary)]
    ann = c.aav <= 1.15 * c.start_season.map(mode)
    c["is_min"] = (~c.prorated & pd.Series(at, index=c.index) & (pct < 0.025)) | (c.prorated & ann)
    return c


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = ["contracts", "contract_seasons", "cap", "players", "excluded_signings", "unmatched_names"]
    for n, t in zip(names, build()):
        t.to_parquet(OUT / f"{n}.parquet", index=False)
        print(n, t.shape)


if __name__ == "__main__":
    main()
