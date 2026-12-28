"""Signing terms and team decisions from Fanspo player transaction pages.

Each page is fetched once and cached. Run with `--fetch` to fill the cache.
"""
import gzip
import html
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pandas as pd

from src.ingest.contracts import IGNORE, OUT, RAW, load_feed

CACHE = RAW / "fanspo"
STATS = RAW / "fanspo_stats"
URL = "https://fanspo.com/nba/players/x/{}/{}"


def player_ids():
    f = load_feed()
    s = f[(f.kind == "Signing") & (f.date >= "2017-07-01") & ~f.ctype.isin(IGNORE | {"Two-Way Contract"})]
    return sorted(set(s.player_id) | set(pd.read_parquet(OUT / "players.parquet").player_id))


def fetch(pid, page="transactions", cache=CACHE):
    path = cache / f"{pid}.html.gz"
    if path.exists():
        return "cached"
    try:
        body = urlopen(Request(URL.format(pid, page), headers={"User-Agent": "Mozilla/5.0 (private research)"}), timeout=30).read()
    except HTTPError as e:
        if e.code in (403, 429):
            raise SystemExit(f"Refused with {e.code}. Stopping.")
        return f"http {e.code}"
    except OSError as e:
        return type(e).__name__
    path.write_bytes(gzip.compress(body))
    time.sleep(0.5)
    return "ok"


def fetch_all():
    ids = player_ids()
    for page, cache in (("transactions", CACHE), ("stats", STATS)):
        cache.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(6) as pool:
            res = pd.Series(list(pool.map(lambda i: fetch(i, page, cache), ids)))
        print(page, len(ids), res.value_counts().to_dict())


MONEY = r"\$([\d.,]+)\s*(million|k|thousand|M)?"
TERMS = re.compile(r"[Ss]igned (?:to )?(?:an? )?(\d+)(?:[ -]ye?a?rs?)?,?\s*(?:" + MONEY + r")?(.*)", re.S)
DECISIONS = {
    "exercisedTeamOption": ("team_option", "exercised"),
    "exercisedPlayerOption": ("player_option", "exercised"),
    "declined": ("option_or_offer", "declined"),
    "qualifyingOfferExtended": ("qualifying_offer", "extended"),
    "waived": ("waiver", "waived"),
}


def money(num, unit):
    if not num:
        return None
    try:
        v = float(num.replace(",", "").rstrip("."))
    except ValueError:
        return None  # a typo such as $.15.89 is left missing
    if not unit and v < 1000:
        unit = "million"  # a few entries leave the word out
    return v * {"million": 1e6, "M": 1e6, "k": 1e3, "thousand": 1e3}.get(unit, 1)


def read_page(path):
    page, dec, seen = gzip.decompress(path.read_bytes()).decode(), json.JSONDecoder(), {}
    for m in re.finditer(r'"nba_PlayerTransaction:[0-9a-f-]+":', page):
        o, _ = dec.raw_decode(page, m.end())
        if o.get("description"):
            seen[o["id"]] = (o["date"][:10], o["transactionType"], html.unescape(o["description"]))
    return list(seen.values())


def parse():
    terms, decisions = [], []
    for path in sorted(CACHE.glob("*.html.gz")):
        pid = int(path.name.split(".")[0])
        for date, kind, text in read_page(path):
            m = TERMS.search(text)
            if kind in ("signedContract", "signedExtension") and m and not re.search(r"\d+[- ]day|[Tt]wo-[Ww]ay|10-Day", text):
                rest = m.group(4)
                start = re.search(r"begins? (?:with|in) the (20\d\d)", rest)
                terms.append({
                    "player_id": pid, "date": date, "signed_years": int(m.group(1)),
                    "signed_total": money(m.group(2), m.group(3)), "extension": "extension" in rest or kind == "signedExtension",
                    "rookie_scale": "rookie scale" in rest.lower(), "sign_and_trade": "sign-and-trade" in rest.lower(),
                    "team": (re.findall(r"\(([A-Z]{3})\)", rest) or [None])[0],
                    "option": "player" if re.search(r"[Pp]layer [Oo]ption", rest) else "team" if re.search(r"[Tt]eam [Oo]ption", rest) else None,
                    "stated_start": int(start.group(1)) + 1 if start else None, "text": text})
            elif kind in DECISIONS or "match" in text or "Qualifying Offer" in text:
                a, b = DECISIONS.get(kind, ("offer_sheet_or_other", None))
                if a == "qualifying_offer" and re.search(r"declin|did not|withdr|rescind", text):
                    b = "withdrawn" if re.search(r"withdr|rescind", text) else "declined"
                decisions.append({"player_id": pid, "decision_date": date, "decision_type": a, "outcome": b, "text": text, "source": "fanspo.com"})
    t, d = pd.DataFrame(terms), pd.DataFrame(decisions)
    for x, c in ((t, "date"), (d, "decision_date")):
        x[c] = pd.to_datetime(x[c])
    return t, d


def main():
    t, d = parse()
    t.to_parquet(RAW / "fanspo_terms.parquet", index=False)
    d.to_parquet(OUT / "decisions_raw.parquet", index=False)
    print("terms", t.shape, "decisions", d.shape)


if __name__ == "__main__":
    fetch_all() if "--fetch" in sys.argv else main()
