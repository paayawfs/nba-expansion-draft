"""The only place where player names are matched to NBA.com ids."""
import re
import unicodedata

SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv)\b")


def norm(name):
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\bwaived\b", "", s)
    s = re.sub(r"[.'`]", "", s)
    s = SUFFIX.sub("", re.sub(r"[^a-z ]", " ", s))
    return " ".join(s.split())


def build_lookup(pairs):
    """{normalised name: id}, dropping any name shared by two ids."""
    seen = {}
    for name, pid in pairs:
        seen.setdefault(norm(name), set()).add(int(pid))
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}
