"""Open PATROLL contests (public API used by the PATROLL site) and the winners feed used for back-testing."""
import datetime as dt
import json
import re

from . import gpatent as G
from . import net

API = "https://patroll.unifiedpatents.com/api/contests"
FEED = "https://api.unifiedpatents.com/feed/news"
CLAIM_RE = re.compile(r"claims?\s+((?:\d+\s*(?:,|and|-|–)?\s*)+)", re.I)


def _walk(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _walk(v, f"{path}.{k}")
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v, path)
    else:
        yield path, o


def open_contests(raw_out=None) -> list[dict]:
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    q = {"$or": [{"isDraft": False}, {"isDraft": {"$exists": False}}], "archived": False, "startDate": {"$lte": now}, "expireDate": {"$gt": now}}
    data = net.get(API, params={"q": json.dumps(q, separators=(",", ":"))}, kind="json", ttl_days=0.02)
    if raw_out:
        raw_out.write_text(json.dumps(data, indent=1)[:200000])
        full = net.get(API, params={"q": json.dumps(q, separators=(",", ":"))}, kind="json", ttl_days=0.02)
        raw_out.with_name("contests_full.json").write_text(json.dumps(full, indent=1)[:200000])
    items = data if isinstance(data, list) else (data or {}).get("data") or (data or {}).get("items") or (data or {}).get("contests") or []
    out = []
    hints = claim_hints()
    for c in items:
        pns, claims = set(), set()
        pa = c.get("patentAssets")
        for v in (pa if isinstance(pa, list) else [pa]):
            if isinstance(v, (str, int)) and re.fullmatch(r"(?:US)?(?:RE)?[\d,]{5,10}", str(v).replace(" ", "")):
                pns.add(G.norm_pn(str(v) if str(v).startswith("US") else "US" + str(v)))
        for path, v in _walk(pa or {}):
            if not isinstance(v, (str, int)):
                continue
            s = str(v)
            if "claim" in path.lower():
                claims |= {int(x) for x in re.findall(r"\d+", s) if 0 < int(x) < 300}
            for m in G.PN_RE.finditer(s.replace(",", "")):
                pns.add(G.norm_pn("".join(x or "" for x in m.groups()[:3])))
            if re.fullmatch(r"(?:RE)?\d{6,8}", s.replace(",", "")) and "number" in path.lower():
                pns.add(G.norm_pn("US" + s))
        desc = re.sub(r"<[^>]+>", " ", str(c.get("description") or ""))
        dm = re.search(r"at least claims?\s+([\d ,and]+)", desc, re.I)
        if dm:
            claims = {int(x) for x in re.findall(r"\d+", dm.group(1))[:3]}
        m = CLAIM_RE.search(desc)
        if not claims and m:
            claims = {int(x) for x in re.findall(r"\d+", m.group(1))[:3]}
        for pn in sorted(pns):
            cl = sorted(claims)[:3] or ([hints[pn]] if pn in hints else [None])
            out.append({"id": c.get("_id") or c.get("id"), "title": c.get("title"), "patent": pn, "claims": cl,
                        "reward": c.get("reward"), "expires": (c.get("expireDate") or "")[:10],
                        "known_rule": re.sub(r"\s+", " ", str(c.get("knownReferences") or ""))[:600]})
    return out


def claim_hints() -> dict:
    """'at least claim N of U.S. Patent X' from Unified's contest announcements."""
    hints = {}
    for url in ("https://www.unifiedpatents.com/insights/tag/PATROLL", "https://www.unifiedpatents.com/insights/tag/New+Contest",
                "https://www.unifiedpatents.com/insights/tag/New+Contests"):
        html = net.get(url, ttl_days=0.5) or ""
        text = re.sub(r"<[^>]+>", " ", html)
        for m in re.finditer(r"claims?\s+(\d+)(?:[^.]{0,40})?\s+of\s+U\.S\.\s+Patent\s+(?:No\.\s+)?(RE\s?)?([\d,]{7,11})", text):
            hints.setdefault(G.norm_pn("US" + (m.group(2) or "").strip() + m.group(3)), int(m.group(1)))
    return hints


def winners_feed(raw_out=None):
    data = net.get(FEED, params={"tag": "Winner"}, kind="json", ttl_days=1)
    if raw_out:
        raw_out.write_text(json.dumps(data, indent=1)[:300000])
    return data
