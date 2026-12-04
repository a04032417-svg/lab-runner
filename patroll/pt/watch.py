"""Platform watch: new prior-art bounties beyond PATROLL (company bounties such as Cloudflare's, RWS/AOP public studies, law-firm calls),
found through news feeds; plus the PATROLL winners feed. Output is a short list for review, no action is taken."""
import re
import xml.etree.ElementTree as ET

from . import contests as K
from . import net

QUERIES = ['"prior art" bounty', '"prior art" contest reward', '"prior art" crowdsourcing study reward', 'patent troll bounty "prior art"',
           'RWS "crowd search" study', '"AOP Connect" study']


def news(days=45):
    out, seen = [], set()
    for q in QUERIES:
        xml = net.get("https://news.google.com/rss/search", params={"q": f"{q} when:{days}d", "hl": "en-US", "gl": "US", "ceid": "US:en"}, ttl_days=0.5)
        if not xml:
            continue
        try:
            root = ET.fromstring(xml)
        except ET.ParseError:
            continue
        for it in root.iter("item"):
            title = it.findtext("title") or ""
            if title in seen or not re.search(r"prior art|bounty|crowd", title, re.I):
                continue
            seen.add(title)
            out.append({"title": title, "link": it.findtext("link"), "date": it.findtext("pubDate"), "query": q})
    return out


def run():
    feed = K.winners_feed() or {}
    return {"news": news(), "patroll_open": K.open_contests(), "patroll_recent_winners": [i.get("title") for i in feed.get("items", [])[:10]]}
