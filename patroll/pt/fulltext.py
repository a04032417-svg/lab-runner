"""Second full-text source for US documents (Justia Patents) so Google Patents is kept for search and target pages, which it throttles."""
import re

from bs4 import BeautifulSoup

from . import net

ENABLED = False  # Justia answers 403 to GitHub-hosted runners (measured 2026-12-04); kept for other runners


def _num(pn):
    m = re.match(r"US(RE)?(\d+)([AB]\d?)?$", pn)
    if not m:
        return None, None
    digits = m.group(2)
    if len(digits) == 11:  # pre-grant publication US2004123456 -> application path
        return "patent", None
    return ("patent", (m.group(1) or "") + digits.lstrip("0"))


def fetch(pn: str) -> dict | None:
    kind, num = _num(pn)
    if not num:
        return None
    html = net.get(f"https://patents.justia.com/{kind}/{num}")
    if not html:
        return None
    s = BeautifulSoup(html, "lxml")

    def sect(key):
        el = s.find(id=re.compile(key, re.I)) or s.find(class_=re.compile(key, re.I))
        return el

    title = s.find("h1")
    ab = sect("abstract")
    cl = sect("claims")
    de = sect("description")
    claims = {}
    if cl:
        txt = re.sub(r"\s+", " ", cl.get_text(" ", strip=True))
        for m in re.finditer(r"(?:^|\s)(\d{1,3})\s?\.\s(.+?)(?=\s\d{1,3}\s?\.\s[A-Z]|$)", txt):
            claims.setdefault(int(m.group(1)), m.group(2))
    paras = []
    if de:
        for i, p in enumerate(de.find_all(["p", "div"], recursive=True)):
            t = re.sub(r"\s+", " ", p.get_text(" ", strip=True))
            if 40 < len(t) < 4000 and not p.find(["p", "div"]):
                paras.append({"n": str(i + 1), "text": t})
    if not (claims or paras):
        return None
    clean = lambda el: re.sub(r"\s+", " ", el.get_text(" ", strip=True)) if el else ""
    return {"pn": pn, "title": clean(title), "abstract": clean(ab),
            "claims": claims, "paras": paras, "cpc": [], "back": [], "source": "justia"}
