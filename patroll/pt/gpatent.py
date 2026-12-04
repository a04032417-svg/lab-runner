"""Google Patents: full document pages (claims, description, dates, citation graph, CPC) and the search endpoint."""
import re
import urllib.parse

from bs4 import BeautifulSoup

from . import net

BASE = "https://patents.google.com"
PN_RE = re.compile(r"\b(US|EP|WO|JP|CN|DE|GB|FR|KR|CA|AU)\s?(RE)?\s?([0-9][0-9,]{4,12})\s?([ABCEPUS][0-9]?)?\b")


def norm_pn(pn: str) -> str:
    pn = pn.replace(",", "").replace(" ", "").replace("U.S.", "US").upper()
    if pn.isdigit():
        pn = "US" + pn
    return pn


def _txt(el):
    return re.sub(r"\s+", " ", el.get_text(" ", strip=True)) if el else ""


def _date(s, prop):
    el = s.find(attrs={"itemprop": prop})
    if not el:
        return None
    t = el.find("time") if el.name != "time" else el
    v = (t.get("datetime") if t else None) or el.get("datetime") or _txt(el)
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", v or "")
    return m.group(0) if m else None


def _refs(s, prop):
    out = []
    for tr in s.find_all(attrs={"itemprop": prop}):
        num = tr.find(attrs={"itemprop": "publicationNumber"})
        title = tr.find(attrs={"itemprop": "title"})
        pr = tr.find(attrs={"itemprop": "priorityDate"})
        pub = tr.find(attrs={"itemprop": "publicationDate"})
        exam = tr.find(attrs={"itemprop": "examinerCited"})
        if num:
            out.append({"pn": _txt(num), "title": _txt(title), "priority": _txt(pr)[:10], "published": _txt(pub)[:10], "examiner": bool(exam and _txt(exam))})
    return out


def parse(html: str, pn: str) -> dict:
    s = BeautifulSoup(html, "lxml")

    def meta(name):
        m = s.find("meta", attrs={"name": name})
        return m.get("content") if m else None

    doc = {"pn": pn, "title": (meta("DC.title") or _txt(s.find("title"))).strip(), "abstract": _txt(s.find("section", attrs={"itemprop": "abstract"}))}
    doc["priority"] = _date(s, "priorityDate")
    doc["filed"] = _date(s, "filingDate")
    doc["published"] = _date(s, "publicationDate")
    if not doc["priority"]:
        dates = [m.get("content") for m in s.find_all("meta", attrs={"name": "DC.date"}) if m.get("content")]
        doc["priority"] = min(dates) if dates else None
    claims = {}
    sec = s.find("section", attrs={"itemprop": "claims"})
    if sec:
        for c in sec.find_all(class_=re.compile(r"^claim$")):
            n = c.get("num") or (c.get("id") or "").replace("CLM-", "")
            if n and n.strip("0").isdigit():
                claims[int(n)] = _txt(c)
        if not claims:
            body = _txt(sec)
            for m in re.finditer(r"(?:^|\s)(\d{1,3})\s?\.\s(.+?)(?=\s\d{1,3}\s?\.\s[A-Z]|$)", body):
                claims.setdefault(int(m.group(1)), m.group(2))
    doc["claims"] = claims
    paras = []
    dsec = s.find("section", attrs={"itemprop": "description"})
    if dsec:
        nodes = dsec.find_all(class_=re.compile("description-paragraph|description-line")) or dsec.find_all(["p", "li"])
        for i, p in enumerate(nodes):
            t = _txt(p)
            if len(t) > 25:
                paras.append({"n": p.get("num") or str(i + 1), "text": t})
    doc["paras"] = paras
    doc["cpc"] = sorted({_txt(c) for c in s.find_all(attrs={"itemprop": "Code"}) if len(_txt(c)) > 4})
    doc["concepts"] = [_txt(c.find(attrs={"itemprop": "name"})) for c in s.find_all(attrs={"itemprop": "concept"})][:60]
    for key, prop in (("back", "backwardReferencesOrig"), ("back_family", "backwardReferencesFamily"), ("fwd", "forwardReferencesOrig"),
                      ("fwd_family", "forwardReferencesFamily"), ("similar", "similarDocuments")):
        doc[key] = _refs(s, prop)
    doc["npl"] = [_txt(t.find(attrs={"itemprop": "title"}) or t) for t in s.find_all(attrs={"itemprop": "detailedNonPatentLiterature"})]
    return doc


def fetch(pn: str) -> dict | None:
    pn = norm_pn(pn)
    # the app's own fragment endpoint first (lighter, separately throttled), then the full page
    html = net.get(f"{BASE}/xhr/result", params={"id": f"patent/{pn}/en", "qs": "", "exp": ""}, tries=2)
    if not html or "claims" not in html:
        html = net.get(f"{BASE}/patent/{pn}/en")
    if not html and re.search(r"[A-Z]\d?$", pn[-2:]):
        html = net.get(f"{BASE}/patent/{re.sub(r'[A-Z][0-9]?$', '', pn)}/en")
    if not html:
        return None
    d = parse(html, pn)
    return d if (d["claims"] or d["abstract"]) else None


def search(q_parts: list[str], before: str | None = None, num: int = 100, page: int = 0, scholar: bool = False) -> list[dict]:
    """q_parts are AND-ed boxes, each in Google Patents syntax, e.g. '("session" OR "call setup")'."""
    inner = [("q", p) for p in q_parts]
    if before:
        inner.append(("before", "priority:" + before.replace("-", "")))
    inner += [("num", str(num))]
    if page:
        inner.append(("page", str(page)))
    if scholar:
        inner.append(("scholar", ""))
    # Google Patents only accepts the inner query with raw ( ) : and + for spaces (a fully urlencoded inner string returns HTTP 500)
    url_param = "&".join(k if k == "scholar" else f"{k}={urllib.parse.quote(v, safe='()=:/*')}".replace("%20", "+") for k, v in inner)
    data = net.get(f"{BASE}/xhr/query", params={"url": url_param, "exp": ""}, kind="json", ttl_days=30)
    out = []
    if not data:
        return out
    for cl in (data.get("results") or {}).get("cluster") or []:
        for r in cl.get("result") or []:
            p = r.get("patent")
            if p:
                out.append({"pn": norm_pn(p.get("publication_number") or r.get("id", "").split("/")[1]), "title": _clean(p.get("title")),
                            "snippet": _clean(p.get("snippet")), "priority": p.get("priority_date"), "published": p.get("publication_date"), "kind": "patent"})
            sc = r.get("scholar")
            if sc:
                out.append({"pn": "SCHOLAR:" + str(sc.get("scholar_id") or sc.get("id") or sc.get("title")), "title": _clean(sc.get("title")),
                            "snippet": _clean(sc.get("snippet")), "published": sc.get("publication_date") or str(sc.get("year") or ""), "kind": "npl",
                            "url": sc.get("url") or sc.get("link")})
    return out


def _clean(t):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", t or "")).replace("&hellip;", "...").replace("&amp;", "&").strip()
