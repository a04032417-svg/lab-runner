"""Non-patent literature sources that need no key: Semantic Scholar, Crossref, arXiv."""
import re
import xml.etree.ElementTree as ET

from . import net


def _year(d):
    m = re.search(r"(\d{4})", d or "")
    return int(m.group(1)) if m else None


def semantic_scholar(query: str, before: str, limit: int = 60) -> list[dict]:
    y = _year(before)
    data = net.get("https://api.semanticscholar.org/graph/v1/paper/search", params={
        "query": query[:250], "limit": limit, "year": f"-{y}", "fields": "title,abstract,year,publicationDate,externalIds,url,venue"}, kind="json")
    out = []
    for p in (data or {}).get("data") or []:
        date = p.get("publicationDate") or (f"{p['year']}-12-31" if p.get("year") else None)
        out.append({"pn": "S2:" + p["paperId"] if p.get("paperId") else "S2:" + (p.get("title") or "")[:60], "title": p.get("title") or "",
                    "abstract": p.get("abstract") or "", "published": date, "kind": "npl", "url": p.get("url"), "venue": p.get("venue")})
    return out


def crossref(query: str, before: str, rows: int = 60) -> list[dict]:
    data = net.get("https://api.crossref.org/works", params={
        "query.bibliographic": query[:300], "filter": f"until-pub-date:{before}", "rows": rows,
        "select": "DOI,title,abstract,issued,container-title,URL", "mailto": "patroll-lab@users.noreply.github.com"}, kind="json")
    out = []
    for it in ((data or {}).get("message") or {}).get("items") or []:
        parts = ((it.get("issued") or {}).get("date-parts") or [[None]])[0]
        date = "-".join(f"{x:02d}" if i else str(x) for i, x in enumerate(parts if parts and parts[0] else [])) or None
        if date and len(date) == 4:
            date += "-12-31"
        elif date and len(date) == 7:
            date += "-28"
        out.append({"pn": "DOI:" + it.get("DOI", ""), "title": " ".join(it.get("title") or []), "abstract": re.sub(r"<[^>]+>", " ", it.get("abstract") or ""),
                    "published": date, "kind": "npl", "url": it.get("URL"), "venue": " ".join(it.get("container-title") or [])})
    return out


def arxiv(query: str, before: str, n: int = 40) -> list[dict]:
    terms = " AND ".join(f'all:"{t}"' if " " in t else f"all:{t}" for t in query.split(" | ")[:4])
    xml = net.get("http://export.arxiv.org/api/query", params={"search_query": terms, "max_results": n, "sortBy": "relevance"})
    out = []
    if not xml:
        return out
    ns = {"a": "http://www.w3.org/2005/Atom"}
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return out
    for e in root.findall("a:entry", ns):
        pub = (e.findtext("a:published", default="", namespaces=ns) or "")[:10]
        if pub and pub >= before:
            continue
        out.append({"pn": "ARXIV:" + (e.findtext("a:id", default="", namespaces=ns).rsplit("/", 1)[-1]), "title": " ".join((e.findtext("a:title", "", ns) or "").split()),
                    "abstract": " ".join((e.findtext("a:summary", "", ns) or "").split()), "published": pub, "kind": "npl",
                    "url": e.findtext("a:id", default="", namespaces=ns)})
    return out


def openalex(query: str, before: str, n: int = 50) -> list[dict]:
    """OpenAlex works search (keyless daily allowance): abstracts rebuilt from the inverted index."""
    data = net.get("https://api.openalex.org/works", params={"search": query[:300], "filter": f"to_publication_date:{before}", "per_page": n,
                   "select": "id,doi,title,publication_date,abstract_inverted_index,primary_location", "mailto": "patroll-lab@users.noreply.github.com"}, kind="json")
    out = []
    for w in (data or {}).get("results") or []:
        inv = w.get("abstract_inverted_index") or {}
        pos = sorted((i, word) for word, idx in inv.items() for i in idx)
        loc = (w.get("primary_location") or {}).get("source") or {}
        out.append({"pn": "DOI:" + w["doi"].replace("https://doi.org/", "") if w.get("doi") else "OA:" + w["id"].rsplit("/", 1)[-1], "title": w.get("title") or "",
                    "abstract": " ".join(word for _, word in pos), "published": w.get("publication_date"), "kind": "npl", "url": w.get("doi") or w.get("id"),
                    "venue": loc.get("display_name")})
    return out
