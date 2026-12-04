"""US patent-law layer.
- 35 U.S.C. 102 regimes: AIA (effective filing date on/after 2013-03-16) vs pre-AIA; statutory-bar window (>1 year before priority) cannot be
  antedated (pre-AIA 102(b)) or excepted (AIA 102(b)(1) grace period), so bar-date art is ranked as the strongest.
- Claim construction aids (Phillips / BRI in reexamination): the patentee's own definitions (lexicography), species recited in dependent
  claims (a prior-art species anticipates the genus; claim differentiation says the independent claim is broader), and 112(f)
  means-plus-function limitations, which are construed as the corresponding structure in the specification.
- Priority attack: a continuation-in-part only gets the parent's date for matter the parent supports; art dated between the
  parent and the CIP filing is reported separately as conditional.
- Public accessibility of non-patent literature (printed-publication requirement): web pages need a dated archive capture.
"""
import datetime as dt
import re

from . import net

AIA = "2013-03-16"


def _d(s):
    try:
        return dt.date.fromisoformat((s or "")[:10])
    except ValueError:
        return None


def dates(doc: dict) -> dict:
    pr = doc.get("priority") or doc.get("filed")
    p = _d(pr)
    bar = (p.replace(year=p.year - 1) if not (p.month == 2 and p.day == 29) else p.replace(year=p.year - 1, day=28)).isoformat() if p else None
    text = " ".join(x["text"] for x in doc.get("paras", [])[:6]).lower()
    cip = "continuation-in-part" in text or "continuation in part" in text
    regime = "EPC (absolute novelty, no grace period)" if doc.get("pn", "").startswith("EP") else ("AIA" if (pr or "") >= AIA else "pre-AIA")
    if regime.startswith("EPC"):
        bar = pr  # every disclosure before the priority date counts equally
    return {"priority": pr, "bar": bar, "filed": doc.get("filed"), "regime": regime, "cip": cip}


def strength(ref_date: str | None, dd: dict) -> tuple[str, float]:
    if not ref_date:
        return "date unverified", 0.85
    if dd["bar"] and ref_date[:10] < dd["bar"]:
        return "statutory bar (>1 yr before priority)", 1.05
    if ref_date[:10] < (dd["priority"] or "9"):
        return "before priority (inside 1-yr window)", 0.97
    return "after priority (conditional: priority attack)", 0.6


def definitions(doc: dict) -> dict:
    """Patentee lexicography: '"X" means/refers to/is defined as Y', 'as used herein, X ...'."""
    out = {}
    text = " ".join(p["text"] for p in doc.get("paras", []))
    pats = [r"[\"“]([a-z][a-z \-]{2,40})[\"”]\s*(?:,\s*as used herein,?\s*)?(?:means|refers to|is defined as|shall mean|includes|encompasses)\s+([^.;]{5,200})",
            r"as used herein,?\s+(?:the term\s+)?[\"“]?([a-z][a-z \-]{2,40})[\"”]?\s+(?:means|refers to|includes|encompasses|is)\s+([^.;]{5,200})"]
    for pat in pats:
        for m in re.finditer(pat, text, re.I):
            out.setdefault(m.group(1).lower().strip(), m.group(2).strip())
    return out


def species(claims: dict, term: str) -> list[str]:
    """Dependent-claim species of a genus term: 'wherein the <term> is/comprises a <species>'."""
    out = []
    for txt in claims.values():
        for m in re.finditer(rf"\bwherein\s+(?:the|said)\s+{re.escape(term)}\s+(?:is|comprises|includes|consists of)\s+(?:a|an|one of)?\s*([^,;.]{{3,60}})", txt, re.I):
            out.append(m.group(1).strip())
    return out[:4]


def is_mpf(text: str) -> bool:
    return bool(re.search(r"\bmeans\s+(?:for|to)\b", text, re.I)) or bool(re.search(r"\b(?:module|unit|mechanism|element)\s+(?:for|configured to)\b", text, re.I))


def wayback_first(url: str, before: str) -> str | None:
    """Earliest Internet Archive capture of a URL before the critical date (evidence of public accessibility)."""
    if not url or "doi.org" in url or "semanticscholar" in url or "arxiv.org" in url:
        return None
    data = net.get("https://web.archive.org/cdx/search/cdx", params={"url": url, "output": "json", "limit": 1, "to": before.replace("-", "")}, kind="json")
    if data and len(data) > 1:
        ts = data[1][1]
        return f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}"
    return None
