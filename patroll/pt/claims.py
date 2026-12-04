"""Claim decomposition into limitations, term weighting, query expansion and query planning."""
import itertools
import math
import re
from collections import Counter

try:
    from wordfreq import zipf_frequency
except ImportError:  # offline tests
    def zipf_frequency(w, lang):
        return 4.0

BOILER = set("""a an the said wherein whereby which that is are be being been to of in on for with by from at as or and each one more least plurality
first second third fourth further having including comprising comprises comprise comprised configured adapted operable such based via into within upon its their
it thereof therein thereby where when whether same other another least respective respectively corresponding predetermined associated using used
plurality set group portion substantially least performing perform performed providing provide provided determining determine determined receiving
receive received generating generate generated causing cause step steps claim claims according""".split())
GENERIC = set("method system apparatus means device data information signal unit element module component".split())
WORD = re.compile(r"[A-Za-z][A-Za-z0-9\-/]+")

# Terminology drift: modern claim words -> how older documents described the same thing.
ERA = {
    "smartphone": ["mobile telephone", "cellular telephone", "PDA", "handheld computer", "mobile terminal"],
    "mobile device": ["portable terminal", "handheld device", "PDA", "cellular phone", "wireless terminal"],
    "app": ["application program", "applet", "client software"], "application": ["program", "software module", "applet"],
    "cloud": ["remote server", "network storage", "server farm", "application service provider"],
    "touchscreen": ["touch panel", "touch-sensitive display", "pen input"], "tablet": ["pen computer", "slate", "portable computer"],
    "social network": ["online community", "buddy list", "bulletin board"], "streaming": ["real-time transmission", "continuous media", "multicast"],
    "user equipment": ["mobile station", "terminal", "subscriber unit"], "base station": ["access point", "node b", "cell site"],
    "iot": ["home automation", "networked appliance", "telemetry", "embedded device"], "sensor": ["detector", "transducer"],
    "server": ["host computer", "remote computer"], "website": ["web page", "home page", "html document"], "web page": ["html document", "hypertext page"],
    "notification": ["alert", "message", "page"], "push": ["broadcast", "unsolicited message"], "gps": ["satellite positioning", "location determination"],
    "location": ["position", "geographic coordinates"], "wireless": ["radio", "cellular", "rf"], "authentication": ["verification", "login", "password check"],
    "encryption": ["cipher", "scrambling", "cryptographic"], "database": ["data store", "repository", "table"], "user interface": ["display screen", "gui", "menu"],
    "message": ["packet", "frame", "notification"], "vehicle": ["automobile", "car"], "camera": ["image sensor", "video recorder"],
    "email": ["electronic mail"], "virtual": ["emulated", "simulated"], "machine learning": ["neural network", "adaptive", "trained classifier"],
}


def claim_full(num: int, claims: dict) -> list[tuple[int, str]]:
    """Chain of (claim number, text) from the independent root down to claim `num`."""
    chain, seen = [], set()
    while num in claims and num not in seen:
        seen.add(num)
        txt = claims[num]
        chain.append((num, txt))
        m = re.search(r"\b(?:of|in|to|by)\s+claims?\s+(\d+)", txt[:250], re.I)
        if not m:
            break
        num = int(m.group(1))
    return list(reversed(chain))


def split(num: int, text: str) -> list[dict]:
    t = re.sub(r"^\s*\d+\s*\.\s*", "", text).strip()
    m = re.search(r"\b(comprising|comprises|consisting of|including|includes|characterized in that|the improvement comprising|which comprises)\b\s*:?", t, re.I)
    pre, body = (t[: m.end()], t[m.end():]) if m and m.start() < 700 else ("", t)
    parts = [p.strip(" ;,.:") for p in re.split(r";\s*(?:and\s+)?", body) if len(p.strip(" ;,.:")) > 3]
    if len(parts) <= 1 and len(body) > 320:
        parts = [p.strip(" ,.") for p in re.split(r",\s*(?=(?:wherein|whereby|and wherein|such that)\b)", body) if len(p.strip()) > 3]
    out = []
    for p in parts:
        if len(p) > 480 and " wherein " in p:
            a, *rest = p.split(" wherein ")
            out += [a.strip()] + ["wherein " + r.strip() for r in rest]
        else:
            out.append(p)
    lims = [{"id": f"{num}[pre]", "text": pre, "pre": True}] if pre else []
    lims += [{"id": f"{num}[{chr(97 + i)}]", "text": p, "pre": False} for i, p in enumerate(out)]
    return lims


def limitations(claim_num: int, claims: dict) -> list[dict]:
    out = []
    for i, (n, txt) in enumerate(claim_full(claim_num, claims)):
        if i > 0:
            txt = re.sub(r"^\s*\d*\s*\.?\s*(?:the|a|an)\s.{0,120}?\bclaims?\s+\d+\s*,?\s*", "", txt, flags=re.I)
        lims = split(n, txt)
        if i > 0:  # dependent claim: drop the "The method of claim 1" preamble
            lims = [x for x in lims if not x["pre"]] or [{"id": f"{n}[a]", "text": re.sub(r"^.*?claims?\s+\d+,?\s*", "", txt, flags=re.I), "pre": False}]
        out += lims
    return out


def _spec(w):
    return max(0.0, 6.8 - zipf_frequency(w, "en"))


def key_terms(text: str, spec_tf: Counter, k: int = 8) -> list[str]:
    toks = [w.lower().strip("-/") for w in WORD.findall(text)]
    cands = Counter()
    for n in (1, 2, 3):
        for i in range(len(toks) - n + 1):
            g = toks[i:i + n]
            if any(x in BOILER or len(x) < 3 for x in g) or (n == 1 and g[0] in GENERIC):
                continue
            cands[" ".join(g)] += 1
    scored = []
    for term in cands:
        ws = term.split()
        s = sum(_spec(w) for w in ws) / len(ws) * (1 + math.log1p(spec_tf.get(term, 0))) * (1.35 if len(ws) > 1 else 1.0)
        scored.append((s, term))
    out = []
    for _s, term in sorted(scored, reverse=True):
        if any(term in o or o in term for o in out) and len(out) >= 3:
            continue
        out.append(term)
        if len(out) >= k:
            break
    return out


def spec_tf(doc: dict) -> Counter:
    tf = Counter()
    text = " ".join(p["text"] for p in doc.get("paras", [])) + " " + doc.get("abstract", "")
    toks = [w.lower() for w in WORD.findall(text)]
    for n in (1, 2, 3):
        tf.update(" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1))
    return tf


def synonyms(term: str, spec_text: str) -> list[str]:
    syn = list(ERA.get(term, []))
    for key, vals in ERA.items():
        if key != term and re.search(rf"\b{re.escape(key)}\b", term):
            syn += vals[:2]
    low = spec_text.lower()
    for m in re.finditer(rf"\b{re.escape(term)}s?\b(.{{0,120}})", low):
        tail = m.group(1)
        mm = re.match(r"\s*\(([a-z0-9\- ]{2,30})\)", tail)
        if mm:
            syn.append(mm.group(1))
        mm = re.search(r"(?:such as|e\.g\.,?|for example,?|including|i\.e\.,?)\s+([^.;:()]{4,110})", tail)
        if mm:
            syn += [x.strip(" ,") for x in re.split(r",|\bor\b|\band\b", mm.group(1)) if 3 < len(x.strip()) < 40]
        if len(syn) > 10:
            break
    seen, out = set(), []
    for s in syn:
        s = re.sub(r"^(a|an|the)\s+", "", s.strip())
        if s and s != term and s not in seen and len(s.split()) <= 4:
            seen.add(s)
            out.append(s)
    return out[:6]


def _group(terms: list[str]) -> str:
    terms = list(dict.fromkeys(t.replace('"', "") for t in terms if t))
    return "(" + " OR ".join(f'"{t}"' if " " in t else t for t in terms) + ")"


def concepts(lim: dict, n: int = 2) -> list[str]:
    """Concept blocks of one limitation: each block = a key term OR its synonyms (classic block search)."""
    out = []
    for t in lim["terms"][:n]:
        out.append(_group([t] + lim.get("synmap", {}).get(t, [])[:4]))
    return out


def plan_queries(lims: list[dict], cpc: list[str], extra_terms: list[str] | None = None, max_q: int = 40) -> list[list[str]]:
    """Boolean queries for Google Patents: concept blocks of different limitations AND-ed (pairs, triples), CPC-restricted variants, feedback terms."""
    body = [lim for lim in lims if lim["terms"] and not lim["pre"]]
    main = [concepts(lim, 1)[0] for lim in body]
    second = [c for lim in body for c in concepts(lim, 2)[1:]]
    main_cpc = sorted({c.split("/")[0] for c in cpc})[:3]
    qs = [[a, b] for a, b in itertools.combinations(main, 2)]
    qs += [[a, b, c] for a, b, c in itertools.combinations(main[:6], 3)]
    qs += [[m, f"(CPC={c})"] for m in main for c in main_cpc[:2]]
    qs += [[a, b] for a in second for b in main if a != b][:12]
    if extra_terms:
        qs += [[_group([a]), _group([b])] + ([f"(CPC={main_cpc[0]})"] if main_cpc else []) for a, b in itertools.combinations(extra_terms[:6], 2)]
        qs += [[_group([a]), m] for a in extra_terms[:4] for m in main[:3]]
    seen, out = set(), []
    for q in qs:
        k = "|".join(sorted(q))
        if k not in seen:
            seen.add(k)
            out.append(q)
    return out[:max_q]
