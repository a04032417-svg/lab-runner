"""Back-test on finished PATROLL contests: did the hunter rank the winning prior art? Ground truth = references named in Unified's winner posts."""
import json
import pathlib
import re

from bs4 import BeautifulSoup

from . import contests as K
from . import gpatent as G
from . import net

REF_RE = re.compile(r"\b(?:U\.?S\.?\s*(?:Patent\s*(?:No\.?\s*)?|Pat\.?\s*(?:No\.?\s*)?)?|US\s?)(RE\s?)?(\d{1,2},?\d{3},?\d{3}|\d{7,8})(?:\s?[AB][12])?\b"
                    r"|\b(US\s?20\d{2}/?\d{7})\b|\b((?:EP|WO|JP|DE|GB|FR|CN|KR)\s?\d{4,}[\w/]*)")


def _key(pn):
    return re.sub(r"[^A-Z0-9]", "", pn.upper()).rstrip("ABCEUS12")[:14]


def cases(limit=40):
    feed = K.winners_feed() or {}
    out = []
    for it in feed.get("items", [])[:limit]:
        html = net.get(it["link"])
        if not html:
            continue
        s = BeautifulSoup(html, "lxml")
        body = s.find("article") or s.find("main") or s
        text = re.sub(r"\s+", " ", body.get_text(" ", strip=True))
        m = re.search(r"U\.S\. Patent (?:No\. )?(RE ?)?([\d,]{7,11})", text)
        if not m:
            continue
        target = G.norm_pn("US" + (m.group(1) or "").strip() + m.group(2))
        cm = re.search(r"claims? (\d+)", text[max(0, m.start() - 200): m.end() + 200])
        refs = []
        for r in REF_RE.finditer(text):
            g = r.group(0)
            pn = G.norm_pn(("US" + (r.group(1) or "").strip() + r.group(2)) if r.group(2) else (r.group(3) or r.group(4) or g))
            if _key(pn) != _key(target) and pn not in refs:
                refs.append(pn)
        npl = [q.strip() for q in re.findall(r"[\"“]([^\"”]{12,160})[\"”]", text)]
        pdf = [a["href"] for a in body.find_all("a", href=True) if a["href"].lower().endswith(".pdf")]
        out.append({"post": it["link"], "title": it.get("title"), "target": target, "claim": int(cm.group(1)) if cm else None,
                    "refs": refs, "npl": npl[:6], "pdf": pdf[:2]})
    return out


def score(case, ranked, combos, ks=(5, 10, 20, 50)):
    want = {_key(r) for r in case["refs"]}
    got = [_key(d["pn"]) for d in ranked]
    res = {}
    for k in ks:
        res[f"hit@{k}"] = bool(want & set(got[:k]))
    pos = [i + 1 for i, g in enumerate(got) if g in want]
    res["first_rank"] = pos[0] if pos else None
    res["found_all"] = want <= set(got) if want else None
    res["combo_hit"] = any(want & {_key(x) for x in c["refs"]} for c in combos)
    return res


def save(path, rows):
    pathlib.Path(path).write_text(json.dumps(rows, indent=1))


FEATS = ("score", "mincov", "arr", "ppr", "nsrc")


def feats(d):
    return [d["score"], min(d["cov"]) if d["cov"] else 0, d.get("arr", 1.0), d.get("ppr", 0) * 100, len(d.get("sources", {}))]


def fit(rows_data, iters=3000, lr=0.3, l2=0.01):
    """Logistic calibration of P(reference is winning-quality) from back-test labels (winning refs = 1, other ranked refs = 0)."""
    import numpy as np
    X, y = [], []
    for case, data in rows_data:
        want = {_key(r) for r in case["refs"]}
        for d in data["top"]:
            X.append(feats(d))
            y.append(1.0 if _key(d["pn"]) in want else 0.0)
    if not X or sum(y) == 0:
        return None
    X, y = np.array(X), np.array(y)
    w, b = np.zeros(X.shape[1]), 0.0
    pos = y.mean()
    sw = np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos))
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = (p - y) * sw
        w -= lr * (X.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return {"w": w.round(4).tolist(), "b": round(float(b), 4), "features": FEATS, "n": len(y), "positives": int(y.sum())}
