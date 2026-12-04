"""Adversarial verification, legal grading and recall estimation.
- Anticipation (35 U.S.C. 102, Net MoneyIN v. VeriSign): one reference must disclose every limitation *arranged as in the claim*;
  evidence scattered across distant embodiments is flagged.
- Devil's-advocate checks the patent owner would raise: missing quantifiers ("at least two"), ordering/causal words ("in response to",
  "before"), negative limitations ("without"), NLI contradiction, and low claim-term coverage.
- Obviousness (35 U.S.C. 103, KSR v. Teleflex / Graham): combinations need a motivation to combine -> same field (CPC), citation link,
  or the same problem (abstract similarity); each pair gets a written rationale.
- Recall (capture-recapture, Chapman estimator): two independent channels (citation graph vs. text search) estimate how many strong
  references exist; search continues until estimated recall >= target.
"""
import re

import numpy as np

from . import rank as R

QUAL = [r"at least (?:one|two|three|\d+)", r"plurality", r"\b\d+(?:\.\d+)?\s?(?:%|percent|ms|seconds?|hz|mhz|ghz|bits?|bytes?)\b", r"in response to",
        r"prior to", r"\bbefore\b", r"\bafter\b", r"simultaneous(?:ly)?", r"automatic(?:ally)?", r"\bwithout\b", r"\bonly\b", r"real[- ]time", r"periodic(?:ally)?",
        r"wireless(?:ly)?", r"remote(?:ly)?", r"encrypt\w*", r"each of"]
SYN = {"in response to": ["upon", "when", "responsive", "triggered", "in reaction"], "prior to": ["before", "preceding"], "before": ["prior", "earlier", "first"],
       "after": ["subsequent", "then", "following", "once"],
       "plurality": ["multiple", "several", "two or more", "plural", "a number of"],
       "automatic": ["automatically", "without user"], "simultaneous": ["concurrent", "at the same time", "parallel"],
       "wireless": ["radio", "rf", "cellular", "wi-fi", "bluetooth"],
       "remote": ["remotely", "over a network", "distant"], "real-time": ["real time", "live", "immediately"], "periodic": ["periodically", "interval", "every"]}


def _num(loc):
    m = re.search(r"(\d+)", loc or "")
    return int(m.group(1)) if m else None


def checks(lim: dict, ev: dict | None) -> list[str]:
    if not ev:
        return ["no evidence"]
    flags = []
    t, q = lim["text"].lower(), ev["quote"].lower()
    for pat in QUAL:
        for m in re.finditer(pat, t):
            w = m.group(0)
            base = re.sub(r"(ly|ally)$", "", w)
            alts = [w, base] + SYN.get(w, []) + SYN.get(base, [])
            if not any(a in q for a in alts):
                flags.append(f"qualifier '{w}' not shown")
    terms = lim.get("terms", [])[:4]
    if terms:
        have = sum(1 for x in terms if x in q or any(s.lower() in q for s in lim.get("synmap", {}).get(x, [])) or all(w[:5] in q for w in x.split()))
        if have / len(terms) < 0.34:
            flags.append(f"low term coverage {have}/{len(terms)}")
    if ev.get("contra", 0) > 0.5:
        flags.append("NLI contradiction")
    return flags


def arrangement(ev: list) -> float:
    """1.0 when the evidence sits in one embodiment (close paragraphs), lower when spread out."""
    ns = sorted(n for n in (_num(e["loc"]) for e in ev if e and e["loc"].startswith("¶")) if n is not None)
    if len(ns) < 2:
        return 1.0
    span = ns[-1] - ns[0]
    return 1.0 if span <= 15 else 0.9 if span <= 40 else 0.8


def grade(d: dict, lims: list) -> str:
    body = [(c, f) for c, f, lim in zip(d["cov"], d["flags"], lims) if not lim["pre"]]
    if not body:
        return "C"
    weak = [c for c, f in body if c < 0.55 or any("not shown" in x or "contradiction" in x or "no evidence" in x for x in f)]
    if not weak and min(c for c, _ in body) >= 0.6 and d["arr"] >= 0.9 and d["date_ok"]:
        return "A"
    if len(weak) <= 1 and sum(c for c, _ in body) / len(body) >= 0.5:
        return "B"
    return "C"


def motivation(a: dict, b: dict, graph, emb_sim: float) -> tuple[float, str]:
    why, s = [], 0.0
    fa, fb = {c[:4] for c in a.get("cpc", [])}, {c[:4] for c in b.get("cpc", [])}
    if fa & fb:
        s += 0.4
        why.append(f"same technical field (CPC {sorted(fa & fb)[0]})")
    if graph.linked(a["pn"], b["pn"]):
        s += 0.35
        why.append("citation link between the references")
    if emb_sim >= 0.55:
        s += 0.25
        why.append(f"same problem addressed (abstract similarity {emb_sim:.2f})")
    return s, "; ".join(why) or "weak: no shared field, citation or problem"


def combos(ranked: list, lims: list, graph, top=10):
    pool = [d for d in ranked[:40] if d["grade"] != "A"] or ranked[:40]
    if len(pool) < 2:
        return []
    E = R.embed([(d["title"] + ". " + (d["ev"][0]["quote"] if d["ev"] and d["ev"][0] else "")) for d in pool])
    sims = E @ E.T
    out = []
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            a, b = pool[i], pool[j]
            v = [max(x, y) for x, y in zip(a["cov"], b["cov"])]
            base = R.doc_score(v, lims)
            if base - max(a["score"], b["score"]) <= 0.02:
                continue
            mot, why = motivation(a, b, graph, float(sims[i, j]))
            s = base * (0.8 + 0.2 * mot) - 0.03
            out.append({"refs": [a["pn"], b["pn"]], "score": round(s, 4), "cov": [round(x, 3) for x in v], "motivation": why,
                        "which": [a["pn"] if x >= y else b["pn"] for x, y in zip(a["cov"], b["cov"])]})
    return sorted(out, key=lambda x: -x["score"])[:top]


CITE_CH = ("cite:", "cocite", "chase", "fwd:", "graph")


def recall_estimate(ranked: list, cands: dict, thr: float) -> dict:
    rel = [d["pn"] for d in ranked if d["score"] >= thr]
    s1 = {p for p in rel if any(k.startswith(CITE_CH) for k in cands.get(p, {}).get("sources", {}))}
    s2 = {p for p in rel if any(not k.startswith(CITE_CH) for k in cands.get(p, {}).get("sources", {}))}
    n1, n2, m = len(s1), len(s2), len(s1 & s2)
    n_hat = (n1 + 1) * (n2 + 1) / (m + 1) - 1
    found = len(s1 | s2)
    ok = n1 > 0 and n2 > 0 and found >= 3  # one empty channel or a tiny set gives no usable estimate
    return {"relevant_found": found, "est_total": round(n_hat, 1), "est_recall": round(min(1.0, found / n_hat), 3) if ok and n_hat > 0 else None,
            "n_citation": n1, "n_search": n2, "overlap": m, "threshold": thr}


def chart(d: dict, lims: list) -> str:
    L = [f"### {d['pn']} — {d['title'][:110]}", f"date {d['date']} · {d['date_basis']} · grade **{d['grade']}** · score {d['score']:.3f} · {d['url']}", "",
         "| limitation | evidence | where | check |", "|---|---|---|---|"]
    for lim, e, f in zip(lims, d["ev"], d["flags"]):
        q = (e["quote"][:260].replace("|", "/") + "…") if e else "—"
        L.append(f"| {lim['id']} {lim['text'][:90]} | {q} | {e['loc'] if e else ''} | {'; '.join(f) or 'ok'} |")
    return "\n".join(L)


def calibrated(d: dict, coef: dict | None) -> float | None:
    if not coef:
        return None
    x = np.array([d["score"], min(d["cov"]) if d["cov"] else 0, d["arr"], d.get("ppr", 0) * 100, len(d["sources"])])
    z = coef["b"] + float(np.dot(np.array(coef["w"]), x))
    return round(1 / (1 + np.exp(-z)), 3)
