"""One contest end to end.
1 Target & law: dates/regime/bar date/CIP, claim chain, limitations, construction aids (definitions, dependent-claim species, 112(f) structure).
2 Harvest (independent channels): citation graph (backward, family, examiner, similar, co-citation through forward citers),
  Google Patents boolean concept-block search (with contemporary vocabulary from the cited art), Scholar, Semantic Scholar, Crossref, arXiv.
3 Stage A screen (title/abstract): dense + BM25 + channel prior + personalized PageRank, fused by reciprocal rank fusion.
4 Stage B evidence (full text): per-limitation hybrid passage retrieval -> cross-encoder -> NLI entailment/contradiction.
5 Verification: devil's-advocate flags, arrangement (one embodiment), date strength, grades A/B/C, KSR combinations with rationale.
6 Iterate (citation chasing + relevance feedback + deeper pages) until the capture-recapture recall estimate reaches the target.
"""
import json
import os
import pathlib
import re
import time
from collections import Counter

import numpy as np

from . import claims as C
from . import gpatent as G
from . import legal as LG
from . import net
from . import rank as R
from . import fulltext as FT
from . import verify as V
from .graph import CiteGraph

DEPTH = {"quick": dict(K=60, Q=16, FWD=5, K2=25, ROUNDS=1, MIN=40), "normal": dict(K=160, Q=40, FWD=12, K2=60, ROUNDS=3, MIN=150),
         "deep": dict(K=320, Q=60, FWD=25, K2=120, ROUNDS=5, MIN=270)}
RECALL_TARGET = float(os.environ.get("PT_RECALL", "0.9"))
REL_THR = 0.5
CALIB = pathlib.Path(__file__).parent.parent / "calib.json"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Hunt:
    def __init__(self, pn, claim=None, depth="normal", out="research/patroll/results"):
        self.pn, self.claim, self.cfg = G.norm_pn(pn), claim, DEPTH[depth]
        self.cands: dict[str, dict] = {}
        self.deep: dict[str, dict] = {}
        self.out = pathlib.Path(out)
        self.graph = CiteGraph(self.pn)
        self.excluded: set = set()
        self.excluded_titles: set = set()
        self.rounds = []
        self.coef = json.loads(CALIB.read_text()) if CALIB.exists() else None
        self.deadline = time.time() + 60 * self.cfg["MIN"]

    # ---------- eligibility ----------
    def cutoff(self):
        return self.dd["filed"] if self.dd["cip"] and self.dd["filed"] else self.dd["priority"]

    def eligible(self, c):
        pub, pr, cut = (c.get("published") or "")[:10], (c.get("priority") or "")[:10], self.cutoff()
        if pub and pub < cut:
            return True
        if c.get("pn", "").startswith("US") and pr and pr < cut:
            return True  # US patent: effective filing date is its prior-art date
        return not pub and not pr

    def add(self, c, source, w=1.0):
        pn = c.get("pn")
        if not pn or pn == self.pn or pn.startswith(self.pn[:9]) or not self.eligible(c):
            return
        if pn in self.excluded or (c.get("title") and c.get("title", "").lower() in self.excluded_titles):
            return  # PATROLL rule: art cited during prosecution (and its family) is not eligible
        cur = self.cands.setdefault(pn, {"pn": pn, "title": "", "text": "", "sources": Counter(), "kind": c.get("kind", "patent")})
        for k in ("title", "published", "priority", "url", "venue"):
            if c.get(k) and not cur.get(k):
                cur[k] = c[k]
        extra = c.get("abstract") or c.get("snippet") or ""
        if len(extra) > len(cur["text"]):
            cur["text"] = extra
        cur["sources"][source] += w

    # ---------- 1. target & construction ----------
    def target(self):
        d = G.fetch(self.pn)
        if not d:
            raise SystemExit(f"cannot fetch {self.pn}")
        self.doc, self.dd = d, LG.dates(d)
        self.critical = self.dd["priority"]
        if not self.claim:
            self.claim = min((n for n, t in d["claims"].items() if not re.search(r"\bclaims?\s+\d+", t[:250], re.I)), default=1)
        tf, spec_text = C.spec_tf(d), " ".join(p["text"] for p in d["paras"])
        defs = LG.definitions(d)
        own = R.passages({"paras": d["paras"]})
        self.lims = C.limitations(int(self.claim), d["claims"])
        for lim in self.lims:
            lim["terms"] = C.key_terms(lim["text"], tf, k=6)
            lim["synmap"] = {t: C.synonyms(t, spec_text) + LG.species(d["claims"], t) for t in lim["terms"][:3]}
            for t in lim["terms"][:3]:
                if t in defs:
                    lim["synmap"][t] += C.key_terms(defs[t], tf, k=3)
            lim["mpf"] = LG.is_mpf(lim["text"])
            if lim["mpf"] and own and lim["terms"]:
                sims = R.embed([p["text"] for p in own]) @ R.embed([lim["text"]], query=True)[0]
                lim["structure"] = own[int(np.argmax(sims))]["text"][:400]
                lim["synmap"][lim["terms"][0]] += C.key_terms(lim["structure"], tf, k=3)
            lim["syn"] = list(dict.fromkeys(x for t in lim["terms"][:3] for x in lim["synmap"][t]))[:10]
        for r in d.get("back", []) + d.get("back_family", []):
            self.graph.cite(self.pn, r["pn"])
            self.excluded.add(r["pn"])
            if r.get("title"):
                self.excluded_titles.add(r["title"].lower())
        self.excluded_titles |= {t.lower() for t in d.get("npl", [])}
        for r in d.get("fwd", []) + d.get("fwd_family", []):
            self.graph.cite(r["pn"], self.pn)
        log(f"target {self.pn} {self.dd} claim={self.claim} limitations={len(self.lims)} defs={len(defs)} cpc={d['cpc'][:4]}")

    # ---------- 2. harvest ----------
    def harvest_citations(self):
        from . import sources as S
        d = self.doc
        for r in d.get("similar", []):
            self.add(r, "cite:similar", 1.5)
        cited = d.get("back", []) + d.get("back_family", [])
        for r in sorted(cited, key=lambda x: not x.get("examiner"))[: self.cfg["FWD"] + 5]:
            cd = G.fetch(r["pn"])
            for b in (cd or {}).get("back", []) + (cd or {}).get("back_family", []):
                self.graph.cite(r["pn"], b["pn"])
                self.add(b, "cite:2hop", 2.0 * (1.5 if r.get("examiner") else 1))
            for s2 in (cd or {}).get("similar", [])[:8]:
                self.add(s2, "cite:similar2", 0.8)
        for t in d.get("npl", [])[:40]:
            for r in S.openalex(t[:200], self.cutoff(), n=3)[:1]:
                self.add(r, "cite:npl", 2.0)
        fwd = sorted(d.get("fwd", []) + d.get("fwd_family", []), key=lambda r: r.get("priority") or "9")[: self.cfg["FWD"]]
        for r in fwd:
            fd = G.fetch(r["pn"])
            if not fd:
                continue
            for b in fd.get("back", []) + fd.get("back_family", []):
                self.graph.cite(r["pn"], b["pn"])
                self.add(b, "cocite", 0.6)
            for s in fd.get("similar", [])[:10]:
                self.add(s, "fwd:similar", 0.4)
        log(f"citations: {len(self.cands)} candidates")

    def era_terms(self, k=8):
        """Contemporary vocabulary: distinctive terms in titles of the art cited against the target (written before the critical date)."""
        tf = Counter()
        for r in self.doc.get("back", []) + self.doc.get("back_family", []):
            tf.update(C.key_terms(r.get("title", ""), Counter(), k=4))
        have = {t for lim in self.lims for t in lim["terms"] + lim["syn"]}
        return [t for t, n in tf.most_common(30) if n >= 2 and t not in have][:k]

    def harvest_search(self, extra_terms=None, tag="gp", page=0, limit=None):
        qs = C.plan_queries(self.lims, self.doc["cpc"], extra_terms, max_q=limit or self.cfg["Q"])
        n0 = len(self.cands)
        for q in qs:
            for r in G.search(q, before=self.cutoff(), num=100, page=page):
                self.add(r, tag, 1.0)
        if not page:
            for q in qs[: max(4, len(qs) // 6)]:
                for r in G.search(q, before=self.cutoff(), num=50, scholar=True):
                    if r["kind"] == "npl":
                        self.add(r, tag + ":scholar", 1.0)
        log(f"{tag} p{page}: {len(qs)} queries -> +{len(self.cands) - n0} (total {len(self.cands)})")

    def harvest_npl(self):
        from . import sources as S
        n0 = len(self.cands)
        body = [lim for lim in self.lims if not lim["pre"]]
        qs = [" ".join(t for lim in body for t in lim["terms"][:2])] + [" ".join(lim["terms"][:3] + lim["syn"][:1]) for lim in body]
        for q in qs[:6]:
            for r in S.openalex(q, self.cutoff(), n=50):
                self.add(r, "openalex", 1.0)
        for q in qs[:2]:
            for r in S.semantic_scholar(q, self.cutoff(), limit=40):
                self.add(r, "s2", 1.0)
            for r in S.crossref(q, self.cutoff(), rows=40):
                self.add(r, "crossref", 0.8)
        for r in S.arxiv(" | ".join(t for lim in body[:4] for t in lim["terms"][:1]), self.cutoff()):
            self.add(r, "arxiv", 0.8)
        log(f"npl: +{len(self.cands) - n0}")

    # ---------- 3. stage A ----------
    def screen(self, keys):
        keys = [k for k in keys if k not in self.deep]
        if not keys:
            return []
        texts = [(self.cands[k]["title"] + ". " + self.cands[k]["text"]).strip() for k in keys]
        ce = R.embed(texts)
        q = R.embed([" ".join(lim["text"] for lim in self.lims)] + [lim["text"] for lim in self.lims], query=True)
        sims = ce @ q.T
        qt = [t for lim in self.lims for term in lim["terms"] + lim["syn"] for t in R.toks(term)]
        bm = R.bm25_scores([R.toks(t) for t in texts], qt)
        prior = np.array([sum(self.cands[k]["sources"].values()) for k in keys])
        ppr = self.graph.ppr()
        pg = np.array([ppr.get(k, 0.0) for k in keys])
        fused = R.rrf([list(np.argsort(-x)) for x in (sims[:, 0], sims[:, 1:].max(axis=1), bm, prior, pg)])
        return [keys[i] for i in sorted(fused, key=fused.get, reverse=True)]

    # ---------- 4-5. stage B + verification ----------
    def deep_score(self, keys):
        ppr = self.graph.ppr()
        for n, k in enumerate(keys):
            if time.time() > self.deadline:
                log("time budget reached, stopping deep scoring")
                break
            if n and n % 20 == 0:
                log(f"  deep {n}/{len(keys)} net={dict(net.STATS)}")
            c = self.cands[k]
            doc = None
            if c["kind"] == "patent":
                doc = G.fetch(k) or (FT.fetch(k) if FT.ENABLED and k.startswith("US") else None)
            if not doc:
                doc = {"pn": k, "title": c["title"], "abstract": c["text"], "paras": [], "claims": {}, "cpc": [], "back": []}
            for b in doc.get("back", []):
                self.graph.cite(k, b["pn"])
            cv = R.coverage(self.lims, doc)
            date = c.get("priority") if k.startswith("US") and c.get("priority") else (c.get("published") or doc.get("published") or doc.get("priority"))
            basis, factor = LG.strength(date, self.dd)
            if c["kind"] == "npl" and c.get("url") and not k.startswith(("DOI:", "S2:", "ARXIV:")):
                wb = LG.wayback_first(c["url"], self.cutoff())
                basis += f"; archive capture {wb}" if wb else "; no archive capture found"
            flags = [V.checks(lim, e) for lim, e in zip(self.lims, cv["ev"])]
            d = {"pn": k, "title": doc.get("title") or c["title"], "date": date, "date_basis": basis, "date_ok": factor >= 0.97,
                 "kind": c["kind"], "url": c.get("url") or f"https://patents.google.com/patent/{k}/en", "cpc": doc.get("cpc", []),
                 "cov": cv["cov"], "ev": cv["ev"], "flags": flags, "arr": V.arrangement(cv["ev"]), "ppr": round(ppr.get(k, 0.0), 6),
                 "coupling": self.graph.coupling(k), "sources": dict(c["sources"]), "back": [b for b in doc.get("back", []) if self.eligible(b)]}
            pen = 1 - 0.04 * sum(1 for f in flags for x in f if "not shown" in x or "contradiction" in x)
            d["score"] = round(R.doc_score(cv["cov"], self.lims) * factor * d["arr"] * max(0.7, pen), 4)
            d["grade"] = V.grade(d, self.lims)
            d["p_win"] = V.calibrated(d, self.coef)
            self.deep[k] = d
        log(f"deep-scored {len(keys)} (total {len(self.deep)})")

    def feedback_terms(self, top=10, k=8):
        have = {t for lim in self.lims for t in lim["terms"] + lim["syn"]}
        tf = Counter()
        for d in sorted(self.deep.values(), key=lambda x: -x["score"])[:top]:
            for e in d["ev"]:
                if e:
                    tf.update(C.key_terms(e["quote"], Counter(), k=10))
        return [t for t, _ in tf.most_common(40) if t not in have and len(t) > 3][:k]

    def ranked(self):
        return sorted(self.deep.values(), key=lambda x: -x["score"])

    # ---------- staged runs for the fetch farm ----------
    def stage0(self):
        """Harvest + screen; returns the patent documents stage B will need (fetched in parallel elsewhere)."""
        self.target()
        self.harvest_citations()
        self.harvest_search(self.era_terms())
        self.harvest_npl()
        order = self.screen(list(self.cands))
        return [k for k in order[: self.cfg["K"]] if self.cands[k]["kind"] == "patent"], order

    def stage1(self):
        """Stage 0 + deep scoring (from cache) + round-1 expansion; returns the next documents to fetch."""
        need, order = self.stage0()
        self.deep_score(order[: self.cfg["K"]])
        for d in self.ranked()[:15]:
            for b in d["back"]:
                self.add(b, "chase", 1.5)
        self.harvest_search(self.feedback_terms(), tag="gp:fb1")
        nxt = self.screen(list(self.cands))
        return [k for k in nxt[: self.cfg["K2"] * 2] if self.cands[k]["kind"] == "patent"]

    # ---------- 6. iterate to the recall target ----------
    def run(self):
        t0 = time.time()
        self.target()
        self.harvest_citations()
        self.harvest_search(self.era_terms())
        self.harvest_npl()
        self.deep_score(self.screen(list(self.cands))[: self.cfg["K"]])
        for r in range(1, self.cfg["ROUNDS"] + 1):
            est = V.recall_estimate(self.ranked(), self.cands, REL_THR)
            self.rounds.append({"round": r - 1, "candidates": len(self.cands), "deep": len(self.deep), **est})
            log(f"round {r - 1}: {est}")
            if (r > 1 and (est["est_recall"] or 0) >= RECALL_TARGET) or time.time() > self.deadline:
                break
            for d in self.ranked()[:15]:
                for b in d["back"]:
                    self.graph.cite(d["pn"], b["pn"])
                    self.add(b, "chase", 1.5)
            self.harvest_search(self.feedback_terms(), tag=f"gp:fb{r}")
            if r >= 2:
                self.harvest_search(None, tag=f"gp:page{r}", page=r - 1, limit=10)
            self.deep_score(self.screen(list(self.cands))[: self.cfg["K2"]])
        ranked = self.ranked()
        est = V.recall_estimate(ranked, self.cands, REL_THR)
        self.rounds.append({"round": "final", "candidates": len(self.cands), "deep": len(self.deep), **est})
        combos = V.combos(ranked, self.lims, self.graph)
        self.write(ranked, combos, est, time.time() - t0)
        return ranked, combos

    # ---------- output ----------
    def write(self, ranked, combos, est, secs):
        od = self.out / f"{self.pn}_c{self.claim}"
        od.mkdir(parents=True, exist_ok=True)
        src = Counter(s for c in self.cands.values() for s in c["sources"])
        grades = Counter(d["grade"] for d in ranked)
        data = {"target": {k: self.doc.get(k) for k in ("pn", "title", "priority", "filed", "published", "cpc")}, "claim": self.claim, "law": self.dd,
                "limitations": self.lims, "candidates": len(self.cands), "deep": len(self.deep), "sources": dict(src), "rounds": self.rounds,
                "recall": est, "grades": dict(grades), "net": dict(net.STATS), "seconds": round(secs), "top": ranked[:40], "combos": combos}
        (od / "data.json").write_text(json.dumps(data, indent=1, default=str))
        ids = [lim["id"] for lim in self.lims]
        dd = self.dd
        cip = " · CIP (conditional art reported)" if dd["cip"] else ""
        L = [f"# {self.pn} claim {self.claim} — {self.doc.get('title')}",
             f"priority **{dd['priority']}** · statutory-bar date {dd['bar']} · {dd['regime']}{cip} · CPC {', '.join(self.doc['cpc'][:4])}",
             f"candidates {len(self.cands)} · deep-scored {len(self.deep)} · {round(secs / 60)} min · grades {dict(grades)}",
             f"estimated recall {est['est_recall']} (strong refs {est['relevant_found']} of ~{est['est_total']}; "
             f"citation {est['n_citation']}, search {est['n_search']}, both {est['overlap']})", "", "## Limitations"]
        L += [f"- **{lim['id']}**{' (112(f))' if lim.get('mpf') else ''} {lim['text'][:220]}  \n  terms: {', '.join(lim['terms'])} | syn: {', '.join(lim['syn'][:8])}"
              for lim in self.lims]
        L += ["", "## Ranked references", "| # | ref | grade | date | score | P(win) | " + " | ".join(ids) + " | title |", "|" + "---|" * (len(ids) + 7)]
        for i, d in enumerate(ranked[:25], 1):
            pw = d["p_win"] if d["p_win"] is not None else "-"
            covs = " | ".join(f"{c:.2f}" for c in d["cov"])
            L.append(f"| {i} | {d['pn']} | {d['grade']} | {d['date'] or '?'} | {d['score']:.3f} | {pw} | {covs} | {d['title'][:60]} |")
        L += ["", "## Combinations (35 U.S.C. 103)"] + [f"- {' + '.join(c['refs'])}: {c['score']:.3f} · cov {c['cov']} · motivation: {c['motivation']}" for c in combos]
        L += ["", "## Draft charts"]
        for d in ranked[:3]:
            L += [V.chart(d, self.lims), ""]
        for c in combos[:2]:
            a, b = self.deep[c["refs"][0]], self.deep[c["refs"][1]]
            pick = [(a if w == a["pn"] else b, i) for i, w in enumerate(c["which"])]
            mix = dict(a, pn=" + ".join(c["refs"]), title="combination", grade="combo", score=c["score"], date=f"{a['date']} / {b['date']}",
                       date_basis=c["motivation"], url="", ev=[x["ev"][i] for x, i in pick], flags=[x["flags"][i] for x, i in pick])
            L += [V.chart(mix, self.lims), ""]
        (od / "report.md").write_text("\n".join(L))
        log(f"wrote {od}")
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
                f.write("\n".join(L[:45]) + "\n")
