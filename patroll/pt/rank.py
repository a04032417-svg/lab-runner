"""Scoring: hybrid BM25 + dense retrieval, cross-encoder rerank, NLI entailment, per-limitation coverage and 2-reference combinations."""
import math
import os
import re

import numpy as np

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None

NO_MODELS = os.environ.get("PT_NO_MODELS") == "1"
EMB_NAME = os.environ.get("PT_EMB", "BAAI/bge-small-en-v1.5")
RR_NAME = os.environ.get("PT_RERANK", "BAAI/bge-reranker-base")
NLI_NAME = os.environ.get("PT_NLI", "cross-encoder/nli-deberta-v3-small")
QPFX = "Represent this sentence for searching relevant passages: "
_m = {}
TOK = re.compile(r"[a-z0-9]+")


def toks(t):
    return TOK.findall((t or "").lower())


def _load(kind):
    if NO_MODELS:
        return None
    if kind not in _m:
        from sentence_transformers import CrossEncoder, SentenceTransformer
        _m[kind] = {"emb": lambda: SentenceTransformer(EMB_NAME, device="cpu"), "rr": lambda: CrossEncoder(RR_NAME, device="cpu", max_length=512),
                    "nli": lambda: CrossEncoder(NLI_NAME, device="cpu", max_length=512)}[kind]()
    return _m[kind]


def embed(texts, query=False):
    m = _load("emb")
    if m is None:  # offline fallback: hashed bag of words
        v = np.zeros((len(texts), 512), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in toks(t):
                v[i, hash(w) % 512] += 1
        n = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.maximum(n, 1e-9)
    return m.encode([(QPFX + t) if query else t for t in texts], batch_size=64, normalize_embeddings=True, show_progress_bar=False)


def rerank(pairs):
    m = _load("rr")
    if m is None or not pairs:
        return [len(set(toks(a)) & set(toks(b))) / (1 + len(set(toks(a)))) for a, b in pairs]
    return [1 / (1 + math.exp(-float(x))) for x in m.predict(pairs, batch_size=32, show_progress_bar=False)]


def entail(pairs):
    """pairs = (premise passage, hypothesis limitation) -> [(P(entailment), P(contradiction))]."""
    m = _load("nli")
    if m is None or not pairs:
        return [(0.0, 0.0)] * len(pairs)
    logits = np.array(m.predict(pairs, batch_size=32, show_progress_bar=False))
    lab = {v.lower(): k for k, v in m.model.config.id2label.items()}
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    p = e / e.sum(axis=1, keepdims=True)
    return [(float(r[lab.get("entailment", 1)]), float(r[lab.get("contradiction", 0)])) for r in p]


def bm25_scores(corpus_tokens, query_tokens):
    if BM25Okapi is None or not corpus_tokens:
        return np.zeros(len(corpus_tokens))
    return np.array(BM25Okapi(corpus_tokens).get_scores(query_tokens))


def rrf(rank_lists, k=60):
    s = {}
    for rl in rank_lists:
        for r, key in enumerate(rl):
            s[key] = s.get(key, 0) + 1 / (k + r + 1)
    return s


def passages(doc: dict, max_words=170, overlap=40) -> list[dict]:
    out = []
    if doc.get("abstract"):
        out.append({"loc": "Abstract", "text": doc["abstract"]})
    buf, loc = [], None
    for p in doc.get("paras", []):
        w = p["text"].split()
        if len(w) > max_words:
            for i in range(0, len(w), max_words - overlap):
                out.append({"loc": f"¶{p['n']}", "text": " ".join(w[i:i + max_words])})
            continue
        buf += w
        loc = loc or p["n"]
        if len(buf) >= 45:
            out.append({"loc": f"¶{loc}" + ("" if loc == p["n"] else f"-{p['n']}"), "text": " ".join(buf)})
            buf, loc = [], None
    if buf:
        out.append({"loc": f"¶{loc}", "text": " ".join(buf)})
    for n, c in sorted((doc.get("claims") or {}).items()):
        out.append({"loc": f"claim {n}", "text": c[:1500]})
    if not out and doc.get("snippet"):
        out.append({"loc": "snippet", "text": doc["snippet"]})
    return out


def coverage(lims: list[dict], doc: dict, k_pass=4) -> dict:
    """Per limitation: best supporting passage, rerank score, entailment, combined coverage in [0,1]."""
    ps = passages(doc)
    if not ps:
        return {"cov": [0.0] * len(lims), "ev": [None] * len(lims)}
    ptoks = [toks(p["text"]) for p in ps]
    pe = embed([p["text"] for p in ps])
    le = embed([lim["text"] for lim in lims], query=True)
    dense = le @ pe.T
    cand = []
    for i, lim in enumerate(lims):
        q = toks(lim["text"]) + [t for term in lim.get("terms", []) for t in toks(term)] + [t for s in lim.get("syn", []) for t in toks(s)]
        b = bm25_scores(ptoks, q)
        order = rrf([list(np.argsort(-b)[:12]), list(np.argsort(-dense[i])[:12])])
        cand.append(sorted(order, key=order.get, reverse=True)[:k_pass])
    pairs = [(lims[i]["text"], ps[j]["text"]) for i in range(len(lims)) for j in cand[i]]
    rr = rerank(pairs)
    best, it = [], 0
    for i in range(len(lims)):
        sc = rr[it:it + len(cand[i])]
        it += len(cand[i])
        j = cand[i][int(np.argmax(sc))] if sc else None
        best.append((j, max(sc) if sc else 0.0))
    ent = entail([(ps[j]["text"], lims[i]["text"]) for i, (j, _) in enumerate(best) if j is not None])
    cov, ev, e_it = [], [], 0
    for j, s in best:
        if j is None:
            cov.append(0.0)
            ev.append(None)
            continue
        e, ctr = ent[e_it]
        e_it += 1
        c = 0.65 * s + 0.35 * e if not NO_MODELS else s
        cov.append(round(c, 4))
        ev.append({"loc": ps[j]["loc"], "quote": ps[j]["text"][:700], "rerank": round(float(s), 4), "entail": round(e, 4), "contra": round(ctr, 4)})
    return {"cov": cov, "ev": ev}


def doc_score(cov, lims):
    w = [0.4 if lim["pre"] else 1.0 for lim in lims]
    body = [c for c, lim in zip(cov, lims) if not lim["pre"]] or cov
    mean = sum(c * x for c, x in zip(cov, w)) / max(sum(w), 1e-9)
    return round(mean * (0.45 + 0.55 * min(body)), 4)


def combos(docs: list[dict], lims: list[dict], top=10):
    out = []
    pool = docs[:40]
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            a, b = pool[i], pool[j]
            v = [max(x, y) for x, y in zip(a["cov"], b["cov"])]
            gain = doc_score(v, lims) - max(a["score"], b["score"])
            if gain <= 0.02:
                continue
            same_field = bool(set(c.split("/")[0] for c in a.get("cpc", [])) & set(c.split("/")[0] for c in b.get("cpc", [])))
            s = doc_score(v, lims) - 0.04 + (0.02 if same_field else 0)
            out.append({"refs": [a["pn"], b["pn"]], "score": round(s, 4), "cov": [round(x, 3) for x in v],
                        "which": [a["pn"] if x >= y else b["pn"] for x, y in zip(a["cov"], b["cov"])]})
    return sorted(out, key=lambda x: -x["score"])[:top]
