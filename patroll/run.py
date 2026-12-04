"""PATROLL prior-art hunter.
  python research/patroll/run.py probe                 # check every data source, save samples
  python research/patroll/run.py contests [--matrix]   # list open contests (matrix JSON for Actions)
  python research/patroll/run.py hunt US7525938 [--claim 1] [--depth normal]
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from pt import contests as K  # noqa: E402
from pt import gpatent as G  # noqa: E402
from pt import net  # noqa: E402
from pt import sources as S  # noqa: E402

RES = pathlib.Path(__file__).parent / "results"


def probe():
    RES.mkdir(parents=True, exist_ok=True)
    rep = {}
    cs = K.open_contests(raw_out=RES / "contests_raw.json")
    rep["contests"] = cs
    K.winners_feed(raw_out=RES / "winners_raw.json")
    pn = cs[0]["patent"] if cs else "US7525938"
    d = G.fetch(pn)
    keep = ("pn", "title", "priority", "filed", "published", "cpc")
    rep["patent"] = {k: (v if k in keep else len(v) if isinstance(v, (list, dict, str)) else v) for k, v in (d or {}).items()}
    if d:
        rep["claim1"] = (d["claims"].get(1) or "")[:600]
        rep["back_sample"] = d["back"][:3]
        rep["para_sample"] = d["paras"][:2]
    rep["search"] = G.search(['("session" OR "call")', '("control")'], before="2003-01-01", num=10)[:5]
    rep["search_scholar"] = G.search(['("session control")'], before="2003-01-01", num=10, scholar=True)[:5]
    rep["s2"] = S.semantic_scholar("session initiation protocol call control", "2003-01-01", limit=5)[:3]
    rep["crossref"] = S.crossref("session initiation protocol call control", "2003-01-01", rows=5)[:3]
    rep["arxiv"] = S.arxiv("session | protocol", "2003-01-01", n=5)[:3]
    rep["net"] = dict(net.STATS)
    (RES / "probe.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep["net"]), len(cs), "contests")


def probe2():
    """Diagnostics for search back-ends: status code + body head for each variant."""
    import urllib.parse

    import httpx
    c = httpx.Client(headers={"User-Agent": net.UA, "Accept-Language": "en-US,en;q=0.9"}, timeout=40, follow_redirects=True)
    rep = {}

    def hit(name, method, url, **kw):
        try:
            r = c.request(method, url, **kw)
            rep[name] = {"status": r.status_code, "head": r.text[:400], "hdr": {k: v for k, v in r.headers.items() if k.lower() in ("content-type", "x-access-token")}}
            return r
        except Exception as e:  # noqa: BLE001
            rep[name] = {"error": repr(e)[:300]}

    inner = {"v1": urllib.parse.urlencode([("q", '("session" OR "call")'), ("before", "priority:20030101"), ("num", "10")]),
             "v2": "q=(%22session%22+OR+%22call%22)&before=priority:20030101&num=10",
             "v3": "q=session+gateway&num=10"}
    for k, v in inner.items():
        hit("gp_" + k, "GET", "https://patents.google.com/xhr/query", params={"url": v, "exp": ""})
        hit("gp_" + k + "_ref", "GET", "https://patents.google.com/xhr/query", params={"url": v, "exp": ""},
            headers={"Referer": "https://patents.google.com/?" + v, "Accept": "application/json, text/plain, */*"})
    r = hit("ppubs_session", "POST", "https://ppubs.uspto.gov/dirsearch-public/users/me/session", json=-1)
    tok = r.headers.get("x-access-token") if r is not None else None
    case = None
    try:
        case = r.json()["userCase"]["caseId"]
    except Exception:  # noqa: BLE001
        pass
    q = '(gateway AND "packet data protocol" AND session).clm. AND @ad<"20031217"'
    body = {"start": 0, "pageCount": 20, "sort": "date_publ desc", "docFamilyFiltering": "familyIdFiltering", "searchType": 1, "familyIdEnglishOnly": True,
            "familyIdFirstPreferred": "US-PGPUB", "familyIdSecondPreferred": "USPAT", "familyIdThirdPreferred": "FPRS", "showDocPerFamilyPref": "showEnglish",
            "queryId": 0, "tagDocSearch": False,
            "query": {"caseId": case, "hl_snippets": "2", "op": "OR", "q": q, "queryName": q, "highlights": "1", "qt": "brs", "spellCheck": False,
                      "viewName": "tile", "plurals": True, "britishEquivalents": True, "searchType": 1, "ignorePersist": True, "userEnteredQuery": q,
                      "databaseFilters": [{"databaseName": db, "countryCodes": []} for db in ("US-PGPUB", "USPAT", "USOCR")]}}
    hit("ppubs_search", "POST", "https://ppubs.uspto.gov/dirsearch-public/searches/searchWithBeFamily", json=body, headers={"X-Access-Token": tok or ""})
    fpo = {"sort": "relevance", "srch": "top", "query_txt": "ACLM/(session AND gateway)", "patents_us": "on"}
    hit("fpo", "GET", "https://www.freepatentsonline.com/result.html", params=fpo)
    hit("contest_detail", "GET", "https://patroll.unifiedpatents.com/api/contests/Qb4GajjeRctNu5F3u")
    hit("gp_page", "GET", "https://patents.google.com/patent/US7525938B2/en")
    if rep.get("gp_page", {}).get("status") == 200:
        from bs4 import BeautifulSoup
        html = c.get("https://patents.google.com/patent/US7525938B2/en").text
        sdoc = BeautifulSoup(html, "lxml")
        rep["gp_itemprops"] = sorted({t.get("itemprop") for t in sdoc.find_all(attrs={"itemprop": True})})
        d = sdoc.find("section", attrs={"itemprop": "description"})
        rep["gp_desc_head"] = str(d)[:1500] if d else None
        rep["gp_desc_classes"] = sorted({" ".join(x.get("class")) for x in (d.find_all(class_=True) if d else [])})[:30]
    (RES / "probe2.json").write_text(json.dumps(rep, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe", "probe2", "contests", "hunt", "cases", "bench", "shard", "watch", "prep", "prep2", "fetch"])
    ap.add_argument("patent", nargs="?")
    ap.add_argument("--claim", type=int)
    ap.add_argument("--depth", default="normal")
    ap.add_argument("--matrix", action="store_true")
    ap.add_argument("--shards", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=8)
    ap.add_argument("--file", default="")
    a = ap.parse_args()
    if a.cmd == "probe":
        probe()
    elif a.cmd == "probe2":
        probe2()
    elif a.cmd == "contests":
        RES.mkdir(parents=True, exist_ok=True)
        cs = K.open_contests(raw_out=RES / "contests_raw.json")
        if a.shards:
            n = max(1, min(24, len(cs)))
            print("shards=" + json.dumps(list(range(n))))
            print("cells=" + json.dumps([{"shard": i, "part": p} for i in range(n) for p in range(a.parts)], separators=(",", ":")))
        elif a.matrix:
            jobs = [{"patent": c["patent"], "claim": str(c["claims"][0] or "")} for c in cs]
            print("matrix=" + json.dumps(jobs, separators=(",", ":")))
        else:
            print(json.dumps(cs, indent=1))
    elif a.cmd == "cases":
        from pt import bench as B
        cs = B.cases()
        (RES / "bench_cases.json").write_text(json.dumps(cs, indent=1))
        jobs = [{"patent": c["target"], "claim": str(c["claim"] or "")} for c in cs if c["refs"]]
        print("matrix=" + json.dumps(jobs[: int(a.patent or 12)], separators=(",", ":")) if a.matrix else json.dumps(cs, indent=1))
    elif a.cmd == "bench":
        from pt import bench as B
        rows = []
        for c in json.loads((RES / "bench_cases.json").read_text()):
            f = RES / f"{c['target']}_c{c['claim'] or ''}" / "data.json"
            hits = list(RES.glob(f"{c['target']}_c*/data.json"))
            if not f.exists() and hits:
                f = hits[0]
            if f.exists():
                d = json.loads(f.read_text())
                rows.append({**c, **B.score(c, d["top"], d["combos"])})
        B.save(RES / "bench_score.json", rows)
        pairs = []
        for c in json.loads((RES / "bench_cases.json").read_text()):
            for f in RES.glob(f"{c['target']}_c*/data.json"):
                pairs.append((c, json.loads(f.read_text())))
        coef = B.fit(pairs)
        if coef:
            (pathlib.Path(__file__).parent / "calib.json").write_text(json.dumps(coef, indent=1))
            print("calibration", coef)
        n = len(rows) or 1
        print({k: round(sum(1 for r in rows if r.get(k)) / n, 2) for k in ("hit@5", "hit@10", "hit@20", "hit@50", "combo_hit")}, "cases", len(rows))
    elif a.cmd in ("prep", "prep2"):
        from pt.pipeline import Hunt
        cs = sorted(K.open_contests(), key=lambda c: (c["expires"], c["patent"]))
        if a.shard < len(cs):
            c = cs[a.shard]
            h = Hunt(c["patent"], c["claims"][0], a.depth, out=str(RES))
            need = h.stage0()[0] if a.cmd == "prep" else h.stage1()
            pathlib.Path(a.file).write_text(json.dumps(need))
    elif a.cmd == "fetch":
        need = json.loads(pathlib.Path(a.file).read_text()) if pathlib.Path(a.file).exists() else []
        for pn in need[a.part:: a.parts]:
            G.fetch(pn)
    elif a.cmd in ("shard", "watch"):
        RES.mkdir(parents=True, exist_ok=True)
        if a.cmd == "watch" or a.shard == 0:
            from pt import watch as W
            (RES / "watch.json").write_text(json.dumps(W.run(), indent=1, default=str))
        if a.cmd == "shard":
            cs = sorted(K.open_contests(raw_out=RES / "contests_raw.json"), key=lambda c: (c["expires"], c["patent"]))
            if a.shard < len(cs):
                from pt.pipeline import Hunt
                c = cs[a.shard]
                Hunt(c["patent"], c["claims"][0], a.depth, out=str(RES)).run()
    else:
        from pt.pipeline import Hunt
        Hunt(a.patent, a.claim, a.depth, out=str(RES)).run()


if __name__ == "__main__":
    main()
