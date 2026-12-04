"""HTTP with a disk cache, per-host pacing and retries. Cache survives runs via actions/cache."""
import hashlib
import json
import os
import pathlib
import random
import time
from collections import Counter

import httpx

CACHE = pathlib.Path(os.environ.get("PT_CACHE", ".pt_cache"))
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
STATS = Counter()
_last: dict[str, float] = {}
_client = None
GAP = {"patents.google.com": 4.0, "patents.justia.com": 1.5, "api.openalex.org": 0.3, "api.semanticscholar.org": 1.5, "api.crossref.org": 0.3, "export.arxiv.org": 3.0}
TRIES = {"patents.google.com": 3, "api.semanticscholar.org": 3}
_fail: Counter = Counter()


def client():
    global _client
    if _client is None:
        _client = httpx.Client(headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"}, timeout=45, follow_redirects=True)
    return _client


def get(url, params=None, kind="text", ttl_days=60, tries=None, headers=None):
    key = hashlib.sha1((url + json.dumps(params or {}, sort_keys=True)).encode()).hexdigest()
    path = CACHE / key[:2] / key
    if path.exists() and time.time() - path.stat().st_mtime < ttl_days * 86400:
        STATS["cache_hit"] += 1
        data = path.read_text()
        return json.loads(data) if kind == "json" else data
    host = httpx.URL(url).host
    tries = tries or TRIES.get(host, 4)
    if _fail[host] >= 6:  # circuit breaker: the host is throttling us -> one long pause, slower pace afterwards
        STATS[f"{host}:cooldown"] += 1
        time.sleep(150)
        _fail[host] = 0
        GAP[host] = min(8.0, GAP.get(host, 0.5) * 1.6)
    for i in range(tries):
        wait = GAP.get(host, 0.5) - (time.time() - _last.get(host, 0))
        if wait > 0:
            time.sleep(wait)
        _last[host] = time.time()
        try:
            r = client().get(url, params=params, headers=headers)
        except httpx.HTTPError:
            STATS[f"{host}:neterr"] += 1
            time.sleep(2 ** i + random.random())
            continue
        STATS[f"{host}:{r.status_code}"] += 1
        if r.status_code == 200:
            _fail[host] = 0
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(r.text)
            if kind == "json":
                try:
                    return r.json()
                except ValueError:
                    return None
            return r.text
        if r.status_code in (403, 429, 500, 502, 503, 504):
            _fail[host] += 1
            GAP[host] = min(8.0, GAP.get(host, 0.5) * 1.25)
            time.sleep(min(30, 5 * 2 ** i) + random.random() * 3)
            continue
        return None
    return None
