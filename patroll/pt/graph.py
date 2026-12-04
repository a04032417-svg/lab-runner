"""Citation-network analysis around the target: personalized PageRank, co-citation and bibliographic coupling.
Examiners and later applicants cite what is technically closest, so documents structurally near the target in the citation
graph are more likely to be close prior art even when their wording differs (vocabulary mismatch)."""
from collections import defaultdict


class CiteGraph:
    def __init__(self, target: str):
        self.t = target
        self.adj: dict[str, set] = defaultdict(set)
        self.back: dict[str, set] = defaultdict(set)

    def cite(self, src: str, dst: str):
        if src and dst and src != dst:
            self.adj[src].add(dst)
            self.adj[dst].add(src)
            self.back[src].add(dst)

    def ppr(self, alpha=0.2, iters=30) -> dict:
        """Personalized PageRank restarting at the target (undirected walk)."""
        nodes = list(self.adj)
        if self.t not in self.adj:
            return {}
        r = {n: 0.0 for n in nodes}
        r[self.t] = 1.0
        for _ in range(iters):
            nxt = defaultdict(float)
            for n, v in r.items():
                if not v:
                    continue
                nb = self.adj[n]
                for m in nb:
                    nxt[m] += (1 - alpha) * v / len(nb)
            nxt[self.t] += alpha
            r = nxt
        return dict(r)

    def coupling(self, pn: str) -> int:
        """Bibliographic coupling: references shared by the candidate and the target."""
        return len(self.back.get(pn, set()) & self.back.get(self.t, set()))

    def linked(self, a: str, b: str) -> bool:
        return b in self.adj.get(a, ()) or bool(self.back.get(a, set()) & self.back.get(b, set()))
