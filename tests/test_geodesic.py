"""Check the closed-form shortest path around a disc against a brute-force visibility graph
(polygonal approximation of the disc boundary with 720 vertices, slightly outside the disc)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, heapq
from robokey.env import geodesic


def seg_clear(a, b, c, r):
    d = b - a; t = np.clip(((c - a) @ d) / max(d @ d, 1e-12), 0, 1)
    return np.linalg.norm(a + t * d - c) >= r - 1e-9


def brute(p, g, c, r, n=720):
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = r / np.cos(np.pi / n)  # polygon circumscribing the disc
    ring = c + rr * np.stack([np.cos(ang), np.sin(ang)], 1)
    nodes = [p, g] + list(ring)
    N = len(nodes)
    dist = {0: 0.0}; pq = [(0.0, 0)]; done = set()
    while pq:
        dcur, i = heapq.heappop(pq)
        if i in done: continue
        done.add(i)
        if i == 1: return dcur
        for j in range(N):
            if j in done: continue
            if seg_clear(nodes[i], nodes[j], c, r * 0.9999):
                nd = dcur + np.linalg.norm(nodes[i] - nodes[j])
                if nd < dist.get(j, np.inf): dist[j] = nd; heapq.heappush(pq, (nd, j))
    return np.inf


rng = np.random.default_rng(0); errs = []
for _ in range(60):
    c = rng.uniform(-0.3, 0.3, 2); r = 0.18
    while True:
        p = rng.uniform(-0.6, 0.6, 2); g = rng.uniform(-0.6, 0.6, 2)
        if np.linalg.norm(p - c) > r + 0.02 and np.linalg.norm(g - c) > r + 0.02: break
    a = geodesic(p[None], g[None], c[None], r)[0]; b = brute(p, g, c, r)
    errs.append(abs(a - b))
print(f"max |closed-form - brute force| over 60 random cases: {max(errs):.2e}  (polygon approx error expected ~1e-4)")
assert max(errs) < 2e-3
print("PASS")
