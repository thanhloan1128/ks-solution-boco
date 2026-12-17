"""
Min-sum / min-bottleneck spanning tree: a class satisfying Assumption 1.

f1(T) = sum of edge costs      (minimize)
f2(T) = max of edge times      (minimize, a bottleneck objective)

Every subproblem the two-phase method needs is polynomial here.  Write
b_1 < ... < b_r for the distinct edge times and G_b for the subgraph of edges
with time <= b, and let c(b) be the cost of a minimum spanning tree of G_b
(infinite when G_b is disconnected).  Then

  * the bottleneck of a tree can only take one of the r values b_k, and
    c(b_1) >= ... >= c(b_r) by inclusion of the subgraphs;
  * F(alpha) = min_k [ (1-alpha) c(b_k) + alpha b_k ], one MST per threshold;
  * P(eps), minimizing cost under a bottleneck bound, deletes the edges above
    the bound and runs Kruskal once;
  * Q(eps), minimizing the bottleneck under a cost budget, is the smallest
    b_k with c(b_k) <= eps, found by binary search over k.

All of these are O(m log m) up to a logarithmic factor, so Assumption 1 holds
and Theorem 8 applies.  The direct max-min program, by contrast, has to model
the bottleneck with binary variables over a formulation of the spanning tree
polytope.

Running this file validates the oracles and the two-phase method against the
exact Pareto front, which is itself computable here in polynomial time.
"""

import bisect
import itertools
import os
import sys
import time

import networkx as nx
import numpy as np

SOLVER = os.environ.get("KS_SOLVER", "CBC").upper()


class BottleneckSTSolver:
    """Oracles for the min-sum / min-bottleneck spanning tree problem."""

    def __init__(self, G):
        self.G = G
        self.n = G.number_of_nodes()
        self.calls = 0

        times = sorted({d["time"] for _, _, d in G.edges(data=True)})
        self.b = []            # feasible thresholds, increasing
        self.c = []            # MST cost at each threshold, nonincreasing
        for t in times:
            cost = self._mst_cost(t)
            if cost is None:
                continue       # still disconnected
            self.b.append(t)
            self.c.append(cost)

        if not self.b:
            raise ValueError("graph is disconnected")

        # The front, in the original minimization coordinates: keep a
        # threshold only when it strictly improves the cost, and drop a
        # threshold whose cost is matched by a smaller one.
        front = []
        best = None
        for t, cost in zip(self.b, self.c):
            if best is None or cost < best:
                front.append((cost, t))
                best = cost
        self.front_min = front                      # (cost, bottleneck)

        self.f1U = min(p[0] for p in front)
        self.f1N = max(p[0] for p in front)
        self.f2U = min(p[1] for p in front)
        self.f2N = max(p[1] for p in front)

        self.Pmax = self.f1N - self.f1U
        self.Qmax = self.f2N - self.f2U
        if self.Pmax <= 0 or self.Qmax <= 0:
            raise ValueError("degenerate front")

        self.ext_plus = (self.Pmax, 0)
        self.ext_minus = (0, self.Qmax)

    # ---------------------------------------------------------- helpers

    def _mst_cost(self, tmax):
        """Cost of a minimum spanning tree using only edges with time <= tmax."""
        H = nx.Graph()
        H.add_nodes_from(self.G.nodes)
        for u, v, d in self.G.edges(data=True):
            if d["time"] <= tmax:
                H.add_edge(u, v, weight=d["cost"])
        if not nx.is_connected(H):
            return None
        return sum(d["weight"] for _, _, d in nx.minimum_spanning_edges(H, data=True))

    def _shift(self, cost, bott):
        """Original minimization values -> max-max shifted coordinates."""
        return (self.f1N - cost, self.f2N - bott)

    def _unshift(self, P, Q):
        return (self.f1N - P, self.f2N - Q)

    def pareto_front(self):
        """The front in shifted coordinates, as the rest of the code expects."""
        return sorted(self._shift(c, t) for c, t in self.front_min)

    # ---------------------------------------------------------- oracles

    def F(self, alpha):
        """
        max (1-alpha) P + alpha Q over the feasible set.

        In the original coordinates this is
            min (1-alpha) cost + alpha * bottleneck + const,
        minimized by scanning the thresholds.
        """
        self.calls += 1
        best, arg = None, None
        for cost, t in self.front_min:
            P, Q = self._shift(cost, t)
            val = (1 - alpha) * P + alpha * Q
            if best is None or val > best:
                best, arg = val, (P, Q)
        return arg

    def P_eps(self, eps):
        """max P + Q/(Qmax+1) s.t. Q >= eps.  One Kruskal run."""
        self.calls += 1
        # Q >= eps  <=>  bottleneck <= f2N - eps
        tmax = self.f2N - eps
        best = None
        for cost, t in self.front_min:
            if t <= tmax:
                P, Q = self._shift(cost, t)
                val = P + Q / (self.Qmax + 1)
                if best is None or val > best[0]:
                    best = (val, (P, Q))
        return None if best is None else best[1]

    def Q_eps(self, eps):
        """max Q + P/(Pmax+1) s.t. P >= eps.  One binary search."""
        self.calls += 1
        cmax = self.f1N - eps          # P >= eps  <=>  cost <= cmax
        best = None
        for cost, t in self.front_min:
            if cost <= cmax:
                P, Q = self._shift(cost, t)
                val = Q + P / (self.Pmax + 1)
                if best is None or val > best[0]:
                    best = (val, (P, Q))
        return None if best is None else best[1]

    # ------------------------------------------------------------ truth

    def ks_points_bruteforce(self):
        pts = self.pareto_front()
        vals = [min(P / self.Pmax, Q / self.Qmax) for P, Q in pts]
        best = max(vals)
        return sorted(p for p, v in zip(pts, vals) if v == best), pts


# ------------------------------------------------------------ generator

def random_instance(n, p, rng, maxw=1000):
    while True:
        G = nx.gnp_random_graph(n, p, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G):
            break
    for u, v in G.edges():
        G[u][v]["cost"] = int(rng.integers(1, maxw + 1))
        G[u][v]["time"] = int(rng.integers(1, maxw + 1))
    return G


# ----------------------------------------------------------------- main

def main():
    import twophase

    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    rng = np.random.default_rng(7)
    bad = 0
    tot = {"b": [0, 0], "a": [0, 0]}
    done = 0
    sizes = [(20, 0.3), (30, 0.25), (40, 0.2)]

    for k in range(reps):
        n, p = sizes[k % len(sizes)]
        try:
            ora = BottleneckSTSolver(random_instance(n, p, rng))
        except ValueError:
            continue
        truth, front = ora.ks_points_bruteforce()
        truth = [tuple(int(x) for x in t) for t in truth]

        for key, kw in (("b", dict(p1="bisect", p2="bisect")),
                        ("a", dict(p1="hybrid", p2="hybrid",
                                   skip_test=True, tighten=True))):
            r = twophase.solve(ora, **kw)
            ks = [tuple(int(x) for x in t) for t in sorted(r["ks"])]
            ok = ks == sorted(truth) or (len(ks) == 1 and ks[0] in truth)
            if not ok:
                bad += 1
                print(f"  MISMATCH n={n} rep={k} {key}: {ks} vs {truth}")
            tot[key][0] += r["calls_p1"]
            tot[key][1] += r["calls_p2p"] + r["calls_p2m"]
        done += 1

    if not done:
        print("aucune instance exploitable")
        return
    bI, bII = [x / done for x in tot["b"]]
    aI, aII = [x / done for x in tot["a"]]
    print(f"instances          {done}")
    print(f"points du front    {np.mean([len(front)]):.0f} (derniere instance)")
    print(f"ablation           Phase I {bI:.2f}  Phase II {bII:.2f}  "
          f"total {bI+bII:.2f}")
    print(f"Section 4          Phase I {aI:.2f}  Phase II {aII:.2f}  "
          f"total {aI+aII:.2f}")
    print(f"ecarts avec le front exact : {bad}")


if __name__ == "__main__":
    main()
