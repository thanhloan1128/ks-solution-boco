"""
Timing: two-phase method against the direct max-min program, on the
min-sum / min-bottleneck spanning tree problem.

The oracles below compute on demand -- one Kruskal run, or one binary search
over thresholds with a Kruskal run inside -- so the timings mean something.
Nothing about the Pareto front is precomputed.

    KS_SOLVER=GUROBI python3 bottleneck_bench.py --out OUT.csv

The instances are drawn from one generator seeded by --seed (default 11): the
default options give the 60 instances of bottleneck.csv, in the same order.
"""

import os
import sys
import time

import networkx as nx
import numpy as np
from mip import BINARY, CONTINUOUS, MAXIMIZE, Model, xsum

import twophase
from bottleneck import random_instance

SOLVER = os.environ.get("KS_SOLVER", "CBC").upper()


class OnDemand:
    """Same oracles, computed per call."""

    def __init__(self, G):
        self.G = G
        self.calls = 0
        self.times = sorted({d["time"] for _, _, d in G.edges(data=True)})

        # Reference points: four cheap computations, excluded from the timings
        # below exactly as in Section 5.3 (both methods need them).
        self.f2U = self._min_bottleneck()
        self.f1U = self._mst_cost(max(self.times))
        self.f1N = self._mst_cost(self.f2U)           # cost at min bottleneck
        self.f2N = self._min_bottleneck_at_cost(self.f1U)

        self.Pmax = self.f1N - self.f1U
        self.Qmax = self.f2N - self.f2U
        self.ext_plus = (self.Pmax, 0)
        self.ext_minus = (0, self.Qmax)

    # ------------------------------------------------------- primitives

    def _mst_cost(self, tmax):
        H = nx.Graph()
        H.add_nodes_from(self.G.nodes)
        for u, v, d in self.G.edges(data=True):
            if d["time"] <= tmax:
                H.add_edge(u, v, weight=d["cost"])
        if not nx.is_connected(H):
            return None
        return sum(d["weight"] for _, _, d in nx.minimum_spanning_edges(H, data=True))

    def _min_bottleneck(self):
        """Smallest threshold keeping the graph connected: binary search."""
        lo, hi = 0, len(self.times) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self._mst_cost(self.times[mid]) is not None:
                hi = mid
            else:
                lo = mid + 1
        return self.times[lo]

    def _min_bottleneck_at_cost(self, budget):
        """Smallest threshold whose MST cost is <= budget: binary search."""
        lo, hi = 0, len(self.times) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            c = self._mst_cost(self.times[mid])
            if c is not None and c <= budget:
                hi = mid
            else:
                lo = mid + 1
        return self.times[lo]

    def _shift(self, cost, bott):
        return (self.f1N - cost, self.f2N - bott)

    # ---------------------------------------------------------- oracles

    def F(self, alpha):
        """One pass over the thresholds, one Kruskal each."""
        self.calls += 1
        best, arg = None, None
        for t in self.times:
            c = self._mst_cost(t)
            if c is None:
                continue
            P, Q = self._shift(c, t)
            val = (1 - alpha) * P + alpha * Q
            if best is None or val > best:
                best, arg = val, (P, Q)
        return arg

    def P_eps(self, eps):
        """Bottleneck bound -> delete edges, one Kruskal, then tighten."""
        self.calls += 1
        tmax = self.f2N - eps
        feasible = [t for t in self.times if t <= tmax]
        if not feasible:
            return None
        c = self._mst_cost(feasible[-1])
        if c is None:
            return None
        # augmentation: among trees of that cost, the smallest bottleneck
        lo, hi = 0, len(feasible) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            cm = self._mst_cost(feasible[mid])
            if cm is not None and cm <= c:
                hi = mid
            else:
                lo = mid + 1
        return self._shift(c, feasible[lo])

    def Q_eps(self, eps):
        """Cost budget -> smallest bottleneck by binary search, then tighten."""
        self.calls += 1
        budget = self.f1N - eps
        lo, hi = 0, len(self.times) - 1
        found = None
        while lo <= hi:
            mid = (lo + hi) // 2
            c = self._mst_cost(self.times[mid])
            if c is not None and c <= budget:
                found = (mid, c)
                hi = mid - 1
            else:
                lo = mid + 1
        if found is None:
            return None
        return self._shift(found[1], self.times[found[0]])


# ------------------------------------------------------- direct program

def direct(ora, time_limit=600):
    """
    max T + (P+Q)/(1+Pmax+Qmax)
    s.t. T <= Qmax P,  T <= Pmax Q,
         x is a spanning tree (single-commodity flow),
         B >= time_e x_e      (bottleneck)
    with P = f1N - sum cost_e x_e  and  Q = f2N - B.
    """
    G, n = ora.G, ora.G.number_of_nodes()
    nodes = list(G.nodes)
    root = nodes[0]
    m = Model(sense=MAXIMIZE, solver_name=SOLVER)
    m.verbose = 0
    m.max_mip_gap = 0.0          # see the comment in solvers._model
    m.max_mip_gap_abs = 1e-9

    x = {}
    for u, v in G.edges():
        x[(u, v)] = m.add_var(var_type=BINARY)
    f = {}
    for u, v in G.edges():
        f[(u, v)] = m.add_var(lb=0, ub=n - 1, var_type=CONTINUOUS)
        f[(v, u)] = m.add_var(lb=0, ub=n - 1, var_type=CONTINUOUS)

    def xe(u, v):
        return x[(u, v)] if (u, v) in x else x[(v, u)]

    m += xsum(x.values()) == n - 1
    for u, v in G.edges():
        m += f[(u, v)] + f[(v, u)] <= (n - 1) * xe(u, v)
    for w in nodes:
        inflow = xsum(f[(u, w)] for u in G.neighbors(w))
        outflow = xsum(f[(w, u)] for u in G.neighbors(w))
        m += (outflow - inflow == (n - 1) if w == root else inflow - outflow == 1)

    B = m.add_var(lb=0, var_type=CONTINUOUS)
    for u, v, d in G.edges(data=True):
        m += B >= d["time"] * xe(u, v)

    P = ora.f1N - xsum(G[u][v]["cost"] * x[(u, v)] for u, v in G.edges())
    Q = ora.f2N - B
    T = m.add_var(lb=-1e9, var_type=CONTINUOUS)
    m += T <= ora.Qmax * P
    m += T <= ora.Pmax * Q
    m.objective = T + (P + Q) / (1 + ora.Pmax + ora.Qmax)

    st = m.optimize(max_seconds=time_limit)
    if m.num_solutions == 0:
        return None
    cost = sum(G[u][v]["cost"] * round(x[(u, v)].x) for u, v in G.edges())
    bott = max((d["time"] for u, v, d in G.edges(data=True)
                if round(xe(u, v).x) == 1), default=0)
    return ora._shift(cost, bott)


# ----------------------------------------------------------------- main

def main():
    import argparse
    import csv

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="CSV file; omit for a screen-only run")
    ap.add_argument("--sizes", type=int, nargs="*",
                    default=[20, 30, 40, 50, 60, 80])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--density", type=float, default=None,
                    help="edge probability; default 6/n, a sparse graph")
    ap.add_argument("--tl", type=float, default=300)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    fields = ["n", "m", "calls", "t_twophase", "t_direct", "ratio",
              "same", "direct_hit_tl", "ks_point", "d_point"]
    wr = None
    if a.out:
        new_file = not os.path.exists(a.out)
        fh = open(a.out, "a", newline="")
        wr = csv.DictWriter(fh, fieldnames=fields)
        if new_file:
            wr.writeheader()

    print(f"solver {SOLVER}, time limit {a.tl} s\n")
    print(f"{'n':>4} {'m':>6} {'calls':>7} {'2 phases (s)':>13} "
          f"{'direct (s)':>11} {'ratio':>8} {'same pt':>8}")
    agree = done = 0
    tot2 = totd = 0.0
    for n in a.sizes:
        p = a.density if a.density else min(0.9, 6.0 / n)
        for _ in range(a.reps):
            G = random_instance(n, p, rng)
            try:
                ora = OnDemand(G)
                if ora.Pmax <= 0 or ora.Qmax <= 0:
                    continue
            except (ValueError, TypeError):
                continue

            ora.calls = 0
            t0 = time.perf_counter()
            r = twophase.solve(ora, p1="hybrid", p2="hybrid",
                               skip_test=True, tighten=True)
            t2 = time.perf_counter() - t0
            ks = sorted(tuple(int(x) for x in t) for t in r["ks"])

            t0 = time.perf_counter()
            d = direct(ora, time_limit=a.tl)
            td = time.perf_counter() - t0
            hit_tl = td >= a.tl * 0.98
            same = d is not None and tuple(int(x) for x in d) in ks

            agree += int(same)
            tot2 += t2
            totd += td
            done += 1
            print(f"{n:>4} {G.number_of_edges():>6} {r['calls_total']:>7} "
                  f"{t2:>13.4f} {td:>11.4f} {td/t2:>8.1f} {str(same):>8}"
                  + ("   [time limit reached]" if hit_tl else ""), flush=True)
            if wr:
                wr.writerow({
                    "n": n, "m": G.number_of_edges(),
                    "calls": r["calls_total"],
                    "t_twophase": f"{t2:.6f}", "t_direct": f"{td:.6f}",
                    "ratio": f"{td/t2:.3f}", "same": int(same),
                    "direct_hit_tl": int(hit_tl),
                    "ks_point": ";".join(f"{x},{y}" for x, y in ks),
                    "d_point": "" if d is None else f"{int(d[0])},{int(d[1])}",
                })
                fh.flush()

    if done:
        print(f"\nmeans: 2 phases {tot2/done:.4f} s, direct {totd/done:.4f} s, "
              f"ratio {totd/tot2:.1f}x, same point {agree}/{done}")
    if a.out:
        fh.close()
        print(f"written to {a.out}")
        print("\nLaTeX row per size (Table 10):")
        latex(a.out)


def latex(path):
    import csv
    import statistics as st
    rows = list(csv.DictReader(open(path)))
    for n in sorted({int(r["n"]) for r in rows}):
        rs = [r for r in rows if int(r["n"]) == n]
        m = st.mean(int(r["m"]) for r in rs)
        c = st.mean(int(r["calls"]) for r in rs)
        t2 = st.mean(float(r["t_twophase"]) for r in rs)
        td = st.mean(float(r["t_direct"]) for r in rs)
        ok = sum(int(r["same"]) for r in rs)
        tl = sum(int(r["direct_hit_tl"]) for r in rs)
        mark = r"$^{\dagger}$" if tl else ""
        print(f"{n} & {m:.0f} & {c:.1f} & {t2:.4f} & {td:.4f}{mark} & "
              f"{ok}/{len(rs)} \\\\")
    if any(int(r["direct_hit_tl"]) for r in rows):
        print(r"% $^{\dagger}$: time limit reached on at least one instance.")


if __name__ == "__main__":
    main()
