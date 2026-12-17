"""
MILP oracles for KS-BOKP and KS-BOSTP, in the Max-Max shifted coordinates of
the paper, plus the direct weighted Tchebycheff scalarization used as the
baseline a referee will ask for.

Backend
-------
Models are built with python-mip, which drives CBC out of the box and Gurobi
when it is installed. Choose with the environment variable

    KS_SOLVER=CBC        (default, no licence needed)
    KS_SOLVER=GUROBI

If you would rather call your own gurobipy code, you only have to supply the
three methods F(alpha), P_eps(eps), Q_eps(eps) on an object; twophase.py never
looks at anything else.

Conventions
-----------
BOKP  : max f1 = sum p_i x_i, max f2 = sum q_i x_i, s.t. sum w_i x_i <= C.
        P = f1 - f1^N,  Q = f2 - f2^N.
BOSTP : min f1 = sum c_e x_e, min f2 = sum t_e x_e over spanning trees.
        P = f1(x2) - f1,      Q = f2(x1) - f2.

Reference points are computed lexicographically with two exact solves rather
than with the single weighted sum of Lemma 1: at n = 1000 that lemma's weight
is of the order 1e-9, which no MILP solver handles reliably. The value obtained
is the same.
"""

import os
import networkx as nx
from mip import Model, xsum, BINARY, CONTINUOUS, MAXIMIZE, MINIMIZE, OptimizationStatus

SOLVER = os.environ.get("KS_SOLVER", "CBC").upper()
SCALE_INVARIANT = os.environ.get("KS_SCALE_INVARIANT", "1") != "0"
EPS_INT = 1e-6


def _model(sense):
    m = Model(sense=sense, solver_name=SOLVER)
    m.verbose = 0
    # python-mip stops at a RELATIVE gap of 1e-4 by default. Every model here
    # carries an augmented term that ranks solutions of equal primary value
    # and whose granularity is of order 1/Qmax; the direct scalarization has
    # an objective of order Pmax*Qmax. On large instances the default gap is
    # therefore wider than the differences the models are supposed to resolve,
    # and the solver returns points one or two units off the true optimum.
    # Both gaps must be closed for the oracles to mean what the paper says.
    m.max_mip_gap = 0.0
    m.max_mip_gap_abs = 1e-9
    return m


def _solve(m, time_limit=None):
    st = m.optimize(max_seconds=time_limit) if time_limit else m.optimize()
    if st not in (OptimizationStatus.OPTIMAL, OptimizationStatus.FEASIBLE):
        return None
    return st


# =====================================================================
# BOKP
# =====================================================================

class BOKPSolver:
    """Oracles for the bi-objective knapsack. Counts every solve."""

    def __init__(self, p, q, w, C, time_limit=None):
        self.p, self.q, self.w, self.C = list(p), list(q), list(w), int(C)
        self.n = len(p)
        self.time_limit = time_limit
        self.calls = 0
        self._reference_points()

    # ---------- base model ----------

    def _base(self, sense):
        m = _model(sense)
        x = [m.add_var(var_type=BINARY) for _ in range(self.n)]
        m += xsum(self.w[i] * x[i] for i in range(self.n)) <= self.C
        return m, x

    def _values(self, x):
        xs = [1 if v.x > 0.5 else 0 for v in x]
        f1 = sum(self.p[i] for i in range(self.n) if xs[i])
        f2 = sum(self.q[i] for i in range(self.n) if xs[i])
        return f1, f2

    # ---------- reference points ----------

    def _lex(self, first, second):
        """max `first`, then max `second` among its optima. Returns (f1, f2)."""
        a = self.p if first == 1 else self.q
        b = self.q if first == 1 else self.p
        m, x = self._base(MAXIMIZE)
        m.objective = xsum(a[i] * x[i] for i in range(self.n))
        _solve(m, self.time_limit)
        self.calls += 1
        best = round(m.objective_value)

        m2, x2 = self._base(MAXIMIZE)
        m2 += xsum(a[i] * x2[i] for i in range(self.n)) >= best - EPS_INT
        m2.objective = xsum(b[i] * x2[i] for i in range(self.n))
        _solve(m2, self.time_limit)
        self.calls += 1
        f1, f2 = self._values(x2)
        return f1, f2

    def _reference_points(self):
        f1U, f2N = self._lex(1, 2)      # max f1, then max f2  -> (f1^U, f2^N)
        f1N, f2U = self._lex(2, 1)      # max f2, then max f1  -> (f1^N, f2^U)
        f1N, f2U = f1N, f2U
        self.f1U, self.f2N, self.f1N, self.f2U = f1U, f2N, f1N, f2U
        self.Pmax = f1U - f1N
        self.Qmax = f2U - f2N
        self.ext_plus = (self.Pmax, 0)
        self.ext_minus = (0, self.Qmax)
        self.ref_calls = self.calls

    def _shift(self, f1, f2):
        return f1 - self.f1N, f2 - self.f2N

    # ---------- the three oracles ----------

    def F(self, alpha):
        """
        max (1-alpha) P + alpha Q, in the SHIFTED coordinates of the paper.

        The coefficients are the raw p_i and q_i: no division by Pmax or Qmax.
        The scalarization has to use the same coordinates as the tie parameter
        alpha_s of Algorithm 1, which is (P_i-P_j)/[(P_i-P_j)+(Q_j-Q_i)].
        Normalizing here and not there makes alpha_s fall outside [alpha_i,
        alpha_j], the bracket stops shrinking, and Phase I cycles.
        """
        self.calls += 1
        m, x = self._base(MAXIMIZE)
        if SCALE_INVARIANT:
            c = [(1 - alpha) * self.p[i] / self.Pmax
                 + alpha * self.q[i] / self.Qmax for i in range(self.n)]
        else:
            c = [(1 - alpha) * self.p[i] + alpha * self.q[i]
                 for i in range(self.n)]
        m.objective = xsum(c[i] * x[i] for i in range(self.n))
        _solve(m, self.time_limit)
        return self._shift(*self._values(x))

    def P_eps(self, eps):
        """max P + Q/(Qmax+1) s.t. Q >= eps."""
        self.calls += 1
        m, x = self._base(MAXIMIZE)
        m += xsum(self.q[i] * x[i] for i in range(self.n)) >= self.f2N + eps - EPS_INT
        m.objective = xsum((self.p[i] + self.q[i] / (self.Qmax + 1.0)) * x[i]
                           for i in range(self.n))
        if _solve(m, self.time_limit) is None:
            return None
        return self._shift(*self._values(x))

    def Q_eps(self, eps):
        """max Q + P/(Pmax+1) s.t. P >= eps."""
        self.calls += 1
        m, x = self._base(MAXIMIZE)
        m += xsum(self.p[i] * x[i] for i in range(self.n)) >= self.f1N + eps - EPS_INT
        m.objective = xsum((self.q[i] + self.p[i] / (self.Pmax + 1.0)) * x[i]
                           for i in range(self.n))
        if _solve(m, self.time_limit) is None:
            return None
        return self._shift(*self._values(x))

    # ---------- the baseline a referee will ask for ----------

    def direct_tchebycheff(self, time_limit=None):
        """
        One MILP for the whole KS point:
            max T + (P+Q)/(1+Pmax+Qmax)
            s.t. T <= Qmax (sum p_i x_i - f1^N),  T <= Pmax (sum q_i x_i - f2^N)
        At the optimum T = min{Qmax P, Pmax Q}, an integer, so the second term
        lies in [0,1) and only breaks ties: it selects a nondominated point.
        """
        m, x = self._base(MAXIMIZE)
        T = m.add_var(var_type=CONTINUOUS, lb=-1e15)
        P = xsum(self.p[i] * x[i] for i in range(self.n)) - self.f1N
        Q = xsum(self.q[i] * x[i] for i in range(self.n)) - self.f2N
        m += T <= self.Qmax * P
        m += T <= self.Pmax * Q
        m.objective = T + (P + Q) / (1.0 + self.Pmax + self.Qmax)
        if _solve(m, time_limit or self.time_limit) is None:
            return None
        return self._shift(*self._values(x))


# =====================================================================
# BOSTP
# =====================================================================

class BOSTPSolver:
    """
    Oracles for the bi-objective spanning tree.

    Phase I is a plain MST and runs through networkx, as in the paper.
    Phase II is a constrained MST and goes to the MILP solver with the
    single-commodity flow formulation, which is also the one used by the direct
    scalarization, so the two are compared on the same formulation.
    """

    def __init__(self, G, time_limit=None):
        self.G = G
        self.nodes = list(G.nodes())
        self.edges = list(G.edges())
        self.n = len(self.nodes)
        self.time_limit = time_limit
        self.calls = 0
        self._reference_points()

    # ---------- MST with a lexicographic tie-break ----------

    def _mst(self, weight):
        """weight: callable (u,v) -> number. Returns (f1, f2)."""
        H = nx.Graph()
        H.add_nodes_from(self.nodes)
        for u, v in self.edges:
            H.add_edge(u, v, _w=weight(u, v))
        T = nx.minimum_spanning_tree(H, weight="_w")
        f1 = sum(self.G[u][v]["cost"] for u, v in T.edges())
        f2 = sum(self.G[u][v]["time"] for u, v in T.edges())
        return f1, f2

    def _reference_points(self):
        # exact integer tie-break: minimise cost*M + time with M > sum of times
        M = 1 + sum(self.G[u][v]["time"] for u, v in self.edges)
        f1U, f2N = self._mst(lambda u, v: self.G[u][v]["cost"] * M + self.G[u][v]["time"])
        Mc = 1 + sum(self.G[u][v]["cost"] for u, v in self.edges)
        f2U, f1N = (lambda r: (r[1], r[0]))(
            self._mst(lambda u, v: self.G[u][v]["time"] * Mc + self.G[u][v]["cost"]))
        self.calls += 2
        self.f1U, self.f2N, self.f1N, self.f2U = f1U, f2N, f1N, f2U
        self.Pmax = f1N - f1U        # = f1(x2) - f1(x1)
        self.Qmax = f2N - f2U        # = f2(x1) - f2(x2)
        self.ext_plus = (self.Pmax, 0)
        self.ext_minus = (0, self.Qmax)
        self.ref_calls = self.calls

    def _shift(self, f1, f2):
        return self.f1N - f1, self.f2N - f2

    # ---------- Phase I ----------

    def F(self, alpha):
        """
        max (1-alpha) P + alpha Q  ==  min (1-alpha) f1 + alpha f2.

        Raw coefficients, for the reason given in BOKPSolver.F.
        """
        self.calls += 1
        if SCALE_INVARIANT:
            f1, f2 = self._mst(lambda u, v:
                               (1 - alpha) * self.G[u][v]["cost"] / self.Pmax
                               + alpha * self.G[u][v]["time"] / self.Qmax)
        else:
            f1, f2 = self._mst(lambda u, v:
                               (1 - alpha) * self.G[u][v]["cost"]
                               + alpha * self.G[u][v]["time"])
        return self._shift(f1, f2)

    # ---------- constrained MST, single-commodity flow ----------

    def _scf(self, m):
        """Adds spanning-tree constraints. Returns the edge variables."""
        x = {e: m.add_var(var_type=BINARY) for e in self.edges}
        arcs = [(u, v) for u, v in self.edges] + [(v, u) for u, v in self.edges]
        f = {a: m.add_var(var_type=CONTINUOUS, lb=0, ub=self.n - 1) for a in arcs}
        r = self.nodes[0]
        m += xsum(x[e] for e in self.edges) == self.n - 1
        for v in self.nodes:
            inflow = xsum(f[(u, v)] for u in self.G.neighbors(v))
            outflow = xsum(f[(v, u)] for u in self.G.neighbors(v))
            if v == r:
                m += outflow - inflow == self.n - 1
            else:
                m += inflow - outflow == 1
        for (u, v) in self.edges:
            m += f[(u, v)] + f[(v, u)] <= (self.n - 1) * x[(u, v)]
        return x

    def _tree_values(self, x):
        f1 = sum(self.G[u][v]["cost"] for (u, v) in self.edges if x[(u, v)].x > 0.5)
        f2 = sum(self.G[u][v]["time"] for (u, v) in self.edges if x[(u, v)].x > 0.5)
        return f1, f2

    def P_eps(self, eps):
        """max P + Q/(Qmax+1)  s.t. Q >= eps   ==   min f1 + f2/(Qmax+1), f2 <= f2^N - eps."""
        self.calls += 1
        m = _model(MINIMIZE)
        x = self._scf(m)
        m += xsum(self.G[u][v]["time"] * x[(u, v)] for (u, v) in self.edges) \
            <= self.f2N - eps + EPS_INT
        m.objective = xsum(
            (self.G[u][v]["cost"] + self.G[u][v]["time"] / (self.Qmax + 1.0)) * x[(u, v)]
            for (u, v) in self.edges)
        if _solve(m, self.time_limit) is None:
            return None
        return self._shift(*self._tree_values(x))

    def Q_eps(self, eps):
        """max Q + P/(Pmax+1)  s.t. P >= eps   ==   min f2 + f1/(Pmax+1), f1 <= f1^N - eps."""
        self.calls += 1
        m = _model(MINIMIZE)
        x = self._scf(m)
        m += xsum(self.G[u][v]["cost"] * x[(u, v)] for (u, v) in self.edges) \
            <= self.f1N - eps + EPS_INT
        m.objective = xsum(
            (self.G[u][v]["time"] + self.G[u][v]["cost"] / (self.Pmax + 1.0)) * x[(u, v)]
            for (u, v) in self.edges)
        if _solve(m, self.time_limit) is None:
            return None
        return self._shift(*self._tree_values(x))

    def direct_tchebycheff(self, time_limit=None):
        """Same SCF formulation, so the comparison is between methods, not models."""
        m = _model(MAXIMIZE)
        x = self._scf(m)
        T = m.add_var(var_type=CONTINUOUS, lb=-1e15)
        P = self.f1N - xsum(self.G[u][v]["cost"] * x[(u, v)] for (u, v) in self.edges)
        Q = self.f2N - xsum(self.G[u][v]["time"] * x[(u, v)] for (u, v) in self.edges)
        m += T <= self.Qmax * P
        m += T <= self.Pmax * Q
        m.objective = T + (P + Q) / (1.0 + self.Pmax + self.Qmax)
        if _solve(m, time_limit or self.time_limit) is None:
            return None
        return self._shift(*self._tree_values(x))
