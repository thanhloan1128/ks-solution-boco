"""
Exact oracles for the bi-objective knapsack, in the paper's Max-Max shifted
coordinates.

Two oracles are needed by the two-phase method:

    F(alpha)   max (1-alpha)P + alpha Q          (weighted sum, Phase I)
    P(eps)     max P + Q/(Qmax+1)  s.t. Q >= eps (augmented eps-constraint)
    Q(eps)     max Q + P/(Pmax+1)  s.t. P >= eps (the symmetric one)

Both are served from a single DP table built once per instance, so that the
experiments measure oracle calls rather than solver time. Call counts do not
depend on the solver, and they are the quantity that the accelerations reduce.
"""

import os

import numpy as np

SCALE_INVARIANT = os.environ.get("KS_SCALE_INVARIANT", "1") != "0"


class BOKP:
    """
    max (sum p_i x_i, sum q_i x_i)  s.t.  sum w_i x_i <= C,  x binary.

    Builds, once, best[qq] = max sum p_i x_i over feasible x with
    sum q_i x_i == qq exactly. Every oracle call is then a table scan.
    """

    def __init__(self, p, q, w, C):
        self.p = np.asarray(p, dtype=np.int64)
        self.q = np.asarray(q, dtype=np.int64)
        self.w = np.asarray(w, dtype=np.int64)
        self.C = int(C)
        self.calls = 0
        self._build()
        self._reference_points()

    # ---------------- DP ----------------

    def _build(self):
        Q = int(self.q.sum())
        NEG = np.int64(-1)
        # best[wt, qq] = max p-value, or -1 if unreachable
        best = np.full((self.C + 1, Q + 1), NEG, dtype=np.int64)
        best[0, 0] = 0
        for pi, qi, wi in zip(self.p, self.q, self.w):
            wi = int(wi)
            if wi > self.C:
                continue
            for wt in range(self.C - wi, -1, -1):
                row = best[wt]
                idx = np.nonzero(row >= 0)[0]
                if idx.size:
                    np.maximum.at(best[wt + wi], idx + int(qi), row[idx] + int(pi))
        self.bestP = best.max(axis=0)            # index = q-value, value = max p
        self.feas = np.nonzero(self.bestP >= 0)[0]
        self.Qtot = Q

    # ------------- reference points (Lemma 1) -------------

    def _reference_points(self):
        """
        Utopia  = (f1^U, f2^U);  Nadir = (f1^N, f2^N) with the lexicographic
        tie-breaks of Lemma 1. Shifted coordinates: P = f1 - f1^N, Q = f2 - f2^N.
        """
        f1U = int(self.bestP.max())
        # among f1-maximisers, the largest f2  ->  f2^N
        f2N = int(self.feas[self.bestP[self.feas] == f1U].max())
        f2U = int(self.feas.max())
        # among f2-maximisers, the largest f1  ->  f1^N
        f1N = int(self.bestP[f2U])
        self.f1U, self.f2U, self.f1N, self.f2N = f1U, f2U, f1N, f2N
        self.Pmax = f1U - f1N
        self.Qmax = f2U - f2N
        # the two extreme shifted nondominated points
        self.ext_plus = (self.Pmax, 0)      # (f1^U, f2^N)
        self.ext_minus = (0, self.Qmax)     # (f1^N, f2^U)

    def shift(self, f1, f2):
        return f1 - self.f1N, f2 - self.f2N

    # ---------------- oracles ----------------

    def F(self, alpha):
        """max (1-alpha)P + alpha Q over the feasible set. Returns (P, Q)."""
        self.calls += 1
        qs = self.feas
        ps = self.bestP[qs]
        P, Q = ps - self.f1N, qs - self.f2N
        if SCALE_INVARIANT:
            val = (1.0 - alpha) * P / self.Pmax + alpha * Q / self.Qmax
        else:
            val = (1.0 - alpha) * P + alpha * Q
        k = int(np.argmax(val))
        # tie-break toward a nondominated point, as a weighted sum with
        # positive weights would give
        best = val[k]
        cand = np.nonzero(val >= best - 1e-12)[0]
        k = cand[np.argmax(P[cand] + Q[cand])]
        return int(P[k]), int(Q[k])

    def P_eps(self, eps):
        """max P + Q/(Qmax+1) s.t. Q >= eps. Returns (P, Q) or None."""
        self.calls += 1
        qs = self.feas
        P, Q = self.bestP[qs] - self.f1N, qs - self.f2N
        m = Q >= eps
        if not m.any():
            return None
        Pm, Qm = P[m], Q[m]
        val = Pm + Qm / (self.Qmax + 1.0)
        k = int(np.argmax(val))
        return int(Pm[k]), int(Qm[k])

    def Q_eps(self, eps):
        """max Q + P/(Pmax+1) s.t. P >= eps. Returns (P, Q) or None."""
        self.calls += 1
        qs = self.feas
        P, Q = self.bestP[qs] - self.f1N, qs - self.f2N
        m = P >= eps
        if not m.any():
            return None
        Pm, Qm = P[m], Q[m]
        val = Qm + Pm / (self.Pmax + 1.0)
        k = int(np.argmax(val))
        return int(Pm[k]), int(Qm[k])

    # ---------------- ground truth ----------------

    def pareto_front(self):
        """All shifted nondominated points, for validation only."""
        qs = self.feas
        P, Q = self.bestP[qs] - self.f1N, qs - self.f2N
        # sweep by decreasing P, then decreasing Q, so that a tie on P keeps
        # only the largest Q; the smaller one is dominated
        order = np.lexsort((-Q, -P))
        P, Q = P[order], Q[order]
        front, bestQ = [], -10**18
        for a, b in zip(P, Q):
            if b > bestQ:
                front.append((int(a), int(b)))
                bestQ = b
        return sorted(front)

    def ks_points_bruteforce(self):
        """KS points by Definition 5, straight from the front."""
        S = self.pareto_front()
        vals = [min(a / self.Pmax, b / self.Qmax) for a, b in S]
        best = max(vals)
        return [s for s, v in zip(S, vals) if v == best], best


def random_bokp(n, rng):
    p = rng.integers(1, 31, n)
    q = rng.integers(10, 41, n)
    w = rng.integers(1, 21, n)
    C = int(0.5 * w.sum())
    return BOKP(p, q, w, C)
