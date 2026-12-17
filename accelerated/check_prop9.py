#!/usr/bin/env python3
"""Checks of the uniform-matroid family of Proposition 9.

Family: uniform matroid U_{k,n} on elements 1..n, bases = k-subsets.
  t_i = 2^i            (to be MAXIMIZED)
  c_i = 2^(i+L) + i    (to be MINIMIZED); L = 0 is the instance c_i = 2^i + i of the manuscript.

Checks, for each (n, k, L):
  [1] every base is nondominated  (|front| == C(n,k))
  [2] number of supported points (all, incl. collinear) and extreme supported points,
      against the bound n(n-1)/2 + 1 on extreme supported points
  [3] c is superincreasing (used in the symmetry argument for Q(eps))
  [4] P(eps) = min c s.t. t(B) >= eps, ties -> max t, solved by the method of Proposition 9 (n+1 cases),
      equals brute force for every integer eps in [0, max t]
  [5] Q(beta) = max t s.t. c(B) <= beta, solved by top-down greedy on t,
      equals brute force for every beta in a grid covering [min c, max c]

Pure Python, no dependencies. Usage:  python3 check_prop9.py  [nmax]
"""
import sys
from itertools import combinations
from math import comb, ceil, log2


def bases(n, k):
    return list(combinations(range(1, n + 1), k))


def weights(n, L):
    t = {i: 2 ** i for i in range(1, n + 1)}
    c = {i: 2 ** (i + L) + i for i in range(1, n + 1)}
    return t, c


def front(points):
    """points: list of (cost, t); minimize cost, maximize t. Return nondominated set."""
    pts = sorted(set(points), key=lambda p: (p[0], -p[1]))
    nd, best_t = [], None
    for cst, tv in pts:
        if best_t is None or tv > best_t:
            nd.append((cst, tv))
            best_t = tv
    return nd


def hull_counts(nd):
    """Supported points of a min-cost / max-t front: upper-left convex chain.
    Returns (all supported incl. collinear, extreme supported)."""
    pts = sorted(nd)  # increasing cost, increasing t along the front

    def chain(drop_collinear):
        h = []
        for p in pts:
            while len(h) >= 2:
                (x1, y1), (x2, y2) = h[-2], h[-1]
                cross = (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1)
                # keep the concave (upper) chain in (cost, t)
                if cross > 0 or (drop_collinear and cross == 0):
                    h.pop()
                else:
                    break
            h.append(p)
        return len(h)

    return chain(False), chain(True)


# ---------- subproblem solvers on U_{k,n} ----------------------------------

def min_cost_base(n, k, c, t, force_in, force_out):
    """Min cost base containing force_in, avoiding force_out; ties -> max t.
    Lexicographic weight (c, -t) handled exactly by sorting on the tuple."""
    if len(force_in) > k:
        return None
    free = [i for i in range(1, n + 1) if i not in force_in and i not in force_out]
    need = k - len(force_in)
    if need > len(free):
        return None
    free.sort(key=lambda i: (c[i], -t[i]))
    return tuple(sorted(list(force_in) + free[:need]))


def P_eps_cases(n, k, c, t, eps):
    """Method of Proposition 9 for t_i = 2^i: n+1 cases on the binary digits of eps."""
    digits = {i: (eps >> i) & 1 for i in range(0, n + 2)}
    if eps >= 2 ** (n + 1):
        return None
    if digits[0] == 1:          # t(B) is even; t(B) >= eps <=> t(B) >= eps+1
        return P_eps_cases(n, k, c, t, eps + 1)
    cands = []
    exact_in = {i for i in range(1, n + 1) if digits[i]}
    cands.append(min_cost_base(n, k, c, t, exact_in, set(range(1, n + 1)) - exact_in))
    for i in range(1, n + 1):
        if digits[i] == 0:
            above_in = {j for j in range(i + 1, n + 1) if digits[j]}
            above_out = {j for j in range(i + 1, n + 1) if not digits[j]}
            cands.append(min_cost_base(n, k, c, t, above_in | {i}, above_out))
    cands = [b for b in cands if b is not None]
    if not cands:
        return None
    return min(cands, key=lambda b: (sum(c[i] for i in b), -sum(t[i] for i in b)))


def Q_beta_greedy(n, k, c, t, beta):
    """max t s.t. c(B) <= beta, by deciding elements from n down to 1."""
    fin, fout = set(), set()
    b = min_cost_base(n, k, c, t, fin, fout)
    if b is None or sum(c[i] for i in b) > beta:
        return None
    for i in range(n, 0, -1):
        b = min_cost_base(n, k, c, t, fin | {i}, fout)
        if b is not None and sum(c[j] for j in b) <= beta:
            fin.add(i)
        else:
            fout.add(i)
    return tuple(sorted(fin))


def main():
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    ok_all = True
    print(f"{'n':>3} {'k':>3} {'L':>3} | {'C(n,k)':>7} {'front':>7} {'all ND':>6} | "
          f"{'supp':>5} {'extr':>5} {'bound':>6} | {'c super':>7} | {'P(eps)':>6} {'Q(beta)':>7}")
    for n in range(4, nmax + 1, 2):
        k = n // 2
        L_star = max(0, ceil(log2(n * n / 4)))  # smallest L with 2^(L+1) > n^2/4
        for L in sorted({0, L_star}):
            t, c = weights(n, L)
            B = bases(n, k)
            pts = [(sum(c[i] for i in b), sum(t[i] for i in b)) for b in B]
            nd = front(pts)
            all_nd = len(nd) == comb(n, k)
            supp, extr = hull_counts(nd)
            bound = n * (n - 1) // 2 + 1
            superc = all(c[i] > sum(c[j] for j in range(1, i)) for i in range(1, n + 1))

            # [4] P(eps) vs brute force (small n only)
            p_ok = q_ok = "skip"
            if n <= 10:
                p_ok = q_ok = "ok"
                tmax = sum(t[i] for i in range(n - k + 1, n + 1))
                for eps in range(0, tmax + 1):
                    feas = [b for b in B if sum(t[i] for i in b) >= eps]
                    bf = min(feas, key=lambda b: (sum(c[i] for i in b), -sum(t[i] for i in b)))
                    got = P_eps_cases(n, k, c, t, eps)
                    if got != bf:
                        p_ok = "FAIL"
                        break
                cmin = min(p[0] for p in pts); cmax = max(p[0] for p in pts)
                step = max(1, (cmax - cmin) // 2000)
                for beta in range(cmin, cmax + 1, step):
                    feas = [b for b in B if sum(c[i] for i in b) <= beta]
                    bf = max(feas, key=lambda b: sum(t[i] for i in b))
                    got = Q_beta_greedy(n, k, c, t, beta)
                    if got != bf:
                        q_ok = "FAIL"
                        break
            print(f"{n:>3} {k:>3} {L:>3} | {comb(n,k):>7} {len(nd):>7} {str(all_nd):>6} | "
                  f"{supp:>5} {extr:>5} {bound:>6} | {str(superc):>7} | {p_ok:>6} {q_ok:>7}")
            ok_all &= all_nd and extr <= bound and p_ok != "FAIL" and q_ok != "FAIL"
    print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECK FAILED")


if __name__ == "__main__":
    main()
