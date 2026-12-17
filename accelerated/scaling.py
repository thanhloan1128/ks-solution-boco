"""
Does the direct weighted Tchebycheff MILP stay exact as the objective
coefficients grow?

The single MILP of Section 5.3 maximizes

    T + (P+Q)/(1+Pmax+Qmax)      s.t.  T <= Qmax*P,  T <= Pmax*Q,

so its objective lives on the scale Pmax*Qmax while the tie-breaking term is
confined to [0,1).  Telling two candidate points apart therefore demands a
RELATIVE precision of about 1/(Pmax*Qmax).  Default MIP gaps sit at 1e-4 and
integrality tolerances at 1e-6, so the formulation must eventually fail.

The two-phase method never forms such a product: F(alpha), P(eps) and Q(eps)
all carry the original integral data.  This script measures where the two
part company.

Ground truth comes from the exact DP of oracles.py, which indexes on the
second objective -- so scaling the FIRST objective leaves it cheap.  That is
why the default mode scales p only.  It is also the realistic case: two
objectives on very different scales is exactly when range-equalizing weights
are needed.

Usage
    python3 scaling.py --out scale.csv
    python3 scaling.py --out scale.csv --n 30 --reps 5 \
                       --scales 1 10 100 1000 10000 100000 1000000
    KS_SOLVER=GUROBI python3 scaling.py --out scale.csv

Each row also re-checks, on the exact front, that the max-min optimum and the
Theorem 1 candidate comparison select the same set.  They are proved to agree;
the column is there so that a single FALSE would be visible.
"""

import argparse
import csv
import os
import sys
import time

import numpy as np

from oracles import BOKP
from solvers import BOKPSolver
from twophase import solve

SOLVER = os.environ.get("KS_SOLVER", "CBC").upper()


# --------------------------------------------------------------- truth

def truth_from_front(front, Pmax, Qmax):
    """
    Returns (ks_maxmin, ks_theorem1, candidates).

    ks_maxmin    argmax over the front of min(rho_P, rho_Q)
    ks_theorem1  Definition 5 read through Theorem 1: the two candidates
                 (P+,Q+) and (P-,Q-), compared by rho_{Q+} vs rho_{P-}
    """
    vals = [min(a / Pmax, b / Qmax) for a, b in front]
    best = max(vals)
    ks_mm = sorted(s for s, v in zip(front, vals) if v == best)

    # (P+,Q+): over S+ = {rho_P - rho_Q >= 0}, minimize rho_P - rho_Q
    # (P-,Q-): over S- = {rho_P - rho_Q <= 0}, maximize rho_P - rho_Q
    plus = [(a / Pmax - b / Qmax, (a, b)) for a, b in front if a / Pmax - b / Qmax >= 0]
    minus = [(a / Pmax - b / Qmax, (a, b)) for a, b in front if a / Pmax - b / Qmax <= 0]
    pplus = min(plus)[1] if plus else None
    pminus = max(minus)[1] if minus else None

    if pplus is None:
        ks_t1 = [pminus]
    elif pminus is None:
        ks_t1 = [pplus]
    else:
        rQp = pplus[1] / Qmax
        rPm = pminus[0] / Pmax
        if rQp > rPm:
            ks_t1 = [pplus]
        elif rQp < rPm:
            ks_t1 = [pminus]
        else:
            ks_t1 = sorted([pplus, pminus])
    return ks_mm, sorted(ks_t1), (pplus, pminus)


# ---------------------------------------------------------- instances

def make_instance(n, scale, rng, mode):
    """Base generator of oracles.random_bokp, with the objectives scaled."""
    p = rng.integers(1, 31, n) * (scale if mode in ("p", "both") else 1)
    q = rng.integers(10, 41, n) * (scale if mode == "both" else 1)
    w = rng.integers(1, 21, n)
    C = int(0.5 * w.sum())
    return p, q, w, C


def dp_cost(q, C):
    """Entries of the DP table, to refuse a run that would exhaust memory."""
    return (int(C) + 1) * (int(np.sum(q)) + 1)


# --------------------------------------------------------------- main

FIELDS = [
    "n", "scale", "rep", "mode", "solver",
    "Pmax", "Qmax", "prod",
    "ref_ok", "equiv_ok",
    "tp_ok", "d_ok",
    "true_ks", "tp_point", "d_point",
    "true_val", "d_val", "val_gap",
    "tp_time", "d_time",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--scales", type=int, nargs="*",
                    default=[1, 10, 100, 1000, 10000, 100000, 1000000])
    ap.add_argument("--mode", choices=["p", "both"], default="p",
                    help="scale the first objective only (default) or both; "
                         "'both' makes the exact DP explode, so it is capped")
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--tl", type=float, default=300)
    ap.add_argument("--max-dp", type=float, default=2e8,
                    help="refuse an instance whose DP table exceeds this")
    args = ap.parse_args()

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as fh:
            for r in csv.DictReader(fh):
                done.add((int(r["n"]), int(r["scale"]), int(r["rep"])))
        print(f"reprise: {len(done)} lignes deja presentes", file=sys.stderr)

    new = not os.path.exists(args.out)
    fh = open(args.out, "a", newline="")
    wr = csv.DictWriter(fh, fieldnames=FIELDS)
    if new:
        wr.writeheader()

    total = len(args.scales) * args.reps
    k = 0
    for scale in args.scales:
        for rep in range(args.reps):
            k += 1
            if (args.n, scale, rep) in done:
                continue
            rng = np.random.default_rng(args.seed + 1000 * scale + rep)
            p, q, w, C = make_instance(args.n, scale, rng, args.mode)

            if dp_cost(q, C) > args.max_dp:
                print(f"[{k}/{total}] scale={scale} rep={rep} IGNORE "
                      f"(table DP {dp_cost(q,C):.2e} > {args.max_dp:.0e})",
                      file=sys.stderr)
                continue

            # ---- exact truth ----
            dp = BOKP(p, q, w, C)
            front = dp.pareto_front()
            ks_mm, ks_t1, _ = truth_from_front(front, dp.Pmax, dp.Qmax)
            equiv_ok = (ks_mm == ks_t1)
            true_val = min(ks_mm[0][0] / dp.Pmax, ks_mm[0][1] / dp.Qmax)

            # ---- both methods, through the MILP solver ----
            ora = BOKPSolver(p, q, w, C, time_limit=args.tl)
            ref_ok = (ora.Pmax == dp.Pmax and ora.Qmax == dp.Qmax)

            t0 = time.perf_counter()
            try:
                res = solve(ora, p1="hybrid", p2="hybrid",
                            skip_test=True, tighten=True)
                tp = sorted(res["ks"])
            except Exception as exc:                      # noqa: BLE001
                print(f"    two-phase: {type(exc).__name__}: {exc}",
                      file=sys.stderr)
                tp = []
            tp_time = time.perf_counter() - t0

            t0 = time.perf_counter()
            try:
                d = ora.direct_tchebycheff(time_limit=args.tl)
            except Exception as exc:                      # noqa: BLE001
                print(f"    direct: {type(exc).__name__}: {exc}", file=sys.stderr)
                d = None
            d_time = time.perf_counter() - t0

            # with the skip test on, the two-phase returns the KS point alone
            tp_ok = bool(tp) and (tp == ks_mm or
                                  (len(tp) == 1 and tp[0] in ks_mm))
            d_ok = d is not None and tuple(d) in [tuple(s) for s in ks_mm]
            d_val = (min(d[0] / dp.Pmax, d[1] / dp.Qmax)
                     if d is not None else float("nan"))

            wr.writerow({
                "n": args.n, "scale": scale, "rep": rep,
                "mode": args.mode, "solver": SOLVER,
                "Pmax": dp.Pmax, "Qmax": dp.Qmax,
                "prod": dp.Pmax * dp.Qmax,
                "ref_ok": int(ref_ok), "equiv_ok": int(equiv_ok),
                "tp_ok": int(tp_ok), "d_ok": int(d_ok),
                "true_ks": ";".join(f"{a},{b}" for a, b in ks_mm),
                "tp_point": ";".join(f"{a},{b}" for a, b in tp),
                "d_point": "" if d is None else f"{d[0]},{d[1]}",
                "true_val": f"{true_val:.12f}",
                "d_val": f"{d_val:.12f}",
                "val_gap": f"{true_val - d_val:.12f}" if d is not None else "",
                "tp_time": f"{tp_time:.4f}", "d_time": f"{d_time:.4f}",
            })
            fh.flush()

            flag = "" if (tp_ok and d_ok and ref_ok) else "   <<<"
            print(f"[{k}/{total}] scale={scale:>8} rep={rep} "
                  f"PmaxQmax={dp.Pmax*dp.Qmax:.2e} "
                  f"ref={int(ref_ok)} 2ph={int(tp_ok)} direct={int(d_ok)}"
                  f"{flag}", file=sys.stderr)

    fh.close()
    print(f"termine: {args.out}", file=sys.stderr)
    summarize(args.out)


# ------------------------------------------------------------ summary

def summarize(path):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return
    scales = sorted({int(r["scale"]) for r in rows})
    print("\n  scale   Pmax*Qmax     ref   2-phase    direct   worst val gap",
          file=sys.stderr)
    print("  " + "-" * 62, file=sys.stderr)
    for s in scales:
        rs = [r for r in rows if int(r["scale"]) == s]
        n = len(rs)
        prod = sum(float(r["prod"]) for r in rs) / n
        ref = sum(int(r["ref_ok"]) for r in rs)
        tp = sum(int(r["tp_ok"]) for r in rs)
        dk = sum(int(r["d_ok"]) for r in rs)
        gaps = [float(r["val_gap"]) for r in rs if r["val_gap"]]
        worst = max(gaps) if gaps else 0.0
        print(f"  {s:>6} {prod:>11.2e}   {ref:>2}/{n}   {tp:>3}/{n}   "
              f"{dk:>5}/{n}   {worst:>13.2e}", file=sys.stderr)

    bad = [r for r in rows if not int(r["equiv_ok"])]
    print(f"\n  max-min = Theoreme 1 sur {len(rows)-len(bad)}/{len(rows)} "
          f"instances" + ("" if not bad else "   <-- A EXAMINER"), file=sys.stderr)

    first = next((int(r["scale"]) for r in rows
                  if not int(r["d_ok"])), None)
    if first is None:
        print("  le MILP direct reste exact sur toute la plage testee",
              file=sys.stderr)
    else:
        print(f"  premiere erreur du MILP direct a l'echelle {first}",
              file=sys.stderr)
    firsttp = next((int(r["scale"]) for r in rows if not int(r["tp_ok"])), None)
    if firsttp is None:
        print("  la methode en deux phases reste exacte sur toute la plage",
              file=sys.stderr)
    else:
        print(f"  premiere erreur de la methode en deux phases a l'echelle "
              f"{firsttp}", file=sys.stderr)


if __name__ == "__main__":
    main()
