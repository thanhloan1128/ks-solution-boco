#!/usr/bin/env python3
"""
Rebuild recorded instances from the seed column of a campaign CSV and compare
Pmax, Qmax and the KS point with the recorded values.

    python3 check_instances.py bostp.csv --no-ks          # reference points only
    python3 check_instances.py bokp.csv --reps 2          # two instances per size
    python3 check_instances.py grand3.csv --sizes 2000 --reps 2

The KS point is recomputed with the accelerated method. On bostp.csv this
solves constrained spanning tree programs, from seconds to hours per instance.
"""

import argparse
import csv

from campaign import rebuild
from twophase import solve


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--sizes", type=int, nargs="*")
    ap.add_argument("--reps", type=int, help="instances per group (default: all)")
    ap.add_argument("--no-ks", action="store_true")
    ap.add_argument("--tl", type=float, default=600)
    a = ap.parse_args()

    n_ref = n_ks = bad = 0
    with open(a.csv) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        if a.sizes and int(r["n"]) not in a.sizes:
            continue
        if a.reps is not None and int(r["rep"]) >= a.reps:
            continue
        name = f"n={r['n']} p={r['p']} rep={r['rep']}"
        n_ref += 1
        try:
            ora = rebuild(r, a.tl)
        except RuntimeError as e:
            bad += 1
            print(f"{name}: {e}")
            continue
        if a.no_ks:
            continue
        res = solve(ora, p1="hybrid", p2="hybrid", skip_test=True, tighten=True)
        ks = {f"{P},{Q}" for P, Q in res["ks"]}
        n_ks += 1
        # the dominance test may leave only one of two recorded KS points
        if not ks or not ks <= set(r["ks_point"].split(";")):
            bad += 1
            print(f"{name}: KS {sorted(ks)}, recorded {r['ks_point']}")
    print(f"{a.csv}: {n_ref} instances rebuilt, KS point recomputed on {n_ks}, "
          f"{bad} difference(s)")


if __name__ == "__main__":
    main()
