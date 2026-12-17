"""
Classify the instances on which the direct program disagrees with the
two-phase method.

Three outcomes are possible, and they do not mean the same thing.

  tie         both points attain the optimal value of the scalarization and
              neither dominates the other.  By Theorem 1 there are then two KS
              points, and the two methods simply report different ones.  Not
              an error.

  dominated   the two points attain the SAME optimal value, but the one
              returned by the direct program is dominated by the other.  The
              plain weighted Tchebycheff scalarization admits weakly efficient
              optima; the augmented term is meant to exclude them and has
              failed to.  This violates condition (i) of Definition 5: the
              point returned is not a KS point.

  wrong       the two points attain different values.  One method has missed
              the optimum outright.

Why the direct program is the one that fails: in P(eps) the objective is of
order Pmax and the tie-breaking term has granularity 1/(Qmax+1), so the
solver must resolve a relative difference of about 1/(Pmax*Qmax).  In the
direct program the objective is of order Pmax*Qmax and the tie-breaking term
has granularity 1/(1+Pmax+Qmax), so it must resolve about
1/(Pmax*Qmax*(Pmax+Qmax)) -- some three to four orders of magnitude finer on
these instances.

Usage
    python3 classify.py bokp.csv [bokp2.csv ...]
"""

import csv
import sys
from collections import Counter


def parse(cell):
    a, b = cell.split(",")
    return int(a), int(b)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    rows = []
    for path in sys.argv[1:]:
        with open(path) as fh:
            rows += list(csv.DictReader(fh))

    kinds = Counter()
    by_n = {}
    detail = []

    for r in rows:
        if r.get("d_ok") in (None, "", "1"):
            continue
        if not r.get("d_point") or not r.get("ks_point"):
            continue
        n = int(r["n"])
        Pm, Qm = float(r["Pmax"]), float(r["Qmax"])
        ks = parse(r["ks_point"].split(";")[0])
        dp = parse(r["d_point"])

        v_ks = min(ks[0] / Pm, ks[1] / Qm)
        v_dp = min(dp[0] / Pm, dp[1] / Qm)

        if abs(v_ks - v_dp) > 1e-12:
            kind = "wrong" if v_dp < v_ks else "wrong(2ph)"
        elif (ks[0] >= dp[0] and ks[1] >= dp[1]) and ks != dp:
            kind = "dominated"
        elif (dp[0] >= ks[0] and dp[1] >= ks[1]) and ks != dp:
            kind = "dominated(2ph)"
        else:
            kind = "tie"

        kinds[kind] += 1
        by_n.setdefault(n, Counter())[kind] += 1
        detail.append((n, r["rep"], ks, dp, kind, v_ks - v_dp))

    total = sum(1 for r in rows if r.get("d_point"))
    bad = sum(kinds.values())
    print(f"instances        {total}")
    print(f"desaccords       {bad}  ({100*bad/total:.1f}%)\n")
    for k, c in kinds.most_common():
        print(f"  {k:<16} {c}")

    if by_n:
        print("\npar taille")
        for n in sorted(by_n):
            inst = sum(1 for r in rows if int(r["n"]) == n and r.get("d_point"))
            parts = ", ".join(f"{k} {c}" for k, c in by_n[n].most_common())
            print(f"  n={n:<6} {sum(by_n[n].values())}/{inst}   {parts}")

    print("\ndetail")
    for n, rep, ks, dp, kind, dv in detail[:40]:
        print(f"  n={n:<6} rep={rep:<3} 2phases={str(ks):<16} "
              f"direct={str(dp):<16} {kind:<15} ecart de valeur {dv:+.2e}")
    if len(detail) > 40:
        print(f"  ... et {len(detail)-40} autres")

    dom = kinds["dominated"]
    if dom and dom == bad:
        print("\nTous les desaccords sont des points domines renvoyes par le "
              "programme direct.\nLa condition (i) de la Definition 5 est "
              "exactement ce qui les exclut.")


if __name__ == "__main__":
    main()
