#!/usr/bin/env python3
"""
Print the rows of a table of the computational study from the recorded results.

    python3 paper_tables.py 3        # Tables 3 to 10
    python3 paper_tables.py all

Pure Python: no solver is needed, nothing is recomputed. The rows are printed
in the column order of the paper, as LaTeX rows.
"""

import argparse
import csv
import json
import os
import statistics as st
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))

FILES = {3: "bokp.csv", 4: "table4_bokp.jsonl", 5: "bostp.csv",
         6: "table6_bostp.jsonl", 7: "bokp.csv", 8: "grand3.csv",
         9: "bostp.csv", 10: "bottleneck.csv"}


def load(name):
    with open(os.path.join(HERE, name)) as fh:
        if name.endswith(".jsonl"):
            return [json.loads(line) for line in fh]
        return list(csv.DictReader(fh))


def groups(rows, *keys):
    g = {}
    for r in rows:
        g.setdefault(tuple(float(r[k]) for k in keys), []).append(r)
    return [(k, g[k]) for k in sorted(g)]


def mean(rows, *cols):
    """Mean of the sum of the columns, over the rows where it is defined."""
    v = [sum(float(r[c]) for c in cols) for r in rows]
    return st.mean(x for x in v if x == x)


def median(rows, *cols):
    return st.median(sum(float(r[c]) for c in cols) for r in rows)


def side(rows, s):
    return sum(r["b_side"] == s for r in rows)


def label(k):
    return f"Ins{int(k[0])}\\_{k[1]}"


BASE = ("b_t_I", "b_t_II")
ACC = ("a_t_I", "a_t_II")


def phases(rs):
    """The baseline columns shared by Tables 3 and 5."""
    return [f"{mean(rs, 'b_rho_m_I'):.4f}", f"{mean(rs, 'b_rho_p_I'):.4f}",
            f"{mean(rs, 'b_t_I'):.4f}", f"{mean(rs, 'b_it_I'):.2f}",
            f"{mean(rs, 'b_rho_m_II'):.4f}", f"{mean(rs, 'b_rho_p_II'):.4f}",
            f"{mean(rs, 'b_t_II'):.4f}", f"{mean(rs, 'b_it_II'):.2f}",
            side(rs, "S+"), side(rs, "S-")]


def table3(rows):
    for (n,), rs in groups(rows, "n"):
        yield [int(n), *phases(rs), f"{mean(rs, 'a_it_I'):.2f}",
               f"{mean(rs, 'a_it_II'):.2f}", f"{mean(rs, *ACC):.4f}"]


def table5(rows):
    for k, rs in groups(rows, "n", "p"):
        yield [label(k), len(rs), *phases(rs),
               f"{mean(rs, 'a_it_I', 'a_it_II'):.2f}", f"{mean(rs, *ACC):.4f}"]


# BOSTP instance (n, p, rep) whose recorded KS point is dominated, with the KS
# point obtained when it was solved again (trace_disagree.jsonl)
KS_RESOLVED = {("120", "0.7", "0"): "4142,4712"}


def direct_ok(r):
    """1 if the direct program returned a KS point on the instance."""
    ks = KS_RESOLVED.get((r["n"], r["p"], r["rep"])) if r["problem"] == "bostp" else None
    return int(r["d_ok"]) if ks is None else int(r["d_point"] == ks)


def table7(rows):
    for (n,), rs in groups(rows, "n"):
        yield [int(n), f"{mean(rs, *ACC):.4f}", f"{mean(rs, 'd_time'):.4f}",
               f"{sum(map(direct_ok, rs))} of {len(rs)}"]


def table8(rows):
    for (n,), rs in groups(rows, "n"):
        yield [int(n), len(rs),
               *(f"{mean(rs, c):.2f}"
                 for c in ("b_it_I", "b_it_II", "a_it_I", "a_it_II")),
               f"{mean(rs, *BASE):.2f}", f"{mean(rs, *ACC):.2f}",
               f"{mean(rs, 'd_time'):.2f}", f"{median(rs, *ACC):.2f}",
               f"{median(rs, 'd_time'):.2f}", sum(int(r["d_ok"]) for r in rs)]


def table9(rows):
    for k, rs in groups(rows, "n", "p"):
        yield [label(k), f"{mean(rs, *ACC):.2f}", f"{mean(rs, 'd_time'):.2f}",
               f"{sum(map(direct_ok, rs))} of {len(rs)}"]


def table10(rows):
    for (n,), rs in groups(rows, "n"):
        yield [int(n), f"{mean(rs, 'm'):.0f}", f"{mean(rs, 'calls'):.1f}",
               f"{mean(rs, 't_twophase'):.4f}", f"{mean(rs, 't_direct'):.4f}",
               f"{sum(int(r['same']) for r in rs)} of {len(rs)}"]


# ------------------------------------------------- selection criteria (4 and 6)

def gap_matrix(points, value, names):
    """Mean percentage gap; rows: selected point, columns: evaluation measure."""
    for a in names:
        row = [a]
        for e in names:
            gaps = []
            for d, pts in points:
                if pts[a] is None or pts[e] is None:
                    continue
                ref = value(d, pts[e], e)
                if ref != 0:
                    gaps.append(100 * (value(d, pts[a], e) - ref) / ref)
            row.append(f"{st.mean(gaps):.2f}")
        yield row


def table4(rows):
    def value(d, pt, e):
        f1, f2 = pt
        if e == "PF":
            return f1 * f2
        if e == "Maxmin":
            return min(f1, f2)
        (f1U, f2N), (f1N, f2U) = d["x1"], d["x2"]
        return min((f1 - f1N) / (f1U - f1N), (f2 - f2N) / (f2U - f2N))

    # with two KS points, the one with the smaller P is used
    points = [(d, {"PF": d["PF"] if d["PF_status"] == "PF_FOUND" else None,
                   "Maxmin": d["MM"], "KS": min(d["KS"])}) for d in rows]
    yield from gap_matrix(points, value, ("PF", "Maxmin", "KS"))


def table6(rows):
    def value(d, pt, e):
        f1, f2 = pt
        if e == "NF":
            return f1 * f2
        if e == "Minmax":
            return max(f1, f2)
        r = d["ref"]
        return max((f1 - r["f1U"]) / (r["f1N"] - r["f1U"]),
                   (f2 - r["f2U"]) / (r["f2N"] - r["f2U"]))

    points = [(d, {"NF": d["NF"], "Minmax": d["MM"], "KS": d["KS"]})
              for d in rows]
    yield from gap_matrix(points, value, ("NF", "Minmax", "KS"))


# -------------------------------------------------------------------- summary

def summary(t, rows):
    """Figures quoted in the text, as comment lines."""
    N = len(rows)
    if t in (3, 5, 8):
        it = [mean(rows, c) for c in ("b_it_I", "b_it_II", "a_it_I", "a_it_II")]
        tb, ta = mean(rows, *BASE), mean(rows, *ACC)
        yield ("mean calls %.2f + %.2f, accelerated %.2f + %.2f" % tuple(it)
               + f" (-{100 * (1 - (it[2] + it[3]) / (it[0] + it[1])):.1f}%)")
        yield f"mean time {tb:.4f} s, accelerated {ta:.4f} s (-{100 * (1 - ta / tb):.1f}%)"
        yield (f"S+ {side(rows, 'S+')}, S- {side(rows, 'S-')}, "
               f"dominance test on {sum(int(r['a_skipped']) for r in rows)} of {N}, "
               f"same KS point as the baseline on "
               f"{sum(int(r['agree']) for r in rows)} of {N}")
    if t in (7, 9):
        yield (f"direct program: KS point on {sum(map(direct_ok, rows))}"
               f" of {N}, mean time {mean(rows, 'd_time'):.4f} s")
    if t == 4:
        yield f"status PF {dict(Counter(d['PF_status'] for d in rows))}"
        yield f"status Maxmin {dict(Counter(d['MM_status'] for d in rows))}"
    if t == 6:
        opt = sum(d["MM_info"]["status"] == [2, 2] for d in rows)
        yield f"Minmax solved to optimality on {opt} of {N}"


TABLES = {3: table3, 4: table4, 5: table5, 6: table6,
          7: table7, 8: table8, 9: table9, 10: table10}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("table", choices=[*map(str, TABLES), "all"])
    a = ap.parse_args()
    for t in TABLES if a.table == "all" else [int(a.table)]:
        rows = load(FILES[t])
        print(f"% Table {t}, from {FILES[t]} ({len(rows)} instances)")
        for r in TABLES[t](rows):
            print(" & ".join(map(str, r)), r"\\")
        for line in summary(t, rows):
            print("%", line)
        print()


if __name__ == "__main__":
    main()
