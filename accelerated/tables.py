#!/usr/bin/env python3
"""
Turn a campaign CSV into the paper's tables, in LaTeX.

    python3 tables.py bokp.csv  --problem bokp  > table3.tex
    python3 tables.py bostp.csv --problem bostp > table5.tex
    python3 tables.py bokp.csv  --problem bokp --direct > table_direct.tex

The main table contains the published columns followed by those of the
accelerated method. The --direct table is the comparison
against the single weighted Tchebycheff MILP.

Also prints to stderr the summary figures quoted in Section 5, computed from
this CSV, and two consistency checks.
"""

import argparse, csv, sys
from collections import defaultdict
import statistics as st


def load(path):
    with open(path) as fh:
        return [r for r in csv.DictReader(fh)]


def f(x, d=4):
    return "--" if x is None else f"{x:.{d}f}"


def mean(rows, key, cast=float):
    v = [cast(r[key]) for r in rows if r.get(key) not in ("", None)]
    v = [x for x in v if x == x]            # measure undefined on the instance
    return st.mean(v) if v else None


def group(rows, problem):
    g = defaultdict(list)
    for r in rows:
        k = int(r["n"]) if problem == "bokp" else (int(r["n"]), float(r["p"]))
        g[k].append(r)
    return dict(sorted(g.items()))


# ------------------------------------------------------------------ main table

def main_table(rows, problem):
    g = group(rows, problem)
    out = []
    out.append(r"\begin{table}[ht]")
    out.append(r"\centering\small\setlength{\tabcolsep}{3pt}")
    lead = "r" if problem == "bokp" else "lr"
    out.append(r"\begin{tabular}{@{}" + lead + r"*{10}{r}c@{}}")
    out.append(r"\toprule")
    out.append(r"& \multicolumn{4}{c}{Phase I} & \multicolumn{5}{c}{Phase II}"
               r" & \multicolumn{2}{c}{Accelerated} \\")
    span = 2 if problem == "bokp" else 3
    out.append(rf"\cmidrule(lr){{{span}-{span+3}}}\cmidrule(lr){{{span+4}-{span+8}}}"
               rf"\cmidrule(l){{{span+9}-{span+10}}}")
    head = ("$n_{\\text{items}}$" if problem == "bokp" else "Instance & $N$")
    out.append(head + r" & $\rho^{-}_{\mathrm{I}}$ & $\rho^{+}_{\mathrm{I}}$ "
               r"& Time (s) & Iter & $\rho^{-}_{\mathrm{II}}$ "
               r"& $\rho^{+}_{\mathrm{II}}$ & Time (s) & Iter "
               r"& \# inst. ($S^+$/$S^-$) & Iter & Time (s) \\")
    out.append(r"\midrule")

    for k, rs in g.items():
        sp = sum(1 for r in rs if r["b_side"] == "S+")
        sm = sum(1 for r in rs if r["b_side"] == "S-")
        it_a = mean(rs, "a_it_I") + mean(rs, "a_it_II")
        t_a = mean(rs, "a_t_I") + mean(rs, "a_t_II")
        lab = (f"{k}" if problem == "bokp"
               else f"Ins{k[0]}\\_{ {0.3:1,0.5:2,0.7:3}[k[1]] } & {len(rs)}")
        out.append(
            f"{lab} & {f(mean(rs,'b_rho_m_I'))} & {f(mean(rs,'b_rho_p_I'))} "
            f"& {f(mean(rs,'b_t_I'))} & {f(mean(rs,'b_it_I'),2)} "
            f"& {f(mean(rs,'b_rho_m_II'))} & {f(mean(rs,'b_rho_p_II'))} "
            f"& {f(mean(rs,'b_t_II'))} & {f(mean(rs,'b_it_II'),2)} "
            f"& {sp}/{sm} & {f(it_a,2)} & {f(t_a)} \\\\")

    out.append(r"\bottomrule")
    out.append(r"\end{tabular}")
    cap = ("Average computational results for KS-BOKP."
           if problem == "bokp" else
           "Average computational results for KS-BOSTP.")
    out.append(r"\caption{" + cap + " The Phase~I and Phase~II columns report "
               r"the ablation in which both phases probe the midpoint of their "
               r"parameter interval and the two Phase~II searches are run "
               r"independently; the last two columns report the same "
               r"quantities for Algorithms~\ref{alg:1} and~\ref{alg:3}.}")
    out.append(r"\end{table}")
    return "\n".join(out)


# ------------------------------------------------------------- direct baseline

def direct_table(rows, problem):
    g = group(rows, problem)
    out = [r"\begin{table}[ht]", r"\centering\small",
           r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
           r"& \multicolumn{2}{c}{Two-phase method} "
           r"& \multicolumn{2}{c}{Direct Tchebycheff} \\",
           r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
           r"Instance & published & accelerated & Time (s) & same point \\",
           r"\midrule"]
    for k, rs in g.items():
        tb = mean(rs, "b_t_I") + mean(rs, "b_t_II")
        ta = mean(rs, "a_t_I") + mean(rs, "a_t_II")
        td = mean(rs, "d_time")
        ok = [r["d_ok"] for r in rs if r["d_ok"] != ""]
        agree = f"{sum(int(x) for x in ok)}/{len(ok)}" if ok else "--"
        lab = f"{k}" if problem == "bokp" else f"Ins{k[0]}\\_{k[1]}"
        out.append(f"{lab} & {f(tb)} & {f(ta)} & {f(td)} & {agree} \\\\")
    out += [r"\bottomrule", r"\end{tabular}",
            r"\caption{The two-phase method against a single weighted "
            r"Tchebycheff MILP on the same formulation. Times exclude the "
            r"reference points, which both methods need.}", r"\end{table}"]
    return "\n".join(out)


# ------------------------------------------------------------------ prose

def prose(rows, problem):
    L = sys.stderr
    print("\n--- summary figures for Section 5 ---\n", file=L)
    bI = (mean(rows, "b_rho_m_I"), mean(rows, "b_rho_p_I"))
    bII = (mean(rows, "b_rho_m_II"), mean(rows, "b_rho_p_II"))
    itI, itII = mean(rows, "b_it_I"), mean(rows, "b_it_II")
    aI, aII = mean(rows, "a_it_I"), mean(rows, "a_it_II")
    tb = mean(rows, "b_t_I") + mean(rows, "b_t_II")
    ta = mean(rows, "a_t_I") + mean(rows, "a_t_II")
    sp = sum(1 for r in rows if r["b_side"] == "S+")
    sm = sum(1 for r in rows if r["b_side"] == "S-")
    sk = sum(int(r["a_skipped"]) for r in rows)
    ag = sum(int(r["agree"]) for r in rows)
    N = len(rows)
    print(f"Averaged over the tested sizes, rho^- and rho^+ fall from "
          f"{bI[0]:.4f} and {bI[1]:.4f} in Phase I to {bII[0]:.4f} and "
          f"{bII[1]:.4f} in Phase II.", file=L)
    print(f"Phase I needs {itI:.2f} iterations on average and Phase II "
          f"{itII:.2f} under this ablation; with the parameter choices of "
          f"Section 4 these fall "
          f"to {aI:.2f} and {aII:.2f}, a reduction of "
          f"{(itI+itII-aI-aII)/(itI+itII)*100:.1f}% in oracle calls and "
          f"{(tb-ta)/tb*100:.1f}% in time.", file=L)
    print(f"Over the {N} instances the KS point lies in S+ in {sp} cases and "
          f"in S- in {sm}. The dominance test of Proposition 8 removed the "
          f"second Phase II search on {sk} of them ({sk*100//N}%).", file=L)
    print(f"\n[check] accelerated = baseline on {ag}/{N} instances"
          + ("  <-- MISMATCH" if ag != N else "  OK"), file=L)
    d = [r for r in rows if r["d_ok"] != ""]
    if d:
        okd = sum(int(r["d_ok"]) for r in d)
        td = mean(d, "d_time")
        print(f"[direct] same KS point on {okd}/{len(d)} instances, "
              f"mean time {td:.3f} s against {ta:.3f} s for the accelerated "
              f"method", file=L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--problem", choices=["bokp", "bostp"], required=True)
    ap.add_argument("--direct", action="store_true")
    a = ap.parse_args()
    rows = load(a.csv)
    print(direct_table(rows, a.problem) if a.direct
          else main_table(rows, a.problem))
    prose(rows, a.problem)
