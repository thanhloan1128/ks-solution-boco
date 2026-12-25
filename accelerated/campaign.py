#!/usr/bin/env python3
"""
Experimental campaign for the KS two-phase method.

Runs, on each instance:
  * baseline    Algorithms 1 and 2 exactly as published
  * accel       the accelerations of Section 4 (Algorithm 1, Propositions 6 to 8)
  * direct      the single weighted Tchebycheff MILP of Section 5.3

and appends one CSV row per instance. The run is RESUMABLE: rows already in the
CSV are skipped, so an interrupted run can be restarted with the same command.

Usage
-----
    python3 campaign.py bokp  --out bokp.csv
    python3 campaign.py bostp --out bostp.csv

    # short test run
    python3 campaign.py bokp  --out /tmp/t.csv --sizes 50 100 --reps 2

Options
-------
    --sizes      instance sizes            (BOKP: n;  BOSTP: number of nodes)
    --reps       instances per size        (BOKP 30, BOSTP 5 then 2, as published)
    --tl         time limit per MILP, seconds (default 600)
    --no-direct  skip the direct scalarization (it is the slow part)
    --seed       base seed; the per-instance seed is derived from it by
                 instance_seed(), so the same command always generates the
                 same instances
    --seeds-from CSV of recorded results: run on the instances of that file,
                 rebuilt from its seed column, instead of drawing new ones

Solver: export KS_SOLVER=GUROBI to use Gurobi, otherwise CBC.
"""

import argparse, csv, hashlib, os, sys, time
import numpy as np
import networkx as nx

from solvers import BOKPSolver, BOSTPSolver
from twophase import solve

FIELDS = [
    "problem", "n", "p", "rep", "seed",
    "Pmax", "Qmax", "ref_calls",
    # baseline
    "b_rho_m_I", "b_rho_p_I", "b_it_I", "b_t_I",
    "b_rho_m_II", "b_rho_p_II", "b_it_II", "b_t_II", "b_side",
    # accelerated
    "a_it_I", "a_t_I", "a_it_II", "a_t_II", "a_skipped",
    # agreement + direct scalarization
    "ks_point", "agree", "d_point", "d_time", "d_ok",
]


def ks_measures(ora, csn_pts):
    """|rho_P - rho_Q| for a pair of points."""
    return [abs(P / ora.Pmax - Q / ora.Qmax) for P, Q in csn_pts]


def run_one(ora, do_direct, tl, p2mode='hybrid'):
    """Baseline, accelerated and direct on one instance. Returns a dict."""
    row = {"Pmax": ora.Pmax, "Qmax": ora.Qmax, "ref_calls": ora.ref_calls}

    # ---- baseline: Algorithms 1 and 2 as published ----
    t0 = time.perf_counter()
    base = solve(ora, p1="bisect", p2="bisect", skip_test=False, tighten=False,
                 timed=True)
    row["b_t_I"], row["b_t_II"] = base["time_p1"], base["time_p2"]
    row["b_it_I"] = base["calls_p1"]
    row["b_it_II"] = base["calls_p2p"] + base["calls_p2m"]
    m = base.get("csn_measures") or [float("nan"), float("nan")]
    row["b_rho_m_I"], row["b_rho_p_I"] = m
    m2 = base.get("p2_measures") or [float("nan"), float("nan")]
    row["b_rho_m_II"], row["b_rho_p_II"] = m2
    row["b_side"] = base.get("side", "")
    ks_base = sorted(base["ks"])
    row["ks_point"] = ";".join(f"{a},{b}" for a, b in ks_base)

    # ---- accelerated ----
    acc = solve(ora, p1="hybrid", p2=p2mode, skip_test=True, tighten=True,
                timed=True)
    row["a_t_I"], row["a_t_II"] = acc["time_p1"], acc["time_p2"]
    row["a_it_I"] = acc["calls_p1"]
    row["a_it_II"] = acc["calls_p2p"] + acc["calls_p2m"]
    row["a_skipped"] = int(bool(acc.get("skipped")))
    ks_acc = sorted(acc["ks"])
    # with the skip test on, only the KS point is returned, not both candidates
    row["agree"] = int(ks_acc == ks_base or
                       (row["a_skipped"] and len(ks_acc) == 1 and ks_acc[0] in ks_base))

    # ---- direct weighted Tchebycheff ----
    if do_direct:
        t0 = time.perf_counter()
        d = ora.direct_tchebycheff(time_limit=tl)
        row["d_time"] = time.perf_counter() - t0
        row["d_point"] = "" if d is None else f"{d[0]},{d[1]}"
        row["d_ok"] = int(d is not None and d in ks_base)
    else:
        row["d_time"], row["d_point"], row["d_ok"] = "", "", ""
    return row


# ---------------------------------------------------------------- instances

def instance_seed(base, problem, n, pr, rep):
    """
    Seed of one instance, identical in every process and on every machine.

    The recorded campaigns used Python's hash(), which is salted per process
    for strings: their instances are rebuilt from the seed column of the CSV
    files (--seeds-from, check_instances.py), not from this rule.
    """
    key = f"{base}|{problem}|{n}|{round(pr, 3)}|{rep}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") % 2**31


def rebuild(row, tl):
    """The instance of one recorded CSV row, with its reference points."""
    n, seed = int(row["n"]), int(row["seed"])
    ora = (make_bokp(n, seed, tl) if row["problem"] == "bokp"
           else make_bostp(n, float(row["p"]), seed, tl))
    if (ora.Pmax, ora.Qmax) != (int(row["Pmax"]), int(row["Qmax"])):
        raise RuntimeError("rebuilt instance differs from the recorded one")
    return ora


def make_bokp(n, seed, tl):
    rng = np.random.default_rng(seed)
    p = rng.integers(1, 31, n)
    q = rng.integers(10, 41, n)
    w = rng.integers(1, 21, n)
    return BOKPSolver(p, q, w, int(0.5 * w.sum()), time_limit=tl)


def make_bostp(n, pr, seed, tl):
    rng = np.random.default_rng(seed)
    for _ in range(200):
        G = nx.gnp_random_graph(n, pr, seed=int(rng.integers(0, 2**31)))
        if nx.is_connected(G):
            break
    else:
        raise RuntimeError("no connected graph drawn")
    for u, v in G.edges():
        G[u][v]["cost"] = int(rng.integers(20, 121))
        G[u][v]["time"] = int(rng.integers(1, 101))
    return BOSTPSolver(G, time_limit=tl)


# ---------------------------------------------------------------- driver

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problem", choices=["bokp", "bostp"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", type=int, nargs="*")
    ap.add_argument("--reps", type=int, default=0)
    ap.add_argument("--tl", type=float, default=600)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--seeds-from", metavar="CSV",
                    help="run on the recorded instances of this file")
    ap.add_argument("--no-direct", action="store_true")
    ap.add_argument("--p2mode", default="hybrid",
                    choices=["hybrid", "falsi", "bisect"],
                    help="Phase II probe: hybrid alternates false position and "
                         "bisection and keeps the log bound of Theorem 6 "
                         "(mean 5.46 calls on our test set); falsi is pure "
                         "false position, better on average (4.73) but with no "
                         "worst-case guarantee")
    a = ap.parse_args()

    if a.problem == "bokp":
        sizes = a.sizes or list(range(50, 1001, 50))
        combos = [(n, 0.0, r) for n in sizes for r in range(a.reps or 30)]
    else:
        sizes = a.sizes or [80, 100, 120, 140, 160, 180]
        combos = []
        for n in sizes:
            reps = a.reps or (5 if n <= 120 else 2)
            for pr in (0.3, 0.5, 0.7):
                combos += [(n, pr, r) for r in range(reps)]

    recorded = {}
    if a.seeds_from:
        with open(a.seeds_from) as fh:
            for r in csv.DictReader(fh):
                if r["problem"] != a.problem:
                    ap.error(f"{a.seeds_from} contains {r['problem']} instances")
                recorded[int(r["n"]), float(r["p"]), int(r["rep"])] = r
        combos = [c for c in recorded
                  if (not a.sizes or c[0] in a.sizes)
                  and (not a.reps or c[2] < a.reps)]

    done = set()
    if os.path.exists(a.out):
        with open(a.out) as fh:
            for r in csv.DictReader(fh):
                done.add((int(r["n"]), float(r["p"]), int(r["rep"])))
        print(f"{len(done)} lignes deja presentes, elles seront sautees")

    new = not os.path.exists(a.out)
    fh = open(a.out, "a", newline="")
    wr = csv.DictWriter(fh, fieldnames=FIELDS)
    if new:
        wr.writeheader()

    t_start = time.time()
    for k, (n, pr, rep) in enumerate(combos, 1):
        if (n, pr, rep) in done:
            continue
        old = recorded.get((n, pr, rep))
        seed = (int(old["seed"]) if old
                else instance_seed(a.seed, a.problem, n, pr, rep))
        t0 = time.time()
        try:
            ora = (rebuild(old, a.tl) if old
                   else make_bokp(n, seed, a.tl) if a.problem == "bokp"
                   else make_bostp(n, pr, seed, a.tl))
            row = run_one(ora, not a.no_direct, a.tl, a.p2mode)
        except Exception as e:                      # keep the campaign alive
            print(f"  !! n={n} p={pr} rep={rep}: {type(e).__name__}: {e}")
            continue
        row.update(problem=a.problem, n=n, p=pr, rep=rep, seed=seed)
        wr.writerow(row)
        fh.flush()
        el = time.time() - t_start
        print(f"[{k}/{len(combos)}] n={n} p={pr} rep={rep} "
              f"base {row['b_it_I']}+{row['b_it_II']} it / "
              f"accel {row['a_it_I']}+{row['a_it_II']} it "
              f"| {time.time()-t0:6.1f}s | total {el/60:5.1f} min", flush=True)
    fh.close()
    print("termine:", a.out)


if __name__ == "__main__":
    main()
