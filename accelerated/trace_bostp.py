"""Run baseline and accelerated two-phase on selected rows of accelerated/bostp.csv with the
instrumented gurobipy oracle (grb_oracle.GrbBOSTP), logging every Phase II subproblem.
Usage: python trace_bostp.py OUT.jsonl --form scf|mtz --params acc|orig --tl 600 --rows n,p,rep ...
       [--which base acc]"""
import os, csv, json, time, argparse
from grb_oracle import GrbBOSTP, ACC
from campaign import make_bostp
from twophase import solve

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--form", default="scf"); ap.add_argument("--params", default="acc")
ap.add_argument("--tl", type=float, default=600); ap.add_argument("--rows", nargs="+")
ap.add_argument("--which", nargs="+", default=["base", "acc"])
a = ap.parse_args()
src = {(r["n"], r["p"], r["rep"]): r for r in csv.DictReader(open(os.path.join(ACC, "bostp.csv")))}
for key in [tuple(x.split(",")) for x in a.rows]:
    r = src[key]
    G = make_bostp(int(r["n"]), float(r["p"]), int(r["seed"]), a.tl).G
    for which in a.which:
        ora = GrbBOSTP(G, a.tl, a.form, a.params)
        t0 = time.perf_counter()
        if which == "base":
            res = solve(ora, p1="bisect", p2="bisect", skip_test=False, tighten=False, timed=True)
        else:
            res = solve(ora, p1="hybrid", p2="hybrid", skip_test=True, tighten=True, timed=True)
        d = dict(n=key[0], p=key[1], rep=key[2], seed=r["seed"], form=a.form, params=a.params, tl=a.tl, which=which,
                 ks=sorted(res["ks"]), side=res.get("side"), calls_p1=res["calls_p1"], calls_p2=res["calls_p2p"] + res["calls_p2m"],
                 t_p1=res["time_p1"], t_p2=res["time_p2"], skipped=res["skipped"], wall=time.perf_counter() - t0,
                 n_tl=sum(1 for c in ora.log if c["status"] == 9), csv_ks=r["ks_point"], log=ora.log)
        open(a.out, "a").write(json.dumps(d) + "\n")
        print(key, which, a.form, a.params, "ks", d["ks"], "csv", r["ks_point"], "p2 %.1fs" % d["t_p2"],
              "calls", d["calls_p2"], "TLhits", d["n_tl"], flush=True)
