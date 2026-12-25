"""Table 6 (NF, Minmax, KS) on the 62 BOSTP instances of accelerated/bostp.csv.
Instances rebuilt from the recorded seeds. KS point = point recorded in bostp.csv (ks_point, shifted coords),
except on the instance of KS_RESOLVED, where that point is dominated by one unit of Q.
NF: iterative weighted MST of the original code (bostp/comparison_runner.nf_point).
Minmax: min z, z>=f1, z>=f2, then min f1+f2 with z<=z*, gurobipy, single-commodity flow
(same formulation as solvers.BOSTPSolver), MIPGap 0, MIPGapAbs 1e-9, TimeLimit 600 s per solve.
Writes one JSON line per instance (resumable).

    python3 table6_bostp.py OUT.jsonl [--tl 600] [--sizes 80 100]"""
import argparse, os, csv, json, time
ACC = os.path.dirname(os.path.abspath(__file__))
import networkx as nx, gurobipy as gp
from campaign import make_bostp

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--tl", type=float, default=600); ap.add_argument("--sizes", type=int, nargs="*")
a = ap.parse_args()
OUT, TL = a.out, a.tl

# KS point (P, Q) obtained when the instance was solved again (trace_disagree.jsonl); bostp.csv has (4142, 4711)
KS_RESOLVED = {("120", "0.7", "0"): (4142, 4712)}

def mst(G, wc, wt):
    H = nx.Graph()
    for u, v in G.edges(): H.add_edge(u, v, w=wc * G[u][v]["cost"] + wt * G[u][v]["time"])
    T = nx.minimum_spanning_tree(H, algorithm="kruskal", weight="w")
    return sum(G[u][v]["cost"] for u, v in T.edges()), sum(G[u][v]["time"] for u, v in T.edges())

def nf_point(G, x1):
    a, b = x1; it = 0
    while True:
        it += 1
        f1, f2 = mst(G, b, a)
        if b * f1 + a * f2 == 2 * a * b: return (a, b), it
        assert f1 * f2 < a * b
        a, b = f1, f2

def minmax_point(G):
    nodes, edges = list(G.nodes()), list(G.edges()); n = len(nodes)
    m = gp.Model(); m.Params.OutputFlag = 0
    m.Params.MIPGap = 0; m.Params.MIPGapAbs = 1e-9; m.Params.TimeLimit = TL
    x = {e: m.addVar(vtype=gp.GRB.BINARY) for e in edges}
    arcs = [(u, v) for u, v in edges] + [(v, u) for u, v in edges]
    f = {a: m.addVar(lb=0, ub=n - 1) for a in arcs}
    r = nodes[0]
    m.addConstr(gp.quicksum(x.values()) == n - 1)
    for v in nodes:
        inf = gp.quicksum(f[(u, v)] for u in G.neighbors(v)); outf = gp.quicksum(f[(v, u)] for u in G.neighbors(v))
        m.addConstr((outf - inf if v == r else inf - outf) == (n - 1 if v == r else 1))
    for u, v in edges: m.addConstr(f[(u, v)] + f[(v, u)] <= (n - 1) * x[(u, v)])
    F1 = gp.quicksum(G[u][v]["cost"] * x[(u, v)] for u, v in edges)
    F2 = gp.quicksum(G[u][v]["time"] * x[(u, v)] for u, v in edges)
    z = m.addVar(vtype=gp.GRB.INTEGER, lb=0)
    m.addConstr(F1 <= z); m.addConstr(F2 <= z); m.setObjective(z, gp.GRB.MINIMIZE)
    t0 = time.perf_counter(); m.optimize(); st1, t1 = m.Status, m.Runtime
    zs = int(round(m.ObjVal)); m.addConstr(z <= zs); m.setObjective(F1 + F2, gp.GRB.MINIMIZE); m.optimize()
    st2, t2 = m.Status, m.Runtime
    sel = [(u, v) for u, v in edges if x[(u, v)].X > 0.5]
    f1 = sum(G[u][v]["cost"] for u, v in sel); f2 = sum(G[u][v]["time"] for u, v in sel)
    assert len(sel) == n - 1 and nx.is_tree(nx.Graph(sel))
    return (f1, f2), dict(status=[st1, st2], solve_s=[t1, t2], z=zs, wall=time.perf_counter() - t0)

done = set()
if os.path.exists(OUT):
    done = {(d["n"], d["p"], d["rep"]) for d in map(json.loads, open(OUT))}
for r in csv.DictReader(open(os.path.join(ACC, "bostp.csv"))):
    key = (r["n"], r["p"], r["rep"])
    if key in done or (a.sizes and int(r["n"]) not in a.sizes): continue
    ora = make_bostp(int(r["n"]), float(r["p"]), int(r["seed"]), TL)
    G = ora.G
    assert ora.Pmax == int(r["Pmax"]) and ora.Qmax == int(r["Qmax"])
    ref = dict(f1U=ora.f1U, f2U=ora.f2U, f1N=ora.f1N, f2N=ora.f2N)
    x1 = (ora.f1U, ora.f2N)
    nf, nf_it = nf_point(G, x1)
    mm, mminfo = minmax_point(G)
    P, Q = map(int, r["ks_point"].split(";")[0].split(","))
    P, Q = KS_RESOLVED.get(key, (P, Q))
    ks = (ora.f1N - P, ora.f2N - Q)
    d = dict(n=r["n"], p=r["p"], rep=r["rep"], seed=r["seed"], ref=ref, KS=ks, NF=nf, NF_iter=nf_it, MM=mm, MM_info=mminfo,
             ks_multi=(";" in r["ks_point"]), agree=r["agree"])
    open(OUT, "a").write(json.dumps(d) + "\n")
    print(key, "KS", ks, "NF", nf, "MM", mm, mminfo["status"], "%.1fs" % mminfo["wall"], flush=True)
