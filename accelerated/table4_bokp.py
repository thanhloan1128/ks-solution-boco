"""Table 4 (PF, Maxmin, KS) on the BOKP instances of bokp.csv (rebuilt from recorded seeds).
PF: original bokp_ks.proportional_fairness.PFOptimizer (Threads 1, gap 0, no time limit).
Maxmin: original bokp_ks.maxmin.MaxminOptimizer (Threads 1, gap 0, 300 s), as in run_maxmin_comparison.py.
KS: point recorded in bokp.csv. Gaps: measure() and pair_gap() of run_maxmin_comparison.py.
Writes one JSON line per instance (resumable).

    python3 table4_bokp.py bokp.csv OUT.jsonl"""
import sys, os, csv, json, time, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bokp", "src"))
os.environ.setdefault("KS_SOLVER", "GUROBI")
from campaign import make_bokp
from bokp_ks.domain import BOKPInstance
from bokp_ks.proportional_fairness import PFOptimizer
from bokp_ks.maxmin import MaxminOptimizer

CSV, OUT = sys.argv[1], sys.argv[2]
LOG = os.path.join(tempfile.gettempdir(), "bokp_cmp.log")
done = set()
if os.path.exists(OUT):
    done = {(d["n"], d["rep"]) for d in map(json.loads, open(OUT))}
for r in csv.DictReader(open(CSV)):
    if (r["n"], r["rep"]) in done: continue
    ora = make_bokp(int(r["n"]), int(r["seed"]), 600)
    assert ora.Pmax == int(r["Pmax"]) and ora.Qmax == int(r["Qmax"])
    inst = BOKPInstance(f"bokp_n{int(r['n']):04d}_r{int(r['rep']):02d}", int(r["n"]), int(r["seed"]), {}, {},
                        tuple(int(v) for v in ora.w), tuple(int(v) for v in ora.p), tuple(int(v) for v in ora.q), ora.C)
    pf = PFOptimizer(inst, LOG).run()
    mm = MaxminOptimizer(inst, LOG, time_limit=300.0).run()
    ks = [tuple(map(int, s.split(","))) for s in r["ks_point"].split(";")]
    ks = [(P + ora.f1N, Q + ora.f2N) for P, Q in ks]
    d = dict(n=r["n"], rep=r["rep"], seed=r["seed"],
             x1=(int(ora.f1U), int(ora.f2N)), x2=(int(ora.f1N), int(ora.f2U)), KS=[tuple(map(int,k)) for k in ks],
             PF=(pf.point.F1, pf.point.F2) if pf.point else None, PF_status=pf.status, PF_time=pf.runtime_seconds, PF_error=pf.error,
             MM=(mm.f1, mm.f2) if mm.f1 is not None else None, MM_status=mm.status, MM_time=mm.runtime_seconds)
    open(OUT, "a").write(json.dumps(d) + "\n")
    print(r["n"], r["rep"], pf.status, "%.2fs" % pf.runtime_seconds, mm.status, "%.2fs" % mm.runtime_seconds, flush=True)
