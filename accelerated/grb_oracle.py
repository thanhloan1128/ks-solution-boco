"""Instrumented gurobipy version of solvers.BOSTPSolver for Phase II.
Same instance, reference points and Phase I (networkx MST) as BOSTPSolver; only P_eps / Q_eps change.
  form   = 'scf' (single-commodity flow, as solvers.py) or 'mtz' (as bostp/phase_two.py)
  params = 'acc'  : MIPGap 0, MIPGapAbs 1e-9, default threads  (as solvers._model via python-mip)
           'orig' : MIPGap 1e-5, MIPGapAbs 0, IntFeasTol 1e-9, FeasibilityTol 1e-9, Threads 1 (as phase_two.py)
Objective as in solvers.py: f1 + f2/(Qmax+1) (resp. f2 + f1/(Pmax+1)).
Every Phase II call is logged in self.log: kind, eps, status, runtime, gap, point."""
import os
import gurobipy as gp
from solvers import BOSTPSolver, EPS_INT

ACC = os.path.dirname(os.path.abspath(__file__))

ENV = gp.Env(params={"OutputFlag": 0})

class GrbBOSTP(BOSTPSolver):
    def __init__(self, G, time_limit=600, form="scf", params="acc"):
        self.form, self.params, self.log = form, params, []
        super().__init__(G, time_limit=time_limit)

    def _model(self):
        m = gp.Model(env=ENV)
        if self.params == "acc":
            m.Params.MIPGap = 0.0; m.Params.MIPGapAbs = 1e-9
        else:
            m.Params.MIPGap = 1e-5; m.Params.MIPGapAbs = 0; m.Params.IntFeasTol = 1e-9
            m.Params.FeasibilityTol = 1e-9; m.Params.Threads = 1
        if self.time_limit: m.Params.TimeLimit = self.time_limit
        x = {e: m.addVar(vtype=gp.GRB.BINARY) for e in self.edges}
        n, r = self.n, self.nodes[0]
        m.addConstr(gp.quicksum(x.values()) == n - 1)
        if self.form == "scf":
            arcs = [(u, v) for u, v in self.edges] + [(v, u) for u, v in self.edges]
            f = {a: m.addVar(lb=0, ub=n - 1) for a in arcs}
            for v in self.nodes:
                inf = gp.quicksum(f[(u, v)] for u in self.G.neighbors(v)); outf = gp.quicksum(f[(v, u)] for u in self.G.neighbors(v))
                m.addConstr((outf - inf) == n - 1 if v == r else (inf - outf) == 1)
            for u, v in self.edges: m.addConstr(f[(u, v)] + f[(v, u)] <= (n - 1) * x[(u, v)])
        else:
            y = {}
            for u, v in self.edges:
                y[(u, v)] = m.addVar(vtype=gp.GRB.BINARY); y[(v, u)] = m.addVar(vtype=gp.GRB.BINARY)
                m.addConstr(y[(u, v)] + y[(v, u)] == x[(u, v)])
            o = {v: m.addVar(lb=0 if v == r else 1, ub=0 if v == r else n - 1) for v in self.nodes}
            m.addConstr(gp.quicksum(y[(u, r)] for u in self.G.neighbors(r)) == 0)
            for v in self.nodes:
                if v != r: m.addConstr(gp.quicksum(y[(u, v)] for u in self.G.neighbors(v)) == 1)
            for (u, v) in y:
                if v != r: m.addConstr(o[v] >= o[u] + 1 - n * (1 - y[(u, v)]))
        return m, x

    def _solve(self, kind, eps, obj_main, obj_tie, cons_attr, rhs, tie_den):
        self.calls += 1
        m, x = self._model()
        c = lambda a: gp.quicksum(self.G[u][v][a] * x[(u, v)] for (u, v) in self.edges)
        m.addConstr(c(cons_attr) <= rhs + EPS_INT)
        m.setObjective(c(obj_main) + c(obj_tie) / tie_den, gp.GRB.MINIMIZE)
        m.optimize()
        rec = dict(kind=kind, eps=int(eps), status=m.Status, runtime=m.Runtime, sol=m.SolCount,
                   gap=(m.MIPGap if m.SolCount else None))
        if m.SolCount == 0:
            self.log.append(rec); return None
        f1 = sum(self.G[u][v]["cost"] for (u, v) in self.edges if x[(u, v)].X > 0.5)
        f2 = sum(self.G[u][v]["time"] for (u, v) in self.edges if x[(u, v)].X > 0.5)
        rec["pt"] = self._shift(f1, f2); self.log.append(rec)
        return rec["pt"]

    def P_eps(self, eps):
        return self._solve("P", eps, "cost", "time", "time", self.f2N - eps, self.Qmax + 1.0)

    def Q_eps(self, eps):
        return self._solve("Q", eps, "time", "cost", "cost", self.f1N - eps, self.Pmax + 1.0)
