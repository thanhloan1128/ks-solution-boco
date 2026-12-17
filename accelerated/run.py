import numpy as np, sys
from oracles import random_bokp
from twophase import solve

SIZES=[50,100,150,200,250,300]; REP=int(sys.argv[1]) if len(sys.argv)>1 else 12
# name, phase1, phase2, skip_test, tighten
V=[('baseline (papier)','bisect','bisect',False,False),
   ('A  intervalle L3','bisect','bisect',False,True),
   ('B  test dominance','bisect','bisect',True ,True),
   ('C  fausse position','bisect','falsi' ,False,False),
   ('D  pas secant','hybrid','bisect',False,False),
   ('A+B+C+D','hybrid','falsi',True ,True)]
acc={v[0]:{'p1':[],'p2':[],'tot':[],'skip':0} for v in V}
rng=np.random.default_rng(7)
for n in SIZES:
    for _ in range(REP):
        k=random_bokp(n,rng)
        truth,_=k.ks_points_bruteforce()
        for name,p1,p2,sk,tg in V:
            r=solve(k,p1,p2,sk,tg); got=sorted(r['ks'])
            assert (got==sorted(truth)) or (sk and len(got)==1 and got[0] in truth), (name,got,truth)
            a=acc[name]; a['p1'].append(r['calls_p1']); a['p2'].append(r['calls_p2p']+r['calls_p2m'])
            a['tot'].append(r['calls_total']); a['skip']+=bool(r.get('skipped'))
N=len(SIZES)*REP; base=np.mean(acc['baseline (papier)']['tot'])
print(f"{N} instances BOKP (n = {SIZES[0]}..{SIZES[-1]}, {REP} par taille), appels d'oracle\n")
print(f"{'variante':19s} {'Phase I':>8s} {'Phase II':>9s} {'total':>7s} {'gain':>7s} {'skip':>6s}")
for name,_,_,_,_ in V:
    a=acc[name]; t=np.mean(a['tot'])
    print(f"{name:19s} {np.mean(a['p1']):8.2f} {np.mean(a['p2']):9.2f} {t:7.2f} {(base-t)/base*100:6.1f}% {a['skip']*100//N:5d}%")
