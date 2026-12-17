import numpy as np
from oracles import random_bokp
from twophase import solve

# cout par appel, estime depuis les Tables 3 et 5 du papier
# BOKP : PhaseI 0.0018-0.1736 s / 14.3-23.0 it ; PhaseII 0.0377-0.667 s / 5.0-9.37 it
# BOSTP: PhaseI 0.06-1.21 s / 24-26 it        ; PhaseII 7.93-92.59 s / 3-9.5 it
COST = {'BOKP':  (0.0970/20.67, 0.3600/8.53),
        'BOSTP': (0.5000/25.00, 30.000/8.00)}

SIZES=[50,100,150,200,250,300]; REP=12
V=[('baseline (papier)','bisect','bisect',False,False),
   ('A  intervalle L3','bisect','bisect',False,True),
   ('B  + test dominance','bisect','bisect',True ,True),
   ('C  + fausse position','bisect','falsi',True ,True),
   ('D  + pas secant','hybrid','falsi',True ,True)]
acc={v[0]:{'p1':[],'p2':[]} for v in V}
rng=np.random.default_rng(7)
for n in SIZES:
    for _ in range(REP):
        k=random_bokp(n,rng)
        for name,p1,p2,sk,tg in V:
            r=solve(k,p1,p2,sk,tg)
            acc[name]['p1'].append(r['calls_p1']); acc[name]['p2'].append(r['calls_p2p']+r['calls_p2m'])

print("Gain cumule, en temps estime avec les couts par appel du papier\n")
print(f"{'variante ajoutee':22s} {'appels I':>9s} {'appels II':>10s} "
      f"{'BOKP':>9s} {'BOSTP':>9s}")
base={}
for prob,(cI,cII) in COST.items():
    base[prob]=np.mean(acc['baseline (papier)']['p1'])*cI + np.mean(acc['baseline (papier)']['p2'])*cII
for name,_,_,_,_ in V:
    a=acc[name]; i,j=np.mean(a['p1']),np.mean(a['p2'])
    row=[]
    for prob,(cI,cII) in COST.items():
        t=i*cI+j*cII; row.append(f"{(base[prob]-t)/base[prob]*100:7.1f}%")
    print(f"{name:22s} {i:9.2f} {j:10.2f} {row[0]:>9s} {row[1]:>9s}")
print(f"\ncout par appel retenu : BOKP {COST['BOKP'][0]:.4f}s / {COST['BOKP'][1]:.4f}s"
      f"  |  BOSTP {COST['BOSTP'][0]:.3f}s / {COST['BOSTP'][1]:.1f}s")
