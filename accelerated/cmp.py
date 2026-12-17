import numpy as np, importlib, re, sys
from oracles import random_bokp
import twophase
# variante eps-based : on repasse l'interpolation sur les bornes
src = open('twophase.py').read()
eps_src = src.replace("em = int(round(Qi + t * (Qj - Qi)))","em = int(round(ei + t * (ej - ei)))")\
              .replace("em = int(round(Pi + t * (Pj - Pi)))","em = int(round(ei + t * (ej - ei)))")
open('twophase_eps.py','w').write(eps_src)
import twophase_eps

SIZES=[50,80,110,140,170,200]; REP=25
rng=np.random.default_rng(11)
res={'Q-based':[], 'eps-based':[], 'bisect':[]}
for n in SIZES:
    for _ in range(REP):
        k=random_bokp(n,rng)
        res['bisect'].append(twophase.solve(k,'hybrid','bisect',True,True))
        res['Q-based'].append(twophase.solve(k,'hybrid','falsi',True,True))
        res['eps-based'].append(twophase_eps.solve(k,'hybrid','falsi',True,True))
N=len(SIZES)*REP
print(f"{N} instances, Phase II seule (Phase I = pas secant hybride, A et B actifs)\n")
for name,rs in res.items():
    p2=np.mean([r['calls_p2p']+r['calls_p2m'] for r in rs])
    tot=np.mean([r['calls_total'] for r in rs])
    print(f"  {name:10s} Phase II {p2:5.2f}   total {tot:5.2f}")
