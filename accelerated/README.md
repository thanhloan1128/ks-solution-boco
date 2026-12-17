# Campagne expérimentale KS-BOCO — mode d'emploi

Tout est prévu pour être lancé par une seule personne, sans assistance, et
pour survivre à un `Ctrl-C` ou à un plantage.

---

## 0. Avant tout : récupérer vos instances d'origine sur Zenodo

Votre dépôt `https://doi.org/10.5281/zenodo.24485193` contient le code des
expériences publiées. **Si les générateurs et les graines y sont, récupérez-les
et branchez-les dans `campaign.py`** (fonctions `make_bokp` et `make_bostp`).

L'enjeu n'est pas mince :

| | instances d'origine | instances régénérées |
|---|---|---|
| Tableaux 3 et 5 | à refaire | à refaire |
| Tableaux 4 et 6 (PF, Maxmin, NF, Minmax) | **restent valides** | à refaire aussi |

Les accélérations sont exactes : elles renvoient le même point KS. Donc si les
instances ne changent pas, les comparaisons avec PF, Maxmin, NF et Minmax ne
bougent pas d'un chiffre et vous n'avez que deux tableaux à régénérer. Si vous
repartez de nouvelles instances, il faut aussi recalculer les quatre critères
concurrents — ce que ce paquet ne fait pas.

À défaut, les générateurs de `campaign.py` reproduisent le protocole décrit
dans le papier (mêmes lois, mêmes bornes), avec des graines déterministes :
la même commande régénère toujours exactement les mêmes instances.

---

## 1. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy networkx mip
```

`mip` embarque CBC, donc rien d'autre n'est nécessaire pour démarrer.

**Avec Gurobi** (recommandé, voir §4) :

```bash
export KS_SOLVER=GUROBI
```

`python-mip` pilote Gurobi s'il est installé. Si vous préférez votre propre
code `gurobipy`, vous n'avez que trois méthodes à fournir sur un objet —
`F(alpha)`, `P_eps(eps)`, `Q_eps(eps)` — plus `direct_tchebycheff()` pour le
benchmark : `twophase.py` ne regarde rien d'autre.

---

## 2. Toujours commencer par un essai à blanc

```bash
python3 campaign.py bokp  --out /tmp/essai.csv --sizes 50 100 --reps 2 --tl 60
python3 campaign.py bostp --out /tmp/essai2.csv --sizes 40 --reps 1 --tl 120
python3 tables.py /tmp/essai.csv --problem bokp
```

Vérifiez la ligne `[controle] accelere = baseline sur N/N instances` que
`tables.py` écrit sur la sortie d'erreur. Elle doit dire `OK`. Si elle ne le
dit pas, **arrêtez tout** : l'accélération ne renvoie pas le même point KS que
l'algorithme publié et il y a un bug à trouver avant d'aller plus loin.

---

## 3. Les deux campagnes

```bash
# BOKP : 20 tailles x 30 instances = 600
nohup python3 campaign.py bokp  --out bokp.csv  --tl 600 > bokp.log 2>&1 &

# BOSTP : 5 instances pour n <= 120, 2 au-dela = 63
nohup python3 campaign.py bostp --out bostp.csv --tl 600 > bostp.log 2>&1 &
```

Le CSV est écrit ligne par ligne et relu au démarrage : relancer la même
commande reprend là où elle s'est arrêtée. Suivez avec `tail -f bokp.log`.

Options utiles :

* `--no-direct` saute la scalarisation directe, qui est la partie lente ;
* `--tl 600` limite chaque MILP à 600 s ;
* `--p2mode falsi` prend la fausse position pure au lieu de l'hybride
  (voir §5) ;
* `--sizes` et `--reps` pour un sous-ensemble.

---

## 4. Combien de temps, et avec quel solveur

Mesuré ici, sur le BOKP, avec CBC :

| n | points de référence | baseline | accéléré | direct |
|---|---|---|---|---|
| 100 | 0,1 s | 0,4 s | 0,1 s | 0,0 s |
| 200 | > 10 min | — | — | — |

**CBC ne tient pas la distance sur le sac à dos au-delà de n ≈ 150 : à n = 200, le seul calcul des points de référence dépasse dix minutes.** Pour la
campagne BOKP complète jusqu'à n = 1000, il vous faut Gurobi, où un sac à dos
de cette taille se résout en millisecondes ; comptez alors moins d'une heure
pour les 600 instances.

Le BOSTP est moins sensible : le goulot y est l'arbre couvrant contraint, et
même avec Gurobi le papier rapporte jusqu'à 92 s par appel. Comptez quelques
heures pour les 63 instances, à lancer le soir.

Lancez les deux campagnes **en parallèle**, elles écrivent dans des fichiers
distincts.

---

## 5. Un arbitrage à faire avant de lancer

La Proposition 3 décrit la variante hybride — une interpolation, puis une
bissection — parce que c'est elle qui conserve la borne logarithmique. La
fausse position pure est meilleure en moyenne mais sans garantie. Mesuré sur
120 instances, en appels de Phase II :

| mode | moyenne | pire cas | pire que la bissection |
|---|---|---|---|
| bissection (publié) | 6,39 | 11 | — |
| `--p2mode falsi` | **4,73** | 12 | 15 % |
| `--p2mode hybrid` (défaut) | 5,46 | **10** | 16 % |

Le défaut est l'hybride, pour que le papier rapporte ce qu'il décrit. Si vous
préférez annoncer le gain le plus fort, énoncez la Proposition 3 pour la
fausse position bornée — qui termine aussi, l'intervalle entier se réduisant
d'au moins une unité à chaque itération — et gardez l'hybride comme variante
qui restaure la borne.

*Note :* la correction d'Illinois, testée ici, donne exactement les mêmes
chiffres que la fausse position pure. Le bornage entier à
`[eps_i+1, eps_j-1]` empêche déjà le calage, donc elle n'apporte rien.

---

## 6. Produire les tableaux

```bash
python3 tables.py bokp.csv  --problem bokp           > table3.tex
python3 tables.py bostp.csv --problem bostp          > table5.tex
python3 tables.py bokp.csv  --problem bokp  --direct > table_direct_bokp.tex
python3 tables.py bostp.csv --problem bostp --direct > table_direct_bostp.tex
```

Le tableau principal reprend les colonnes publiées et ajoute les colonnes
accélérées, pour que le gain se voie au lieu de s'affirmer. Le tableau
`--direct` est la comparaison contre le MILP de Tchebycheff unique.

Sur la sortie d'erreur, `tables.py` écrit les phrases de la Section 5 qui
citent des chiffres, avec les chiffres recalculés depuis le CSV. Recopiez-les
par-dessus les anciennes plutôt que de les retaper.

---

## 7. Ce qu'il faut vérifier avant d'écrire

1. `[controle] accelere = baseline sur N/N` doit être `OK`.
2. `[direct] meme point KS sur k/N` doit être `N/N`. Si non, la scalarisation
   directe renvoie un point dominé et le terme augmenté est mal calibré.
3. Les colonnes `Iter` du baseline doivent rester dans la plage du papier —
   14 à 23 pour la Phase I du BOKP, 24 à 26 pour celle du BOSTP. Un écart
   signale que le générateur d'instances ne reproduit pas le protocole.
4. Les moyennes de `b_rho_*` doivent être du même ordre que les Tableaux 3
   et 5 publiés.

---

## 8. Les fichiers

| fichier | rôle |
|---|---|
| `solvers.py` | oracles MILP BOKP et BOSTP, points de référence, scalarisation directe |
| `twophase.py` | l'algorithme et les quatre accélérations, indépendant du solveur |
| `campaign.py` | génération des instances, exécution, CSV reprenable |
| `tables.py` | CSV vers LaTeX, plus les phrases chiffrées de la Section 5 |
| `oracles.py` | oracle exact par programmation dynamique, pour valider sur petites instances |

Les points de référence sont calculés par deux résolutions lexicographiques
exactes et non par la somme pondérée du Lemme 1 : à n = 1000 le poids de ce
lemme vaut environ 1e-9, qu'aucun solveur ne traite de façon fiable. La valeur
obtenue est la même. **Cela vaut la peine d'être dit dans le papier** — le
Lemme 1 reste un bon résultat théorique, mais l'implémentation doit le
contourner.
